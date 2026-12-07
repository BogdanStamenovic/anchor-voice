"""anchor-voice: batch TTS for morning-brief. Front end only (stdlib); the engines run in
their own venvs under ANCHOR_VOICE_HOME and are driven as subprocesses."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import __version__
from .home import ENGINES, GPU_LOCK, ROLES, env, home, venv_python, voices_dir

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def err(*a):
    print("anchor-voice:", *a, file=sys.stderr, flush=True)


@contextmanager
def gpu_lock():
    """Shared GPU lock with the other morning-brief jobs. ANCHOR_VOICE_GPU_LOCK='' disables
    it (for a caller that already holds the lock: flock is per open file, so we would wait
    on ourselves)."""
    if not GPU_LOCK:
        yield
        return
    with open(GPU_LOCK, "a") as f:
        t = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        if time.time() - t > 1:
            err(f"waited {time.time() - t:.0f}s for the GPU lock")
        yield


def load_items(path: Path) -> list[dict]:
    items = json.loads(path.read_text())
    if not isinstance(items, list):
        raise ValueError("shots.json must be a list")
    seen = set()
    for it in items:
        if not it.get("id") or not str(it.get("text", "")).strip():
            raise ValueError(f"item without id/text: {it}")
        if it["id"] in seen:
            raise ValueError(f"duplicate id {it['id']}")
        seen.add(it["id"])
        sp = it.get("speaker") or "anchor"
        if sp not in ROLES:
            raise ValueError(f"{it['id']}: unknown speaker {sp!r} (known: {', '.join(ROLES)})")
        for r in (it.get("cast") or {}).values():
            if r not in ROLES:
                raise ValueError(f"{it['id']}: unknown cast role {r!r}")
    return items


def run_engine(engine: str, items: list[dict], out: Path, vdir: Path, work: Path,
               extra: list[str], fresh: bool = False) -> dict:
    py = venv_python(engine)
    if not py.exists():
        err(f"engine {engine} not installed ({py} missing); run ownbox update anchor-voice")
        return {}
    jobs = work / f"jobs-{engine}.json"
    res = work / f"results-{engine}.json"
    jobs.write_text(json.dumps(items, ensure_ascii=False))
    if fresh:
        res.unlink(missing_ok=True)
    base = [str(py), "-m", ENGINES[engine][1], "--jobs", str(jobs), "--out", str(out),
            "--voices", str(vdir), "--results", str(res)]
    e = env()
    Path(e["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    sp = home() / "venvs" / ENGINES[engine][0]
    libs = sorted(str(p) for p in sp.glob("lib/python3.*/site-packages/nvidia/*/lib"))
    e["LD_LIBRARY_PATH"] = ":".join(libs + [e.get("LD_LIBRARY_PATH", "")])
    verbose = bool(os.environ.get("ANCHOR_VOICE_VERBOSE"))
    log_path = work.parent / f"engine-{engine}.log"
    with open(log_path, "a") as lf:
        lf.write(f"--- {time.strftime('%F %T')} {' '.join(extra)}\n")
        lf.flush()
        # The worker's full stderr always goes to OUT/engine-<name>.log (and to our stderr
        # too when verbose): after a crash the reason must survive even when the caller
        # only keeps a tail of our stderr, or nothing because a fallback covered it.
        if verbose:
            p = subprocess.Popen(base + extra, env=e, stderr=subprocess.PIPE, text=True)
            for line in p.stderr:
                lf.write(line)
                lf.flush()
                sys.stderr.write(line)
            rc = p.wait()
        else:
            rc = subprocess.run(base + extra, env=e, stderr=lf, text=True).returncode
        lf.write(f"--- exit {rc}\n")
    run_engine.last_rc = rc
    if rc != 0:
        err(f"engine {engine} exited {rc}; log {log_path}: {log_path.read_text()[-800:]}")
    if not res.exists():
        return {}
    doc = json.loads(res.read_text())
    if engine == "dia" and not doc.get("stats", {}).get("final"):
        # Crashed mid-run: join whatever chunks exist (no model load, no GPU).
        subprocess.run(base + ["--assemble-only"], env=e, stderr=subprocess.DEVNULL)
        doc = json.loads(res.read_text())
    return doc


def cmd_batch(a) -> int:
    if a.engine not in ENGINES:
        err(f"unknown engine {a.engine}; see 'anchor-voice engines'")
        return EXIT_USAGE
    try:
        items = load_items(Path(a.inp))
    except (OSError, ValueError) as e:
        err(str(e))
        return EXIT_USAGE
    vdir = voices_dir(a.voice)
    missing = [r for r in ROLES if not (vdir / f"{r}.wav").exists()]
    if missing:
        err(f"voice set {vdir} lacks roles: {', '.join(missing)}")
        return EXIT_USAGE
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".work"
    work.mkdir(exist_ok=True)
    t0 = time.time()
    produced: dict[str, dict] = {}
    with gpu_lock():
        extra = ["--takes", str(a.takes), "--budget", str(a.budget)]
        if a.engine == "dia":
            extra += ["--batch", str(a.batch)] + (["--compile"] if a.compile else []) \
                + (["--recheck-voice"] if a.recheck_voice else []) \
                + (["--temperature", str(a.temperature)] if a.temperature else []) \
                + (["--seed", str(a.seed)] if a.seed is not None else [])
        elif a.engine == "fish":
            extra += (["--compile"] if a.compile else []) \
                + (["--temperature", str(a.temperature)] if a.temperature else []) \
                + (["--seed", str(a.seed)] if a.seed is not None else [])
        r = run_engine(a.engine, items, out, vdir, work, extra, fresh=a.fresh)
        for i, v in r.get("lines", {}).items():
            if v.get("ok"):
                produced[i] = {**v, "engine": a.engine}
        stats = {a.engine: r.get("stats")}
        rc_main = getattr(run_engine, "last_rc", 0)
        reasons = {}
        for it in items:
            v = r.get("lines", {}).get(it["id"])
            if it["id"] in produced:
                continue
            if v is None:
                reasons[it["id"]] = f"{a.engine}: no take (worker exit {rc_main})"
            else:
                reasons[it["id"]] = f"{a.engine}: best WER {v.get('wer')} after {v.get('takes')} takes"
        left = [it for it in items if it["id"] not in produced]
        fb = a.fallback if a.fallback != "none" else None
        if left and fb and fb != a.engine:
            err(f"{len(left)} lines failed on {a.engine}; trying {fb}")
            # Fallback wavs go to their own directory and are copied in only for lines the
            # main engine has nothing usable for, so they never overwrite a Dia take.
            fbdir = work / fb
            fbdir.mkdir(exist_ok=True)
            r2 = run_engine(fb, left, fbdir, vdir, work, ["--takes", "2"], fresh=True)
            for i, v in r2.get("lines", {}).items():
                if v.get("ok") and Path(v["path"]).exists():
                    dst = out / f"{i}.wav"
                    shutil.copyfile(v["path"], dst)
                    produced[i] = {**v, "path": str(dst), "engine": fb}
            stats[fb] = r2.get("stats")
        # A line both engines missed still keeps the primary's best take if one exists:
        # an imperfect line beats a hole. It is flagged in the manifest.
        for i, v in r.get("lines", {}).items():
            if i not in produced and Path(v["path"]).exists():
                produced[i] = {**v, "engine": a.engine, "degraded": True}
    manifest = []
    for it in items:
        v = produced.get(it["id"])
        if not v:
            continue
        manifest.append({"id": it["id"], "path": v["path"], "duration_s": v["duration_s"],
                         "engine": v["engine"], "voice": a.voice, "speaker": it.get("speaker") or "anchor",
                         "cast": it.get("cast"), "wer": v.get("wer"), "takes": v.get("takes"),
                         "attempted": [a.engine] + ([a.fallback] if it["id"] in reasons and a.fallback not in ("none", a.engine) else []),
                         **({"fallback_reason": reasons[it["id"]]} if it["id"] in reasons else {}),
                         **({"degraded": True} if v.get("degraded") else {})})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    wall = time.time() - t0
    (work / "stats.json").write_text(json.dumps({"wall_s": round(wall, 1), **stats}, indent=1))
    n_missing = len(items) - len(manifest)
    eng = {}
    for m in manifest:
        eng[m["engine"]] = eng.get(m["engine"], 0) + 1
    err(f"{len(manifest)}/{len(items)} lines in {wall:.0f}s, engines {eng}"
        + (f", {sum(1 for m in manifest if m.get('degraded'))} degraded" if any(m.get('degraded') for m in manifest) else ""))
    return EXIT_OK if n_missing == 0 else EXIT_FAIL


def cmd_engines(a) -> int:
    for name, (venv, _, model, sr) in ENGINES.items():
        ok = venv_python(name).exists()
        print(f"{name:11s} {'installed' if ok else 'missing  '}  {model}  {sr} Hz  venv {home() / 'venvs' / venv}")
    return EXIT_OK


def cmd_doctor(a) -> int:
    bad = 0

    def check(ok: bool, what: str, hint: str = ""):
        nonlocal bad
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + ("" if ok or not hint else f"  ({hint})"))
        bad += 0 if ok else 1

    h = home()
    check(h.exists(), f"home {h}", "run ownbox update anchor-voice")
    if h.exists():
        free = shutil.disk_usage(h).free / 2**30
        check(free > 2, f"free space at home: {free:.1f} GB", "weights and temp files need room")
    for name in ENGINES:
        check(venv_python(name).exists(), f"engine venv {name}", "ownbox update anchor-voice")
    hub = h / "hf/hub"
    for repo in [m for _, _, m, _ in ENGINES.values()] + ["mobiuslabsgmbh/faster-whisper-large-v3-turbo"]:
        d = hub / ("models--" + repo.replace("/", "--"))
        check(d.exists(), f"weights {repo}", "ownbox update anchor-voice downloads them")
    dac = Path.home() / ".cache/descript/dac"
    check(dac.exists() and any(dac.iterdir()), f"DAC codec weights {dac}")
    v = voices_dir("default")
    check(all((v / f"{r}.wav").exists() and (v / f"{r}.txt").exists() for r in ROLES), f"voice set {v}: {', '.join(ROLES)}")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        check(q.returncode == 0, f"GPU: {q.stdout.strip()}")
    except (OSError, subprocess.TimeoutExpired):
        check(False, "GPU (nvidia-smi)")
    return EXIT_OK if bad == 0 else EXIT_FAIL


def cmd_cast(a) -> int:
    import json as _json

    from .home import CASTS
    pool = Path(a.pool)
    if a.list:
        meta = pool / "pool.json"
        print(meta.read_text() if meta.exists() else "\n".join(sorted(p.stem for p in pool.glob("*.txt"))))
        for c in sorted(CASTS.glob("*/cast.json")):
            print(c.parent.name, c.read_text().strip())
        return EXIT_OK
    if not a.name:
        err("cast needs a NAME (or --list)")
        return EXIT_USAGE
    pairs = dict(r.split("=", 1) for r in a.roles if "=" in r)
    bad = [r for r in pairs if r not in ROLES] + [i for i in pairs.values() if not (pool / f"{i}.wav").exists()]
    if bad or len(pairs) != len(a.roles):
        err(f"bad role or candidate: {bad or a.roles}; roles are {', '.join(ROLES)}")
        return EXIT_USAGE
    base = voices_dir(a.base)
    dst = CASTS / a.name
    tmp = CASTS / f".{a.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for r in ROLES:
        src = (pool / pairs[r]) if r in pairs else (base / r)
        for ext in (".wav", ".txt"):
            shutil.copyfile(f"{src}{ext}", tmp / f"{r}{ext}")
    (tmp / "cast.json").write_text(_json.dumps({r: pairs.get(r, f"{a.base}:{r}") for r in ROLES}))
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    print(_json.dumps({"cast": a.name, "dir": str(dst), "roles": {r: pairs.get(r, f"{a.base}:{r}") for r in ROLES}}))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="anchor-voice", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch", help="render every line of shots.json to DIR/<id>.wav + manifest.json")
    b.add_argument("--engine", default="dia")
    b.add_argument("--voice", default="default", help="voice set name under voices/ or a directory")
    b.add_argument("--in", dest="inp", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--style", default="news", help="accepted for the contract; news is the only style")
    b.add_argument("--fallback", default="chatterbox", help="engine for lines the main engine fails, or none")
    b.add_argument("--takes", type=int, default=3, help="max takes per line (whisper-checked)")
    b.add_argument("--batch", type=int, default=int(os.environ.get("ANCHOR_VOICE_BATCH", "1")))
    b.add_argument("--budget", type=float, default=2100.0, help="seconds after which no more retries start")
    b.add_argument("--compile", action="store_true", default=os.environ.get("ANCHOR_VOICE_COMPILE") == "1",
                   help="torch.compile the Dia or Fish decoder (slow first run, cached after)")
    b.add_argument("--temperature", type=float, default=None, help="Dia/Fish sampling temperature (worker default)")
    b.add_argument("--seed", type=int, default=None,
                   help="Dia/Fish: one base seed for every line instead of a per-line hash (re-rolls still shift it)")
    b.add_argument("--recheck-voice", action="store_true",
                   help="on resume, apply the role gate (speaker + pitch) to earlier takes too")
    b.add_argument("--fresh", action="store_true",
                   help="ignore finished takes from an earlier run into the same --out (default: resume)")
    b.set_defaults(fn=cmd_batch)
    c = sub.add_parser("cast", help="build a named voice set from a candidate pool: role=ID ...")
    c.add_argument("name", nargs="?", help="cast name; use it later as --voice NAME")
    c.add_argument("roles", nargs="*", help="role=ID pairs, e.g. anchor=F3 coanchor=M2")
    c.add_argument("--pool", default="/mnt/anchor-voice/lab/pool",
                   help="dir of <ID>.wav + <ID>.txt candidate pins")
    c.add_argument("--base", default="default", help="set that fills roles not given")
    c.add_argument("--list", action="store_true", help="show the pool and existing casts")
    c.set_defaults(fn=cmd_cast)
    sub.add_parser("engines", help="list engines").set_defaults(fn=cmd_engines)
    sub.add_parser("doctor", help="check the install").set_defaults(fn=cmd_doctor)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
