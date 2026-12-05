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
               extra: list[str]) -> dict:
    py = venv_python(engine)
    if not py.exists():
        err(f"engine {engine} not installed ({py} missing); run ownbox update anchor-voice")
        return {}
    jobs = work / f"jobs-{engine}.json"
    res = work / f"results-{engine}.json"
    jobs.write_text(json.dumps(items, ensure_ascii=False))
    res.unlink(missing_ok=True)
    cmd = [str(py), "-m", ENGINES[engine][1], "--jobs", str(jobs), "--out", str(out),
           "--voices", str(vdir), "--results", str(res), *extra]
    e = env()
    Path(e["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    sp = home() / "venvs" / ENGINES[engine][0]
    libs = sorted(str(p) for p in sp.glob("lib/python3.*/site-packages/nvidia/*/lib"))
    e["LD_LIBRARY_PATH"] = ":".join(libs + [e.get("LD_LIBRARY_PATH", "")])
    r = subprocess.run(cmd, env=e, stderr=None if os.environ.get("ANCHOR_VOICE_VERBOSE") else subprocess.PIPE,
                       text=True)
    if r.returncode != 0:
        err(f"engine {engine} exited {r.returncode}: {(r.stderr or '')[-800:]}")
    if not res.exists():
        return {}
    return json.loads(res.read_text())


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
            extra += ["--batch", str(a.batch)] + (["--compile"] if a.compile else [])
        r = run_engine(a.engine, items, out, vdir, work, extra)
        for i, v in r.get("lines", {}).items():
            if v.get("ok"):
                produced[i] = {**v, "engine": a.engine}
        stats = {a.engine: r.get("stats")}
        left = [it for it in items if it["id"] not in produced]
        fb = a.fallback if a.fallback != "none" else None
        if left and fb and fb != a.engine:
            err(f"{len(left)} lines failed on {a.engine}; trying {fb}")
            r2 = run_engine(fb, left, out, vdir, work, ["--takes", "2"])
            for i, v in r2.get("lines", {}).items():
                if v.get("ok"):
                    produced[i] = {**v, "engine": fb}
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
    for repo in ("nari-labs/Dia-1.6B-0626", "ResembleAI/chatterbox", "mobiuslabsgmbh/faster-whisper-large-v3-turbo"):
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
                   help="torch.compile Dia's decoder (slow first run, cached after)")
    b.set_defaults(fn=cmd_batch)
    sub.add_parser("engines", help="list engines").set_defaults(fn=cmd_engines)
    sub.add_parser("doctor", help="check the install").set_defaults(fn=cmd_doctor)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
