"""Dia 1.6B worker. Runs inside the dia engine venv.

Each role has a fixed audio prompt (voices/<set>/<role>.wav + .txt). A line, or a chunk of a
long line, is generated with its roles' prompts prepended as [S1]/[S2], whisper-checked and
retried. Long lines are split into chunks (Dia's decoder holds 3072 frames, about 35 s,
*including* the prompt; past that the production run of 2026-12-05 died on the longest
lines) and the chunks are joined.

Crash safety: results.json is rewritten after every take, chunk wavs live in
<out>/.work/units/, and a rerun with the same --results resumes: chunks that already passed
are not generated again."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .qa import Checker, VoiceCheck, ends_ok, pace_ok
from .home import ROLES
from .text import spoken_words, turns

SR = 44100
FPS = 86            # Dia/DAC frames per second
MAX_FRAMES = 3072   # decoder max_position_embeddings
ACCEPT = 0.12       # WER at or below this ends the retries for a chunk
USABLE = 0.35       # best take worse than this counts as failed -> fallback engine
MAX_WORDS = 34      # words per chunk: about 14 s of speech, under Dia's 20 s naturalness limit
GAP = 0.25          # seconds of silence between joined chunks


def log(*a):
    print("[dia]", *a, file=sys.stderr, flush=True)


def sentences(t: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def pack(parts: list[str], limit: int) -> list[str]:
    out, cur = [], []
    for p in parts:
        if cur and len(spoken_words(" ".join(cur + [p])).split()) > limit:
            out.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        out.append(" ".join(cur))
    return out


def units_for(j: dict) -> list[dict]:
    """Split an item into generation units. Each unit: roles (S1 role, optional S2 role) and
    a tagged text that starts with [S1], as Dia wants."""
    cast = j.get("cast")
    if not cast:
        role = j.get("speaker") or "anchor"
        chunks = pack(sentences(spoken_text(j["text"])), MAX_WORDS)
        return [{"roles": [role], "text": "[S1] " + c} for c in chunks]
    # Dialogue: keep whole turns together; a turn longer than the limit is split by sentence.
    tt: list[tuple[str, str]] = []
    for tag, s in turns(j["text"]):
        for c in pack(sentences(s), MAX_WORDS):
            tt.append((tag, c))
    groups, cur = [], []
    for tag, s in tt:
        if cur and len(spoken_words(" ".join(x for _, x in cur + [(tag, s)])).split()) > MAX_WORDS:
            groups.append(cur)
            cur = []
        cur.append((tag, s))
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        first = g[0][0]
        other = "S2" if first == "S1" else "S1"
        roles = [cast.get(first, "anchor"), cast.get(other, "coanchor")]
        # Re-tag so the chunk opens with [S1] whoever speaks first.
        text = " ".join(f"[{'S1' if tag == first else 'S2'}] {s}" for tag, s in g)
        if all(tag == first for tag, _ in g):
            roles = roles[:1]
        out.append({"roles": roles, "text": text})
    return out


# Dia 1.6B's trained nonverbal is "(chuckle)"; its README warns that unlisted tags cause
# artifacts. morning-brief's whitelist says "(chuckles)", so translate at the model boundary.
DIA_TAGS = {"(chuckles)": "(chuckle)"}


def dia_text(t: str) -> str:
    for k, v in DIA_TAGS.items():
        t = re.sub(re.escape(k), v, t, flags=re.I)
    return t


def spoken_text(t: str) -> str:
    return re.sub(r"\[S[12]\]\s*", "", t).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)  # kept for the CLI; units run one by one
    ap.add_argument("--budget", type=float, default=2100.0)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--temperature", type=float, default=1.8)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--topk", type=int, default=45)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="one base seed for every chunk (default: a per-chunk hash of its id)")
    ap.add_argument("--recheck-voice", action="store_true",
                    help="on resume, run the role gate on takes made before it existed")
    ap.add_argument("--assemble-only", action="store_true",
                    help="no generation: join the chunks already rendered (after a crash)")
    a = ap.parse_args()
    t_start = time.time()
    jobs = json.loads(Path(a.jobs).read_text())
    out = Path(a.out)
    udir = out / ".work" / "units"
    udir.mkdir(parents=True, exist_ok=True)
    vdir = Path(a.voices)
    res_path = Path(a.results)

    # Plan units; resume from an earlier results.json for the same texts.
    units: dict[str, dict] = {}
    order: dict[str, list[str]] = {}
    for j in jobs:
        order[j["id"]] = []
        for k, u in enumerate(units_for(j)):
            uid = f"{j['id']}~{k}"
            units[uid] = {**u, "item": j["id"], "best": None, "tried": 0}
            order[j["id"]].append(uid)
    prev = {}
    if res_path.exists():
        try:
            prev = json.loads(res_path.read_text()).get("units", {})
        except (OSError, ValueError):
            prev = {}
    for uid, u in units.items():
        p = prev.get(uid)
        if p and p.get("text") == u["text"] and Path(p["path"]).exists():
            u["best"], u["tried"] = p, p.get("takes", 1)
    if a.recheck_voice:
        # Takes from a run without the voice gate: re-check them (CPU) so only takes that
        # miss their role, or the words, are rendered again.
        try:
            vc0 = VoiceCheck(vdir, ROLES)
            for uid, u in units.items():
                b = u["best"]
                if b and len(u["roles"]) == 2 and "voice_ok" not in b:
                    x, sr = sf.read(b["path"], dtype="float32")
                    ok, f0 = vc0.check_dialogue(x, sr, u["roles"], u["text"])
                    b.update(voice_ok=ok, f0=f0)
                    if not ok:
                        b["score"] = b["score"] + 0.5
                        log(f"{uid}: earlier dialogue take is one gender only (bands {f0}); re-rolling")
                if b and len(u["roles"]) == 1 and "voice_ok" not in b:
                    x, sr = sf.read(b["path"], dtype="float32")
                    ok, sim, near, f0 = vc0.check(x, sr, u["roles"][0])
                    b.update(voice_ok=ok, voice_sim=sim, voice_nearest=near, f0=f0)
                    if not ok:
                        b["score"] = b["score"] + 0.5
                        log(f"{uid}: earlier take fails the role gate (nearest {near}, f0 {f0}); re-rolling")
        except Exception as e:  # noqa: BLE001
            log(f"recheck unavailable: {e!r}")
    resumed = sum(1 for u in units.values() if u["best"] and u["best"]["score"] <= ACCEPT)
    stats = {"gen_s": 0.0, "audio_s": 0.0, "peak_vram_gb": 0.0, "errors": 0, "units": len(units),
             "resumed_units": resumed}

    def assemble() -> dict:
        lines = {}
        for iid, uids in order.items():
            us = [units[u] for u in uids]
            if not all(u["best"] for u in us):
                continue
            p = out / f"{iid}.wav"
            gap = np.zeros(int(GAP * SR), np.float32)
            parts = []
            for u in us:
                parts += [sf.read(u["best"]["path"], dtype="float32")[0], gap]
            w = np.concatenate(parts[:-1])
            tmp = p.with_suffix(".tmp.wav")
            sf.write(tmp, w, SR)
            os.replace(tmp, p)
            n = [len(spoken_words(u["text"]).split()) for u in us]
            er = sum(u["best"]["wer"] * k for u, k in zip(us, n)) / max(1, sum(n))
            lines[iid] = {"path": str(p), "duration_s": round(len(w) / SR, 3), "wer": round(er, 3),
                          "takes": max(u["best"]["takes"] for u in us), "chunks": len(us),
                          "ok": all(u["best"]["score"] <= USABLE for u in us),
                          "score": max(u["best"]["score"] for u in us)}
        return lines

    def save(final: bool = False):
        st = {**stats, "gen_s": round(stats["gen_s"], 1), "audio_s": round(stats["audio_s"], 1),
              "rtf": round(stats["gen_s"] / stats["audio_s"], 3) if stats["audio_s"] else None,
              "wall_s": round(time.time() - t_start, 1), "final": final}
        doc = {"units": {k: {**(u["best"] or {}), "text": u["text"]} for k, u in units.items() if u["best"]},
               "lines": assemble() if final else {}, "stats": st}
        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, res_path)

    todo = [uid for uid, u in units.items() if not (u["best"] and u["best"]["score"] <= ACCEPT)]
    log(f"{len(jobs)} lines -> {len(units)} chunks; {resumed} already done, {len(todo)} to render")
    if todo and not a.assemble_only:
        from dia.model import Dia
        m = Dia.from_pretrained("nari-labs/Dia-1.6B-0626", compute_dtype="float16")
        log(f"model loaded in {time.time() - t_start:.1f}s")
        chk = Checker()
        try:
            vchk = VoiceCheck(vdir, ROLES)
        except Exception as e:  # noqa: BLE001 - optional: without it only words are checked
            log(f"voice check unavailable ({e!r}); checking words only")
            vchk = None
        prompts: dict[tuple, tuple] = {}

        def prompt(roles: tuple[str, ...]):
            if roles not in prompts:
                wav, txt = [], []
                for tag, r in zip(("[S1]", "[S2]"), roles):
                    x, sr = sf.read(vdir / f"{r}.wav", dtype="float32")
                    assert sr == SR, f"{r}.wav must be {SR} Hz"
                    wav += [x, np.zeros(int(0.25 * SR), np.float32)]
                    txt.append(f"{tag} {(vdir / f'{r}.txt').read_text().strip()}")
                p = udir / ("_prompt_" + "_".join(roles) + ".wav")
                sf.write(p, np.concatenate(wav), SR)
                prompts[roles] = (m.load_audio(str(p)), " ".join(txt) + " ")
                p.unlink()
            return prompts[roles]

        fatal = False
        for take in range(a.takes):
            if not todo or fatal:
                break
            if take > 0 and time.time() - t_start > a.budget:
                log(f"budget {a.budget:.0f}s spent; no retry for {len(todo)} chunks")
                break
            nxt = []
            for uid in sorted(todo, key=lambda x: len(units[x]["text"])):
                u = units[uid]
                if fatal or (take > 0 and time.time() - t_start > a.budget):
                    nxt.append(uid)
                    continue
                try:
                    pr = prompt(tuple(u["roles"]))
                    est = FPS * (len(spoken_words(u["text"]).split()) / 2.2 + 3) * 1.3
                    maxtok = int(min(MAX_FRAMES, pr[0].shape[0] + est))
                    seed = (zlib.crc32(uid.encode()) if a.seed is None else a.seed) + 7919 * u["tried"]
                    torch.manual_seed(seed)
                    np.random.seed(seed % 2**32)
                    t0 = time.time()
                    w = m.generate(pr[1] + dia_text(u["text"]), audio_prompt=pr[0], cfg_scale=a.cfg,
                                   temperature=a.temperature, top_p=a.top_p, cfg_filter_top_k=a.topk,
                                   max_tokens=maxtok, use_torch_compile=a.compile, verbose=False)
                    dt = time.time() - t0
                    stats["gen_s"] += dt
                    stats["peak_vram_gb"] = max(stats["peak_vram_gb"], round(torch.cuda.max_memory_reserved() / 2**30, 2))
                except torch.cuda.OutOfMemoryError:
                    stats["errors"] += 1
                    log(f"{uid}: CUDA out of memory\n{traceback.format_exc(limit=2)}")
                    torch.cuda.empty_cache()
                    nxt.append(uid)
                    continue
                except Exception as e:  # noqa: BLE001 - one bad chunk must not end the batch
                    stats["errors"] += 1
                    log(f"{uid}: generation failed: {e!r}\n{traceback.format_exc(limit=3)}")
                    if "CUDA error" in str(e) or "device-side" in str(e):
                        fatal = True   # the context is unusable; save and let the CLI fall back
                    nxt.append(uid)
                    continue
                u["tried"] += 1
                if w is None or len(w) == 0:
                    log(f"{uid} take {u['tried']}: empty")
                    nxt.append(uid)
                    continue
                w = np.asarray(w, np.float32)
                dur = len(w) / SR
                stats["audio_s"] += dur
                torch.cuda.empty_cache()   # give CTranslate2 room next to Dia's torch cache
                try:
                    er, hyp = chk.score(w, SR, u["text"])
                except Exception as e:  # noqa: BLE001 - an unscorable take is kept, never fatal
                    stats["errors"] += 1
                    log(f"{uid}: whisper check failed: {e!r}")
                    er, hyp = 1.0, ""
                ok_pace = pace_ok(u["text"], dur)
                ok_end = ends_ok(u["text"], hyp)
                ok_voice, vsim, vnear, vf0 = True, None, None, None
                if vchk is not None and len(u["roles"]) == 1:
                    try:
                        ok_voice, vsim, vnear, vf0 = vchk.check(w, SR, u["roles"][0])
                    except Exception as e:  # noqa: BLE001
                        log(f"{uid}: voice check failed: {e!r}")
                elif vchk is not None and len(u["roles"]) == 2:
                    try:
                        ok_voice, vf0 = vchk.check_dialogue(w, SR, u["roles"], u["text"])
                        vnear = "one gender only" if not ok_voice else None
                    except Exception as e:  # noqa: BLE001
                        log(f"{uid}: dialogue voice check failed: {e!r}")
                # Wrong voice costs like a bad line but less than garbage: if every take
                # drifts, the one with the right words still wins.
                score = er + (0 if ok_pace else 1.0) + (0 if ok_voice else 0.5) + (0 if ok_end else 0.5)
                log(f"{uid} take {u['tried']}: {dur:.1f}s WER {er:.2f}{'' if ok_pace else ' BAD PACE'}{'' if ok_end else ' CUT SHORT'}"
                    f"{'' if ok_voice else f' WRONG VOICE (nearest {vnear}, own {vsim}, f0 {vf0})'} ({dt:.1f}s gen)")
                if u["best"] is None or score < u["best"]["score"]:
                    p = udir / f"{uid}.wav"
                    sf.write(p, w, SR)
                    u["best"] = {"path": str(p), "wer": round(er, 3), "score": score, "hyp": hyp,
                                 "voice_ok": ok_voice, "voice_sim": vsim, "voice_nearest": vnear, "f0": vf0,
                                 "takes": u["tried"], "roles": u["roles"]}
                else:
                    u["best"]["takes"] = u["tried"]
                if score > ACCEPT:
                    nxt.append(uid)
                save()
            todo = nxt
    save(final=True)
    log("stats", json.loads(res_path.read_text())["stats"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
