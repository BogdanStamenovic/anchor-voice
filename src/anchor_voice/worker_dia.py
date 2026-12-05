"""Dia 1.6B worker. Runs inside the dia engine venv. Reads jobs.json, writes <id>.wav per take
kept, and results.json. Each role has a fixed audio prompt (voices/<set>/<role>.wav + .txt);
a line or a dialogue is generated with the prompt of its roles prepended as [S1]/[S2]."""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .qa import Checker, pace_ok
from .text import turns

SR = 44100
ACCEPT = 0.12   # WER at or below this ends the retries for a line
USABLE = 0.35   # best take worse than this counts as failed -> fallback engine


def log(*a):
    print("[dia]", *a, file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--budget", type=float, default=840.0)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--temperature", type=float, default=1.8)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--topk", type=int, default=45)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    jobs = json.loads(Path(a.jobs).read_text())
    out = Path(a.out)
    vdir = Path(a.voices)
    from dia.model import Dia
    m = Dia.from_pretrained("nari-labs/Dia-1.6B-0626", compute_dtype="float16")
    log(f"model loaded in {time.time() - t_start:.1f}s")
    chk = Checker()
    prompts: dict[tuple, tuple] = {}

    def prompt(roles: tuple[str, ...]):
        if roles not in prompts:
            wav, txt = [], []
            for tag, r in zip(("[S1]", "[S2]"), roles):
                x, sr = sf.read(vdir / f"{r}.wav", dtype="float32")
                assert sr == SR, f"{r}.wav must be {SR} Hz"
                wav += [x, np.zeros(int(0.25 * SR), np.float32)]
                txt.append(f"{tag} {(vdir / f'{r}.txt').read_text().strip()}")
            p = out / ("_prompt_" + "_".join(roles) + ".wav")
            sf.write(p, np.concatenate(wav), SR)
            prompts[roles] = (m.load_audio(str(p)), " ".join(txt) + " ")
            p.unlink()
        return prompts[roles]

    def plan(j):
        cast = j.get("cast")
        if cast:
            roles = (cast.get("S1", "anchor"), cast.get("S2", "coanchor"))
            text = " ".join(f"[{t}] {s}" for t, s in turns(j["text"]))
        else:
            roles = (j.get("speaker") or "anchor",)
            text = "[S1] " + j["text"].strip()
        return roles, text

    best: dict[str, dict] = {}
    pending = sorted(jobs, key=lambda j: len(j["text"]))
    gen_s = audio_s = 0.0
    peak = 0.0
    for take in range(a.takes):
        if not pending:
            break
        if take > 0 and time.time() - t_start > a.budget:
            log(f"budget {a.budget:.0f}s spent; no retry for {len(pending)} lines")
            break
        nxt = []
        for k in range(0, len(pending), a.batch):
            grp = pending[k:k + a.batch]
            if take > 0 and time.time() - t_start > a.budget:
                nxt += grp
                continue
            plans = [plan(j) for j in grp]
            ps = [prompt(r) for r, _ in plans]
            texts = [p[1] + t for p, (_, t) in zip(ps, plans)]
            # max_tokens counts the audio prompt's frames too (86 frames/s); without them a
            # dialogue with two 6 s prompts gets cut off mid-sentence.
            maxtok = max(int(p[0].shape[0] + 86 * (len(t.split()) / 2.2 + 3) * 1.3) for p, (_, t) in zip(ps, plans))
            seed = zlib.crc32(grp[0]["id"].encode()) + 7919 * take
            torch.manual_seed(seed)
            np.random.seed(seed % 2**32)
            t0 = time.time()
            res = m.generate(texts if len(grp) > 1 else texts[0],
                             audio_prompt=[p[0] for p in ps] if len(grp) > 1 else ps[0][0],
                             cfg_scale=a.cfg, temperature=a.temperature, top_p=a.top_p,
                             cfg_filter_top_k=a.topk, max_tokens=maxtok,
                             use_torch_compile=a.compile, verbose=False)
            dt = time.time() - t0
            gen_s += dt
            peak = max(peak, torch.cuda.max_memory_reserved() / 2**30)
            res = res if isinstance(res, list) else [res]
            for j, (roles, text), w in zip(grp, plans, res):
                if w is None or len(w) == 0:
                    nxt.append(j)
                    log(f"{j['id']} take {take + 1}: empty")
                    continue
                w = np.asarray(w, np.float32)
                dur = len(w) / SR
                audio_s += dur
                er, hyp = chk.score(w, SR, text)
                ok_pace = pace_ok(text, dur)
                score = er + (0 if ok_pace else 1.0)
                log(f"{j['id']} take {take + 1}: {dur:.1f}s WER {er:.2f}{'' if ok_pace else ' BAD PACE'} ({dt:.1f}s gen)")
                cur = best.get(j["id"])
                if cur is None or score < cur["score"]:
                    p = out / f"{j['id']}.wav"
                    sf.write(p, w, SR)
                    best[j["id"]] = {"path": str(p), "duration_s": round(dur, 3), "wer": round(er, 3),
                                     "score": score, "takes": take + 1, "hyp": hyp, "roles": list(roles)}
                else:
                    cur["takes"] = take + 1
                if score > ACCEPT:
                    nxt.append(j)
        pending = nxt
    for b in best.values():
        b["ok"] = b["score"] <= USABLE
    stats = {"gen_s": round(gen_s, 1), "audio_s": round(audio_s, 1),
             "rtf": round(gen_s / audio_s, 3) if audio_s else None, "peak_vram_gb": round(peak, 2),
             "wall_s": round(time.time() - t_start, 1)}
    Path(a.results).write_text(json.dumps({"lines": best, "stats": stats}, indent=1))
    log("stats", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
