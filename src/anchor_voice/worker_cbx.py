"""Chatterbox worker: the per-line fallback when Dia fails a line after its retries.
Every role is cloned from the same fixed reference clip Dia uses, so a fallback line keeps
roughly the same voice. Dialogues are rendered turn by turn and joined; nonverbals are
dropped (Chatterbox would read them aloud)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .qa import Checker, pace_ok
from .text import strip_nonverbals, turns


def log(*a):
    print("[chatterbox]", *a, file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--exaggeration", type=float, default=0.6)
    ap.add_argument("--cfg", type=float, default=0.4)
    ap.add_argument("--budget", type=float, default=None)  # the CLI sends it to every engine; unused here
    a = ap.parse_args()
    t_start = time.time()
    jobs = json.loads(Path(a.jobs).read_text())
    out, vdir = Path(a.out), Path(a.voices)
    from chatterbox.tts import ChatterboxTTS
    m = ChatterboxTTS.from_pretrained(device="cuda")
    sr = m.sr
    chk = Checker()
    conds: dict[str, object] = {}

    def say(role: str, text: str) -> np.ndarray:
        if role not in conds:
            m.prepare_conditionals(str(vdir / f"{role}.wav"), exaggeration=a.exaggeration)
            conds[role] = m.conds
        m.conds = conds[role]
        w = m.generate(text, exaggeration=a.exaggeration, cfg_weight=a.cfg)
        return w.squeeze(0).cpu().numpy().astype(np.float32)

    best = {}
    for j in jobs:
        cast = j.get("cast") or {}
        parts = [(cast.get(t, "anchor") if cast else (j.get("speaker") or "anchor"), strip_nonverbals(s))
                 for t, s in turns(j["text"])]
        for take in range(a.takes):
            torch.manual_seed(1000 + take)
            gap = np.zeros(int(0.35 * sr), np.float32)
            segs = []
            for role, s in parts:
                if s:
                    segs += [say(role, s), gap]
            w = np.concatenate(segs[:-1]) if segs else np.zeros(1, np.float32)
            dur = len(w) / sr
            er, hyp = chk.score(w, sr, j["text"])
            score = er + (0 if pace_ok(j["text"], dur) else 1.0)
            log(f"{j['id']} take {take + 1}: {dur:.1f}s WER {er:.2f}")
            if j["id"] not in best or score < best[j["id"]]["score"]:
                p = out / f"{j['id']}.wav"
                sf.write(p, w, sr)
                best[j["id"]] = {"path": str(p), "duration_s": round(dur, 3), "wer": round(er, 3),
                                 "score": score, "takes": take + 1, "hyp": hyp, "ok": True}
            if score <= 0.12:
                break
    Path(a.results).write_text(json.dumps({"lines": best, "stats": {"wall_s": round(time.time() - t_start, 1)}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
