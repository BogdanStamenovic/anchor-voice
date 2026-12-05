"""Whisper intelligibility check, run inside an engine venv (needs faster-whisper)."""
from __future__ import annotations

import os

import numpy as np

from .text import spoken_words, wer


class Checker:
    def __init__(self, model: str = "large-v3-turbo", device: str = os.environ.get("ANCHOR_VOICE_CHECK_DEVICE", "cuda")):
        # small.en (beam 1) dropped the second turn of a two-voice clip (WER 0.56 on audio
        # that large-v3-turbo transcribed perfectly), so the check uses turbo: ~1.6 GB VRAM.
        from faster_whisper import WhisperModel
        try:
            self.m = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8")
        except Exception:  # noqa: BLE001 - no CUDA libs for ctranslate2: CPU still works
            self.m = WhisperModel(model, device="cpu", compute_type="int8")

    def score(self, wav: np.ndarray, sr: int, text: str) -> tuple[float, str]:
        x = wav.astype(np.float32)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        segs, _ = self.m.transcribe(x, language="en", beam_size=1, condition_on_previous_text=False)
        hyp = " ".join(s.text for s in segs).strip()
        return wer(spoken_words(text), hyp), hyp


def pace_ok(text: str, dur: float) -> bool:
    """Words per second within what a human can say: catches runaway takes (Dia sometimes
    keeps babbling to max_tokens) and truncated ones."""
    n = len(spoken_words(text).split())
    if dur <= 0.3:
        return False
    wps = n / dur
    return 1.2 <= wps <= 4.8
