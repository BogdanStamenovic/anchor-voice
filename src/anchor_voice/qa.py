"""Whisper intelligibility check, run inside an engine venv (needs faster-whisper)."""
from __future__ import annotations

import os

import numpy as np

from .text import spoken_words, wer


class Checker:
    """large-v3-turbo on the GPU when it fits, else on the CPU.

    Production run 2026-12-05: after ~40 Dia takes, CTranslate2 could not allocate next to
    Dia's PyTorch cache ("CUDA failed with error out of memory") and the exception ended the
    worker. Now the caller empties the torch cache first, and an OOM switches the checker to
    the CPU for the rest of the run instead of raising."""

    def __init__(self, model: str = "large-v3-turbo", device: str = os.environ.get("ANCHOR_VOICE_CHECK_DEVICE", "cuda")):
        # small.en (beam 1) dropped the second turn of a two-voice clip (WER 0.56 on audio
        # that large-v3-turbo transcribed perfectly), so the check uses turbo: ~1.6 GB VRAM.
        from faster_whisper import WhisperModel
        self._WM, self._name = WhisperModel, model
        self.m = None
        if device == "cuda":
            try:
                self.m = WhisperModel(model, device="cuda", compute_type="float16")
            except Exception:  # noqa: BLE001 - no CUDA libs or no memory: CPU still works
                self.m = None
        if self.m is None:
            self._to_cpu()

    def _to_cpu(self):
        self.m = None
        self.m = self._WM(self._name, device="cpu", compute_type="int8", cpu_threads=4)
        self.device = "cpu"

    def _run(self, x: np.ndarray) -> str:
        segs, _ = self.m.transcribe(x, language="en", beam_size=1, condition_on_previous_text=False)
        return " ".join(s.text for s in segs).strip()

    def score(self, wav: np.ndarray, sr: int, text: str) -> tuple[float, str]:
        x = wav.astype(np.float32)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        try:
            hyp = self._run(x)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print("[qa] GPU out of memory for whisper; checking on the CPU from now on", flush=True,
                  file=__import__("sys").stderr)
            self._to_cpu()
            hyp = self._run(x)
        return wer(spoken_words(text), hyp), hyp


def pace_ok(text: str, dur: float) -> bool:
    """Words per second within what a human can say: catches runaway takes (Dia sometimes
    keeps babbling to max_tokens) and truncated ones."""
    n = len(spoken_words(text).split())
    if dur <= 0.3:
        return False
    wps = n / dur
    return 1.2 <= wps <= 4.8
