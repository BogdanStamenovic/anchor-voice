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


class VoiceCheck:
    """Does a take sound like its role? Resemblyzer embedding of the take against every
    role's reference clip. Measured on the 2026-12-05 brief: Dia put only 19 of 38
    single-speaker lines nearest their own role (anchor lines drifting male, co-anchor
    lines female); Chatterbox 38/38. A screen, not a verdict: the embedding is a cheap
    speaker-ID model and the Kokoro-made references sit closer to each other than real
    voices would. Absent resemblyzer, the check is skipped (quality degrades, nothing fails)."""

    MARGIN = 0.03   # another role must beat the intended one by this much to count as wrong
    # Only a gender flip counts: the two Kokoro American male refs (coanchor am_michael,
    # guest_male am_fenrir) are close enough that male-for-male confusions were 4 of the 21
    # flags on 2026-12-05 and are not audible as "the wrong person" in a news read.
    GROUP = {"anchor": "f", "female": "f", "guest_female": "f",
             "coanchor": "m", "male": "m", "guest_male": "m"}

    def __init__(self, voice_dir, roles):
        from pathlib import Path
        from resemblyzer import VoiceEncoder, preprocess_wav
        import soundfile as sf
        self._pre = preprocess_wav
        self.enc = VoiceEncoder("cpu", verbose=False)
        self.ref = {}
        for r in roles:
            p = Path(voice_dir) / f"{r}.wav"
            if p.exists():
                x, sr = sf.read(p, dtype="float32")
                self.ref[r] = self._embed(x, sr)

    def _embed(self, x, sr):
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        return self.enc.embed_utterance(self._pre(x, 16000))

    # Pitch gate (median f0 of voiced frames, pyin), set by the morning-brief manager after
    # listening: female roles >= 165 Hz, male roles <= 150 Hz. The flipped takes of
    # 2026-12-05 measured 85-127 Hz for the anchor and 218 Hz for the co-anchor.
    F0_MIN = {"f": 165.0}
    F0_MAX = {"m": 150.0}

    @staticmethod
    def median_f0(x16):
        import librosa
        f, v, _ = librosa.pyin(x16, fmin=60, fmax=400, sr=16000, frame_length=1024)
        f = f[v & ~np.isnan(f)]
        return float(np.median(f)) if len(f) > 10 else None

    def check(self, wav, sr, role):
        """-> (ok, own similarity, nearest role, median f0)"""
        if role not in self.ref:
            return True, 1.0, role, None
        x = np.asarray(wav, np.float32)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        e = self.enc.embed_utterance(self._pre(x, 16000))
        sims = {r: float(e @ v) for r, v in self.ref.items()}
        near = max(sims, key=sims.get)
        ok = (near == role or sims[near] - sims[role] < self.MARGIN
              or self.GROUP.get(near) == self.GROUP.get(role))
        f0 = None
        try:
            f0 = self.median_f0(x)
        except Exception:  # noqa: BLE001 - no librosa: embedding only
            pass
        g = self.GROUP.get(role)
        if f0 is not None:
            if g in self.F0_MIN and f0 < self.F0_MIN[g]:
                ok = False
            if g in self.F0_MAX and f0 > self.F0_MAX[g]:
                ok = False
        return ok, round(sims[role], 3), near, (round(f0) if f0 else None)

    def check_dialogue(self, wav, sr, roles, text=""):
        """Two roles of different gender in one take: each must own a real share of the
        voiced frames in its pitch band, at least 40 % of its share of the words (15 % when
        the text is unknown). Turns are not aligned to timestamps, so this catches a dialogue
        rendered in one gender, not a single swapped turn. Same-gender pairs pass."""
        ga, gb = self.GROUP.get(roles[0]), self.GROUP.get(roles[1])
        if ga == gb:
            return True, None
        import librosa
        x = np.asarray(wav, np.float32)
        if sr != 16000:
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        f, v, _ = librosa.pyin(x, fmin=60, fmax=400, sr=16000, frame_length=1024)
        f = f[v & ~np.isnan(f)]
        if len(f) < 20:
            return False, None
        hi = float(np.mean(f >= self.F0_MIN["f"]))
        lo = float(np.mean(f <= self.F0_MAX["m"]))
        need = {"S1": 0.15, "S2": 0.15}
        if text:
            from .text import strip_nonverbals, turns
            w = {"S1": 0, "S2": 0}
            for tag, t in turns(text):
                w[tag] += len(strip_nonverbals(t).split())
            tot = max(1, w["S1"] + w["S2"])
            need = {k: 0.4 * w[k] / tot for k in w}
        band = {"f": hi, "m": lo}
        ok = band[ga] >= need["S1"] and band[gb] >= need["S2"]
        return ok, (round(hi, 2), round(lo, 2))


def ends_ok(text: str, hyp: str) -> bool:
    """Did the take reach the end of the line? Dia sometimes stops a word early
    ("...wants the order with-", "...Panama had one hundred ninety-one [countries]": 3 of
    7 lines on 2026-12-05). The overall WER barely moves for one lost word, so the last word
    is checked on its own against the last three heard."""
    import difflib

    from .text import normalize, spoken_words

    want = normalize(spoken_words(text)).split()
    got = normalize(hyp).split()
    if not want:
        return True
    if not got:
        return False
    last = want[-1]
    return any(difflib.SequenceMatcher(None, last, g).ratio() >= 0.75 for g in got[-3:])
