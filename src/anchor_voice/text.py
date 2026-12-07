"""Text helpers shared by the front end and the workers (stdlib only)."""
from __future__ import annotations

import re

NONVERBALS = ("laughs", "chuckles", "clears throat", "sighs", "gasps", "sniffs", "inhales",
              "exhales", "groans", "coughs")
NV_RE = re.compile(r"\((?:%s)\)" % "|".join(NONVERBALS), re.I)
TAG_RE = re.compile(r"\[(S[12])\]")


def strip_nonverbals(t: str) -> str:
    return re.sub(r"\s+", " ", NV_RE.sub(" ", t)).strip()


# Fish Audio's emotion markers (OpenAudio S1 and later) for the whitelist entries that have an
# equivalent; the rest are stripped. fish-speech 1.5, the engine installed here, has no
# markers: measured 2026-12-07, it read "(laughing)" aloud as the word "Laughing", so the fish
# worker strips everything unless run with --markers on a marker-capable model.
FISH_MARKERS = {"laughs": "(laughing)", "chuckles": "(chuckling)", "sighs": "(sighing)",
                "groans": "(groaning)", "gasps": "(surprised)", "exhales": "(relieved)"}


def fish_text(t: str, markers: bool = False) -> str:
    if markers:
        t = NV_RE.sub(lambda m: " %s " % FISH_MARKERS.get(m.group(0)[1:-1].lower(), ""), t)
    return strip_nonverbals(t)


def turns(text: str) -> list[tuple[str, str]]:
    """'[S1] a [S2] b' -> [('S1','a'),('S2','b')]; untagged text is one S1 turn."""
    parts = TAG_RE.split(text)
    if len(parts) == 1:
        return [("S1", text.strip())]
    out = []
    if parts[0].strip():
        out.append(("S1", parts[0].strip()))
    for i in range(1, len(parts), 2):
        if parts[i + 1].strip():
            out.append((parts[i], parts[i + 1].strip()))
    return out


def spoken_words(text: str) -> str:
    """What whisper should hear: tags and whitelisted nonverbals removed."""
    return strip_nonverbals(TAG_RE.sub(" ", text))


_norm = None


def normalize(t: str) -> str:
    global _norm
    t = t.replace("Č", "Ch").replace("č", "ch").replace("Ć", "Ch").replace("ć", "ch")
    t = t.replace("Š", "Sh").replace("š", "sh").replace("Ž", "Zh").replace("ž", "zh").replace("đ", "dj")
    if _norm is None:
        try:
            from whisper_normalizer.english import EnglishTextNormalizer
            _norm = EnglishTextNormalizer()
        except Exception:  # noqa: BLE001 - front end has no deps; fall back to a crude one
            _norm = False
    if _norm:
        return _norm(t)
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower()).strip()


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)
