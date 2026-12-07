"""Where the heavy things live. Root on archserver is nearly full, so engine venvs, model
weights and caches go under ANCHOR_VOICE_HOME: /mnt/anchor-voice when that ext4 image is
mounted, else ~/.local/share/anchor-voice. setup records the choice in ~/.config."""
from __future__ import annotations

import os
from pathlib import Path

CONF = Path.home() / ".config/anchor-voice/home"
REPO = Path(__file__).resolve().parents[2]
GPU_LOCK = os.environ.get("ANCHOR_VOICE_GPU_LOCK", "/tmp/morning-brief-gpu.lock")

ENGINES = {
    # name: (venv dir, worker module, model, sample rate)
    "dia": ("dia1", "anchor_voice.worker_dia", "nari-labs/Dia-1.6B-0626", 44100),
    "chatterbox": ("cbx", "anchor_voice.worker_cbx", "ResembleAI/chatterbox", 24000),
    "fish": ("fish", "anchor_voice.worker_fish", "fishaudio/fish-speech-1.5", 44100),
}
ROLES = ("anchor", "coanchor", "male", "female", "guest_male", "guest_female")


def home() -> Path:
    if os.environ.get("ANCHOR_VOICE_HOME"):
        return Path(os.environ["ANCHOR_VOICE_HOME"])
    if CONF.exists() and CONF.read_text().strip():
        return Path(CONF.read_text().strip())
    if os.path.ismount("/mnt/anchor-voice"):
        return Path("/mnt/anchor-voice")
    return Path.home() / ".local/share/anchor-voice"


def env() -> dict[str, str]:
    h = home()
    e = dict(os.environ)
    e.update(HF_HOME=str(h / "hf"), TORCH_HOME=str(h / "torch"), XDG_CACHE_HOME=str(h / "cache"),
             UV_CACHE_DIR=str(h / "uv-cache"), TMPDIR=str(h / "tmp"),
             PYTHONPATH=str(REPO / "src"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
             TOKENIZERS_PARALLELISM="false",
             # torch.compile caches: default under ~ (root disk), and reused across runs.
             TORCHINDUCTOR_CACHE_DIR=str(h / "inductor"), TRITON_CACHE_DIR=str(h / "triton"))
    return e


def venv_python(engine: str) -> Path:
    return home() / "venvs" / ENGINES[engine][0] / "bin/python"


CASTS = Path(os.environ.get("ANCHOR_VOICE_CASTS", "/mnt/anchor-voice/casts"))


def voices_dir(voice: str) -> Path:
    """A directory path, a cast made with `anchor-voice cast`, or a set shipped in the repo."""
    p = Path(voice)
    if p.is_dir():
        return p
    return CASTS / voice if (CASTS / voice).is_dir() else REPO / "voices" / voice
