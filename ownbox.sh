#!/usr/bin/env bash
# Full lifecycle for ownbox: setup | update | remove. Run from the checkout.
# The checkout gets only a tiny stdlib venv. Engine venvs (torch, ~5 GB each), model weights
# (~12 GB) and caches live under ANCHOR_VOICE_HOME, off the nearly full root disk:
# /mnt/anchor-voice when that ext4 image is mounted, else ~/.local/share/anchor-voice.
# Idempotent and rollback-safe: setup/update never delete weights; only remove asks.
set -euo pipefail
cd "$(dirname "$0")"

CONF_DIR="$HOME/.config/anchor-voice"
if [ -n "${ANCHOR_VOICE_HOME:-}" ]; then AV="$ANCHOR_VOICE_HOME"
elif [ -s "$CONF_DIR/home" ]; then AV="$(cat "$CONF_DIR/home")"
elif mountpoint -q /mnt/anchor-voice; then AV=/mnt/anchor-voice
else AV="$HOME/.local/share/anchor-voice"; fi

export UV_CACHE_DIR="$AV/uv-cache" HF_HOME="$AV/hf" TORCH_HOME="$AV/torch" XDG_CACHE_HOME="$AV/cache" TMPDIR="$AV/tmp"
export UV_HTTP_TIMEOUT=600
TORCH_IDX=https://download.pytorch.org/whl/cu124
# Pinned: the nari-labs/dia commit this was measured on (2026-12-05).
DIA_REF=876125e461a03b157ec905b0fe8b57a0f8b9e7a0
# fish-speech v1.5.1, the code release matching the ungated fishaudio/fish-speech-1.5 weights.
FISH_REF=58046eaa1a4cefb0c8cc3a3a667b34186ea02dde

say() { echo "anchor-voice: $*" >&2; }

front() {
  [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -e .
}

home_dirs() {
  mkdir -p "$AV"/{venvs,hf,torch,cache,tmp,uv-cache,descript} "$CONF_DIR"
  echo "$AV" > "$CONF_DIR/home"
  local free; free=$(df -BG --output=avail "$AV" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 4 ] || say "WARNING: only ${free} GB free at $AV; engines and weights need ~20 GB"
  # descript-audio-codec hardcodes ~/.cache/descript for its weights; keep them off root.
  if [ ! -L "$HOME/.cache/descript" ]; then
    mkdir -p "$HOME/.cache"
    if [ -d "$HOME/.cache/descript" ]; then cp -an "$HOME/.cache/descript/." "$AV/descript/" && rm -rf "$HOME/.cache/descript"; fi
    ln -s "$AV/descript" "$HOME/.cache/descript"
  fi
}

engines() {
  local common=(faster-whisper==1.2.1 whisper-normalizer "av<16" "setuptools<81" soundfile numpy)
  local V="$AV/venvs/dia1"
  [ -x "$V/bin/python" ] || uv venv -q --python 3.11 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match --extra-index-url "$TORCH_IDX" \
    torch==2.6.0 torchaudio==2.6.0 triton==3.2.0 descript-audio-codec huggingface-hub pydantic safetensors resemblyzer librosa "${common[@]}"
  # --no-deps: upstream also pulls gradio, which the batch path never uses.
  uv pip install -q --python "$V/bin/python" --no-deps "nari-tts @ git+https://github.com/nari-labs/dia@$DIA_REF"
  V="$AV/venvs/cbx"
  [ -x "$V/bin/python" ] || uv venv -q --python 3.11 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match --extra-index-url "$TORCH_IDX" \
    chatterbox-tts==0.1.7 "${common[@]}"
  V="$AV/venvs/fish"
  [ -x "$V/bin/python" ] || uv venv -q --python 3.11 "$V"
  # fish-speech's own dependency list pulls gradio, funasr, modelscope, wandb and pyaudio
  # (needs portaudio headers) for its web UI, ASR and training; the TTS path needs none of
  # them. So: the inference dependencies by hand, then the package with --no-deps.
  # torch<=2.4.1 is upstream's "stable" pin; numpy<=1.26.4 and pydantic 2.9.2 are theirs too.
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match --extra-index-url "$TORCH_IDX" \
    torch==2.4.1 torchaudio==2.4.1 "numpy<=1.26.4" "transformers>=4.45.2,<4.50" "lightning>=2.1.0" "hydra-core>=1.3.2" \
    einops librosa rich loguru loralib pyrootutils click vector_quantize_pytorch==1.14.24 "einx[torch]==0.2.2" \
    "tiktoken>=0.8.0" pydantic==2.9.2 natsort cachetools ormsgpack zstandard huggingface-hub resemblyzer \
    faster-whisper==1.2.1 whisper-normalizer "av<16" "setuptools<81" soundfile
  uv pip install -q --python "$V/bin/python" --no-deps "fish-speech @ git+https://github.com/fishaudio/fish-speech@$FISH_REF"
}

weights() {
  # hf download is a no-op for files already present, so update keeps the weights.
  local hf=(uvx -q --from huggingface_hub hf download)
  ( cd "$AV" && "${hf[@]}" nari-labs/Dia-1.6B-0626 >/dev/null \
    && "${hf[@]}" ResembleAI/chatterbox ve.safetensors t3_cfg.safetensors s3gen.safetensors tokenizer.json conds.pt >/dev/null \
    && "${hf[@]}" fishaudio/fish-speech-1.5 >/dev/null \
    && "${hf[@]}" mobiuslabsgmbh/faster-whisper-large-v3-turbo >/dev/null )
  # DAC codec weights (~300 MB): downloaded by the dac package on first load; do it now.
  "$AV/venvs/dia1/bin/python" -c "import dac; dac.utils.download(model_type='44khz')" >/dev/null
}

case "${1:-}" in
  setup|update)
    home_dirs; front; engines; weights
    .venv/bin/anchor-voice doctor >/dev/null || say "doctor reports problems; run 'anchor-voice doctor'"
    ;;
  remove)
    rm -rf .venv
    if [ -t 0 ]; then
      read -r -p "Delete engine venvs and model weights in $AV (~20 GB)? [y/N] " ans
      if [ "$ans" = y ]; then
        rm -rf "$AV"/{venvs,hf,torch,cache,tmp,uv-cache,descript}
        [ -L "$HOME/.cache/descript" ] && rm -f "$HOME/.cache/descript"
        rm -rf "$CONF_DIR"; say "deleted"
      fi
    else
      say "kept engine venvs and weights in $AV (non-interactive; rerun 'ownbox remove' in a terminal or delete by hand)"
    fi
    ;;
  *) echo "usage: $0 setup|update|remove" >&2; exit 2 ;;
esac
