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
say() { echo "anchor-voice: $*" >&2; }

front() {
  [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -e .
}

home_dirs() {
  mkdir -p "$AV"/{venvs,hf,torch,cache,tmp,uv-cache} "$CONF_DIR"
  echo "$AV" > "$CONF_DIR/home"
  local free; free=$(df -BG --output=avail "$AV" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 4 ] || say "WARNING: only ${free} GB free at $AV; the engine and weights need ~9 GB"
}

engines() {
  local V="$AV/venvs/cbx"
  [ -x "$V/bin/python" ] || uv venv -q --python 3.11 "$V"
  uv pip install -q --python "$V/bin/python" --index-strategy unsafe-best-match --extra-index-url "$TORCH_IDX" \
    chatterbox-tts==0.1.7 faster-whisper==1.2.1 whisper-normalizer "av<16" "setuptools<81" soundfile numpy
}

retired() {
  # Dia 1.6B and fish-speech 1.5 were dropped on 2026-12-07 (Bogdan: Chatterbox only).
  # An update removes what older versions installed for them: ~5 GB of venvs and ~12 GB of
  # weights. Re-adding an engine is a git revert plus an update.
  rm -rf "$AV/venvs/dia1" "$AV/venvs/fish" "$AV/descript" "$AV/inductor" "$AV/triton"
  [ -L "$HOME/.cache/descript" ] && rm -f "$HOME/.cache/descript"
  local r
  for r in nari-labs--Dia-1.6B-0626 nari-labs--Dia2-2B fishaudio--fish-speech-1.5 kyutai--mimi \
           ResembleAI--chatterbox-turbo; do
    rm -rf "$AV/hf/hub/models--$r"
  done
  # Blobs no snapshot points at any more (the removed models' weights).
  if [ -d "$AV/hf/hub/blobs" ]; then
    local keep; keep=$(find "$AV/hf/hub" -path '*/snapshots/*' -type l -exec readlink -f {} + 2>/dev/null | sort -u)
    find "$AV/hf/hub/blobs" -type f | sort | comm -23 - <(echo "$keep") | xargs -r rm -f
  fi
}

weights() {
  # hf download is a no-op for files already present, so update keeps the weights.
  local hf=(uvx -q --from huggingface_hub hf download)
  ( cd "$AV" && "${hf[@]}" ResembleAI/chatterbox ve.safetensors t3_cfg.safetensors s3gen.safetensors tokenizer.json conds.pt >/dev/null \
    && "${hf[@]}" mobiuslabsgmbh/faster-whisper-large-v3-turbo >/dev/null )
}

case "${1:-}" in
  setup|update)
    home_dirs; front; retired; engines; weights
    .venv/bin/anchor-voice doctor >/dev/null || say "doctor reports problems; run 'anchor-voice doctor'"
    ;;
  remove)
    rm -rf .venv
    if [ -t 0 ]; then
      read -r -p "Delete engine venvs and model weights in $AV (~9 GB)? [y/N] " ans
      if [ "$ans" = y ]; then
        rm -rf "$AV"/{venvs,hf,torch,cache,tmp,uv-cache}
        rm -rf "$CONF_DIR"; say "deleted"
      fi
    else
      say "kept engine venvs and weights in $AV (non-interactive; rerun 'ownbox remove' in a terminal or delete by hand)"
    fi
    ;;
  *) echo "usage: $0 setup|update|remove" >&2; exit 2 ;;
esac
