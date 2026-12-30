#!/usr/bin/env bash
# Download open-source spoken language model checkpoints from Hugging Face Hub.
# Usage:
#   pip install -U "huggingface_hub[cli]"
#   bash scripts/download_models.sh ./checkpoints

set -euo pipefail

DEST="${1:-./checkpoints}"
mkdir -p "$DEST"

download() {
  local repo="$1"
  local subdir="${repo##*/}"
  echo ">>> Downloading $repo -> $DEST/$subdir"
  huggingface-cli download "$repo" --local-dir "$DEST/$subdir" --resume-download
}

# Example baseline models evaluated with the unified 64K protocol:
download "openbmb/MiniCPM-o-4_5"
download "mistralai/Voxtral-Small-24B-2507"
# Uncomment any additional models you wish to evaluate:
# download "Qwen/Qwen3-Omni-30B-A3B-Instruct"
# download "THUDM/glm-4-voice-9b"
# download "XiaomiMiMo/MiMo-Audio-7B-Instruct"
# download "moonshotai/Kimi-Audio-7B-Instruct"

echo "All requested downloads finished in $DEST"
