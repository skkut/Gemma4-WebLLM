#!/bin/bash
# Download the Gemma 4 E2B HuggingFace checkpoint (~10.2 GB) into HF_DIR.
# Runs INSIDE WSL2. Uses the `hf` CLI (pip install huggingface_hub).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common-env.sh
source "$SCRIPT_DIR/common-env.sh"

if ! command -v hf >/dev/null 2>&1; then
  echo "the hf CLI is not on PATH — run \`pip install huggingface_hub\` first" >&2
  exit 1
fi
mkdir -p "$HF_DIR"
# Pin the revision the official MLC Gemma 4 build was made from.
hf download "$HF_REPO" --revision "$HF_REV" --local-dir "$HF_DIR"
ls -la "$HF_DIR"
