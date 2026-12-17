#!/bin/bash
# Copy the converted model package and compiled wasm into a local HuggingFace-
# style layout (dist/model/resolve/main/) that web-llm's cleanModelUrl resolves
# when the smoke test points its `model` URL at dist/model/.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common-env.sh
source "$SCRIPT_DIR/common-env.sh"

DEST="${DIST_MODEL_DIR:-$WIN/dist/model/resolve/main}"
mkdir -p "$DEST"
cp "$CONFIG_DIR/mlc-chat-config.json" "$CONFIG_DIR/mlc-model-manifest.json" \
   "$CONFIG_DIR/tensor-cache.json" "$CONFIG_DIR/tokenizer.json" \
   "$CONFIG_DIR/tokenizer_config.json" "$DEST/"
cp "$CONFIG_DIR"/params_shard_*.bin "$DEST/"
cp "$LIB_OUT" "$DEST/"
ls -la "$DEST" | tail -10
