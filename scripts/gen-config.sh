#!/bin/bash
# Generate mlc-chat-config.json (with the vision task/adapters in the model
# package manifest) for the Gemma 4 E2B vision build. Runs INSIDE WSL2.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common-env.sh
source "$SCRIPT_DIR/common-env.sh"
activate_toolchain

mkdir -p "$CONFIG_DIR"
rm -f "$CONFIG_DIR/mlc-chat-config.json" "$CONFIG_DIR/mlc-model-manifest.json"
rm -f "$CONFIG_DIR"/tensor-cache*.json "$CONFIG_DIR"/params_shard_*.bin

python "$SCRIPT_DIR/run-gen-config.py" "$HF_DIR" \
  --model-type gemma4 \
  --conv-template gemma4_instruction \
  --quantization "$QUANT" \
  --prefill-chunk-size "$PREFILL_CHUNK" \
  --context-window-size "$CTX_WINDOW" \
  --max-batch-size 1 \
  -o "$CONFIG_DIR" 2>&1 | tee "$LOG_DIR/gen-config.log"
ls -la "$CONFIG_DIR"
