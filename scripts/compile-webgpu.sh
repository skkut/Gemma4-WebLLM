#!/bin/bash
# Compile the converted Gemma 4 E2B vision config to a WebGPU wasm model lib
# for web-llm 0.2.87+ (the v0_2_87 compiler generation). Runs INSIDE WSL2.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common-env.sh
source "$SCRIPT_DIR/common-env.sh"
activate_toolchain

if [ ! -f "$CONFIG_DIR/mlc-chat-config.json" ]; then
  echo "missing $CONFIG_DIR/mlc-chat-config.json — run scripts/gen-config.sh first" >&2
  exit 1
fi
mkdir -p "$(dirname "$LIB_OUT")"
python -m mlc_llm compile "$CONFIG_DIR/mlc-chat-config.json" \
  --model-type gemma4 \
  --quantization "$QUANT" \
  --device webgpu \
  --overrides prefill_chunk_size="$PREFILL_CHUNK" \
  -o "$LIB_OUT" 2>&1 | tee "$LOG_DIR/compile-webgpu.log"
ls -la "$LIB_OUT"
