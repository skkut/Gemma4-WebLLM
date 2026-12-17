#!/bin/bash
# Convert the HuggingFace Gemma 4 E2B checkpoint (text + audio + vision) into
# MLC weights under CONFIG_DIR and write tensor-cache.json. Runs INSIDE WSL2.
# Requires apache-tvm-ffi-orcjit (the CPU quantization kernels are LLVM-JITed).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common-env.sh
source "$SCRIPT_DIR/common-env.sh"
activate_toolchain

if [ ! -f "$CONFIG_DIR/mlc-chat-config.json" ]; then
  echo "missing $CONFIG_DIR/mlc-chat-config.json — run scripts/gen-config.sh first" >&2
  exit 1
fi
python -m mlc_llm convert_weight "$HF_DIR" \
  --model-type gemma4 \
  --quantization "$QUANT" \
  --device cpu \
  -o "$CONFIG_DIR" 2>&1 | tee "$LOG_DIR/convert-weight.log"
ls -la "$CONFIG_DIR" | tail -20
