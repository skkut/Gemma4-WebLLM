#!/bin/bash
# Shared environment for the Gemma 4 E2B vision -> MLC -> web-llm build scripts.
# Source this from download-model.sh / gen-config.sh / convert-weight.sh /
# compile-webgpu.sh. Runs INSIDE WSL2 Ubuntu after the v0_2_87 source toolchain
# described in docs/TOOLCHAIN.md has been built.
#
# Every setting can be overridden from the command line, e.g.
#
#   V87_ROOT=/path/to/toolchain bash scripts/compile-webgpu.sh
#
# Variables:
#   QUANT         mlc quantization name (default: q4f16_1)
#   CTX_WINDOW    context window (default: 4096, the official build's value)
#   PREFILL_CHUNK prefill chunk size (default: 512; also the wasm compile override)
#   HF_REPO       HuggingFace source repo (default: google/gemma-4-E2B-it)
#   HF_REV        HuggingFace revision (default: the revision the official MLC build used)
#
# Derived layout (all overridable):
#   MLC_HOME      scratch root for models and builds (default: $HOME)
#   V87_ROOT      v0_2_87 source toolchain root (default: $MLC_HOME/v87)
#   HF_DIR        $MLC_HOME/hf-model/gemma-4-e2b/
#   CONFIG_DIR    $MLC_HOME/dist/gemma-4-E2B-it-vision-<quant>-MLC/
#   LIB_OUT       $MLC_HOME/dist/libs/gemma-4-E2B-it-vision-<quant>_cs<chunk>-webgpu.wasm
#   LOG_DIR       build logs (default: $MLC_HOME/logs)
#   EMSDK         emsdk 3.1.56 checkout (default: $MLC_HOME/emsdk)
#   WIN           this repository's root as a WSL path (derived from this file)

set -euo pipefail

QUANT="${QUANT:-q4f16_1}"
CTX_WINDOW="${CTX_WINDOW:-4096}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
HF_REPO="${HF_REPO:-google/gemma-4-E2B-it}"
HF_REV="${HF_REV:-3e22461f65e89153144f8adb70e3b8c2cc9845a7}"

MLC_HOME="${MLC_HOME:-$HOME}"
V87_ROOT="${V87_ROOT:-$MLC_HOME/v87}"
HF_DIR="${HF_DIR:-$MLC_HOME/hf-model/gemma-4-e2b}"
MODEL_ID="gemma-4-E2B-it-vision"
CONFIG_DIR="${CONFIG_DIR:-$MLC_HOME/dist/${MODEL_ID}-${QUANT}-MLC}"
LIB_OUT="${LIB_OUT:-$MLC_HOME/dist/libs/${MODEL_ID}-${QUANT}_cs${PREFILL_CHUNK}-webgpu.wasm}"
LOG_DIR="${LOG_DIR:-$MLC_HOME/logs}"
EMSDK="${EMSDK:-$MLC_HOME/emsdk}"
WIN="${WIN:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"

# Export the environment the v0_2_87 source toolchain's python modules need.
# The venv has the Python packages; TVM and mlc-llm are imported from source.
activate_toolchain() {
  # shellcheck disable=SC1091
  source "$V87_ROOT/venv/bin/activate"
  if [ -f "$EMSDK/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
  fi
  export TVM_HOME="$V87_ROOT/tvm-src"
  export TVM_SOURCE_DIR="$V87_ROOT/tvm-src"
  export MLC_LLM_SOURCE_DIR="$V87_ROOT/mlc-llm-src"
  export PYTHONPATH="$V87_ROOT/pyshim:$V87_ROOT/mlc-llm-src/python:$V87_ROOT/tvm-src/3rdparty/tvm-tirx/python:$V87_ROOT/tvm-src/python"
  export TVM_LIBRARY_PATH="$V87_ROOT/tvm-src/build/lib"
  export TVM_TIRX_LIBRARY_PATH="$V87_ROOT/tvm-src/build/lib"
  export SKIP_LOADING_MLCLLM_SO=1
  export LD_LIBRARY_PATH="$V87_ROOT/sysroot/usr/lib/llvm-17/lib:${LD_LIBRARY_PATH:-}"
  export TVM_NUM_THREADS="${TVM_NUM_THREADS:-4}"
  export BINARYEN_CORES="${BINARYEN_CORES:-4}"
  export PYTHONNOUSERSITE=1

  mkdir -p "$V87_ROOT/pyshim" "$LOG_DIR"
  if [ ! -f "$V87_ROOT/pyshim/sitecustomize.py" ]; then
    cat > "$V87_ROOT/pyshim/sitecustomize.py" <<'PY'
try:
    import tvm_ffi.registry as _registry
    _registry._SKIP_UNKNOWN_OBJECTS = True
except Exception:
    pass
PY
  fi
}

echo "[common-env] ${MODEL_ID} ${QUANT} ctx=${CTX_WINDOW} chunk=${PREFILL_CHUNK}"
