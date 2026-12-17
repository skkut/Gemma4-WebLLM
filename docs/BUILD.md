# Building Gemma 4 E2B vision for web-llm 0.2.89

The wasm must match web-llm's compiler generation. web-llm 0.2.89 bundles
`@mlc-ai/web-runtime 0.28.0-dev2`, whose `RuntimeContext` requires the global
function `runtime.TensorAllocWithScope`. Official v0_2_86 libs and older
custom builds register the old name `runtime.TVMTensorAllocWithScope` and fail
to instantiate. Only the **v0_2_87** generation emits the new symbol, and it is
produced by a matching source pair:

| Component | Revision |
|---|---|
| mlc-ai/mlc-llm | `44fd06d04f22c87820e205b0f2b2e5e6a1f6ca85` (Oct 30 2026) |
| apache/tvm | `e345029cedf0be76a087fcad9c89a97bed4f7204` (Oct 24 2026, + `3rdparty/tvm-tirx`) |
| tvm-ffi | `mlc-llm-src/3rdparty/tvm-tirx/3rdparty/tvm-ffi` @ `6628c464e3b824d09c9cf65ac0c6c24f973f6d56` |
| LLVM | 17.0.6 |
| emscripten | 3.1.56 |
| target | `webgpu`, `q4f16_1`, `context_window_size=4096`, `prefill_chunk_size=512`, `max_batch_size=1` |

This is the same toolchain generation used by the
[Qwen3-Embedding-WebLLM](https://github.com/skkut/qwen3-embedding-webllm) builds;
the instructions below assume it lives at `$HOME/v87` (override with
`V87_ROOT=`).

## Toolchain (WSL2 Ubuntu, no sudo)

1. **LLVM 17 dev:** `apt-get download llvm-17 llvm-17-dev libllvm17t64
   libzstd-dev libxml2-dev`, unpack each with `dpkg-deb -x` into
   `$HOME/v87/sysroot`. `sysroot/usr/lib/llvm-17/bin/llvm-config` is
   relocatable; run tools with
   `LD_LIBRARY_PATH=$HOME/v87/sysroot/usr/lib/llvm-17/lib`.
2. **Sources:**
   - `tvm-src/` = apache/tvm @ `e345029ced...` with
     `git submodule update --init --recursive --depth 1 3rdparty/tvm-tirx`
   - `mlc-llm-src/` = mlc-ai/mlc-llm @ `44fd06d04f...` with submodules
     `3rdparty/{argparse,googletest,stb,tokenizers-cpp,xgrammar}`
3. **Venv:** `python3.12 -m venv $HOME/v87/venv`; install
   `scikit-build-core setuptools-scm numpy packaging typing-extensions ml_dtypes
   tqdm safetensors fastapi openai shortuuid prompt_toolkit tiktoken sentencepiece
   requests uvicorn psutil pillow huggingface_hub`, then
   `pip install mlc-llm-src/3rdparty/tvm-tirx/3rdparty/tvm-ffi`
   (0.1.dev1+g6628c46).
   For this build also install:
   - `pip install --index-url https://download.pytorch.org/whl/cpu torch`
     — `convert_weight`'s safetensors loader imports torch.
   - `pip install 'apache-tvm-ffi-orcjit==0.1.2'` — `convert_weight` compiles
     its CPU quantization kernels with LLVM JIT and needs the orcjit execution
     session. Installing this also upgrades `apache-tvm-ffi` to 0.1.16; the
     compile path was verified to work with it.
4. **Build TVM** (in-tree tvm-tirx), ~25 min on 16 cores:
   ```bash
   cmake -S tvm-src -B tvm-src/build -G Ninja \
     -DCMAKE_BUILD_TYPE=RelWithDebInfo \
     -DTVM_TIRX_USE_LLVM=$HOME/v87/sysroot/usr/lib/llvm-17/bin/llvm-config \
     -DTVM_HIDE_PRIVATE_SYMBOLS=ON \
     -DTVM_TIRX_USE_CUDA=OFF -DTVM_TIRX_USE_METAL=OFF \
     -DTVM_TIRX_USE_VULKAN=OFF -DTVM_TIRX_USE_OPENCL=OFF \
     -DTVM_USE_CUBLAS=OFF -DTVM_USE_CUDNN=OFF -DTVM_USE_CUTLASS=OFF \
     -DTVM_TIRX_USE_Z3=OFF
   cmake --build tvm-src/build --parallel 14
   ```
5. **Wasm runtime bitcode** (emcc, emsdk 3.1.56 active):
   `cd mlc-llm-src/web && TVM_SOURCE_DIR=…/tvm-src make`, then
   `cd tvm-src/web && TVM_HOME=…/tvm-src make`. Must produce
   `mlc-llm-src/web/dist/wasm/mlc_wasm_runtime.bc` and
   `tvm-src/web/dist/wasm/{wasm_runtime,tvmjs_support,webgpu_runtime}.bc`.
6. **Apply the patch** inside `mlc-llm-src`:
   ```bash
   git apply /path/to/Gemma4-WebLLM/patches/v087/gemma4-vision.patch
   ```
7. **Compiler shim:** with `SKIP_LOADING_MLCLLM_SO=1` the native `mlc_llm`
   module is not loaded, so `@tvm_ffi.register_object("mlc.serve.Data")` fails
   at import. A `sitecustomize.py` on `PYTHONPATH` sets
   `tvm_ffi.registry._SKIP_UNKNOWN_OBJECTS = True` (see
   `scripts/common-env.sh`).

## Build steps

Run from the repository root inside WSL2 (all paths default to `$HOME`):

```bash
bash scripts/download-model.sh    # google/gemma-4-E2B-it @ 3e22461f... (~10.2 GB)
bash scripts/gen-config.sh        # mlc-chat-config.json + mlc-model-manifest.json
bash scripts/convert-weight.sh    # params_shard_*.bin + tensor-cache.json
bash scripts/compile-webgpu.sh    # the wasm model library
```

### gen_config

`mlc_llm gen_config` normally calls `Tokenizer.detect_tokenizer_info`, which
lives in the C++ library this source-only toolchain does not build.
`scripts/run-gen-config.py` replaces that one call with the settings the
official Gemma 4 MLC package uses (`byte_fallback`, no prepended space) and
then runs the normal CLI:

```bash
python scripts/run-gen-config.py "$HF_DIR" \
  --model-type gemma4 --conv-template gemma4_instruction \
  --quantization q4f16_1 --prefill-chunk-size 512 \
  --context-window-size 4096 --max-batch-size 1 -o "$CONFIG_DIR"
```

`mlc-chat-config.json` gets `model_config.vision_config` with the compiled
geometry (`image_size: 768`, `num_soft_tokens: 256`) alongside the text and
audio configs, and `mlc-model-manifest.json` gets the `image` task input:

```json
"image": {
  "processor": {
    "kind": "image_decode", "format": "rgb_u8", "layout": "nhwc",
    "resize": { "mode": "stretch", "height": 768, "width": 768 },
    "num_embeddings": 256
  },
  "adapter": "image",
  "prompt": {
    "prefix_token_ids": [255999],
    "placeholder_token_id": 258880,
    "suffix_token_ids": [258882]
  }
}
```

### convert_weight

```bash
python -m mlc_llm convert_weight "$HF_DIR" \
  --model-type gemma4 --quantization q4f16_1 --device cpu -o "$CONFIG_DIR"
```

The checkpoint has 2,011 tensors (1,682 text/audio + 659 vision). The loader
maps the vision tower and projector 1:1 with the HF names, folds
`model.vision_tower.patch_embedder.position_embedding_table` from
`(2, 10240, 768)` to `(2304, 768)` (`table[1, :48, :]` summed with
`table[0, :48, :]` per row/column), keeps the learned clip bounds as float16
scalars, and leaves `vision_tower.*` + `embed_vision.*` **unquantized** (the
same reason as Gemma 3 vision: 4-bit quantizing the tower drops image-feature
cosine from ~0.998 to ~0.78). The output is ~3.1 GB of tensors (plus tokenizer etc.),
~337 MB of which is the vision tower in float16.

### compile

```bash
python -m mlc_llm compile "$CONFIG_DIR/mlc-chat-config.json" \
  --model-type gemma4 --quantization q4f16_1 --device webgpu \
  --overrides prefill_chunk_size=512 -o "$LIB_OUT"
```

The wasm embeds `_metadata.artifact` with `adapters: {audio: audio_embed,
image: image_embed}` and `adapter_dtypes: {image: uint32}` (WebGPU has no
8-bit storage type), and the same `interface_id` / `parameter_schema_id` as
`mlc-model-manifest.json`. web-llm validates both when the package loads.

## Vision math notes (what the patch implements)

- Pixels arrive as NHWC uint8/uint32 in `0..255`; the adapter rescales
  `x / 255` → `0..1`, applies `2*(x - 0.5)` → `[-1, 1]`, casts to float16, then
  patchifies in `(patch_h, patch_w, C)` order (`48×48` patches of 768 values)
  and applies `input_proj` + the folded position embeddings.
- The 16 encoder layers use four RMSNorms (float32 accumulation, no `+1`),
  clipped linears with the checkpoint's per-linear `input_min/max` and
  `output_min/max`, `gelu_pytorch_tanh` MLP, attention scale 1.0 (not
  `1/sqrt(64)`), and axial 2D RoPE: `inv_freq[j] = 100^(-j/16)`, x index on
  head dims 0–31, y on 32–63, rotate-half inside each 32-dim half.
- Pooler: average 3×3 over the patch grid in float32, multiply by
  `sqrt(768)`, cast back to float16.
- Projector: scale-free RMSNorm → `Linear(768 → 1536)` in float32 accumulation.
  No `sqrt(hidden_size)` compensation is needed: the text model's `embed`
  scales token embeddings, while adapter soft tokens are inserted unscaled, the
  same convention as the audio adapter.

## Publishing to HuggingFace

Copy the contents of `$CONFIG_DIR` plus the wasm to a public model repo root
(web-llm resolves `mlc-chat-config.json`, `mlc-model-manifest.json`,
`tensor-cache.json`, `params_shard_*.bin`, the tokenizer files and the wasm via
`resolve/main/`). A model card (`README.md`), `LICENSE`, `.gitattributes` and
`mlc-build-info.json` are optional metadata. The published build is
[`skkut/gemma-4-E2B-it-vision-q4f16_1-MLC`](https://huggingface.co/skkut/gemma-4-E2B-it-vision-q4f16_1-MLC)
(commit `68af21fb`, 105 files).

## Smoke test

```powershell
npm install
pwsh scripts/serve.ps1
$env:ELECTRON_RUN_AS_NODE = $null
npx electron smoke-test/run-electron.cjs vision.html "ref=http://localhost:8912/Gemma4-WebLLM/dist/ref/img_shapes_ref_fp32.bin"
```

For the local run: copy `$CONFIG_DIR/*` and the wasm into
`dist/model/resolve/main/` (web-llm's `cleanModelUrl` appends `resolve/main/`
to the record's `model` URL, so the local mirror keeps the HF layout).
`scripts/ref-vision-embeddings.py` generates the reference embedding binary
with the transformers reference implementation.
