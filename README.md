# Gemma 4 E2B (vision) → MLC → web-llm

Build recipe for running [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it)
with **image input** in [@mlc-ai/web-llm](https://github.com/mlc-ai/web-llm) on WebGPU.

The official MLC/WebLLM Gemma 4 E2B packages are text + audio only. Their
`mlc-model-manifest.json` declares `text` and `audio` inputs, the compiled wasm
exports `audio_embed` and no `image_embed`, and upstream mlc-llm
(`gemma4_loader.py`) marks every vision tensor unused. web-llm 0.2.86+ already
has the whole frontend side — the `image_decode` processor, the image task
input, compiled-program adapters and `adapter_dtypes` — so what was missing is
an mlc-llm implementation of Gemma 4's vision tower and `image_embed` adapter,
compiled into the wasm.

This repository is that work: the mlc-llm patches (against the v0_2_87 compiler
generation that web-llm 0.2.87–0.2.89 ships), the conversion and compile
scripts, and a browser smoke test that checks both numeric parity and answers
about an image.

## What the patch does

`patches/v087/gemma4-vision.patch` touches only `python/mlc_llm/model/gemma4/`:

- **`gemma4_vision.py`** (new) — the vision encoder: NHWC patch embedder, 16
  encoder layers with Gemma 4's clipped linears (`input_min/max`,
  `output_min/max` loaded from the checkpoint), pre/post RMSNorm residuals,
  axial 2D RoPE (theta 100, x on the first 32 head dims and y on the last 32),
  unit attention scaling, `gelu_pytorch_tanh` MLP, 3×3 average pooling with the
  `sqrt(hidden_size)` scaling, and the projector (`embed_vision`). The tower and
  projector stay unquantized in float16, and linears accumulate in float32.
- **`gemma4_config.py`** — `Gemma4VisionConfig`, plus `boi_token_id`,
  `image_token_id`, `eoi_token_id` on `Gemma4Config`.
- **`gemma4_model.py`** — constructs `vision_tower` / `embed_vision` when
  `vision_config` is present, exports `image_embed(pixel_values)` in the
  default spec, and adds the `image` task input to the artifact manifest:
  `image_decode` (rgb_u8, NHWC, stretch to 768×768, 256 embeddings), adapter
  `image`, prompt prefix `[255999]`, placeholder `258880` × 256, suffix
  `[258882]`; program adapter `image: image_embed` with
  `adapter_dtypes: {"image": "uint32"}` on WebGPU.
- **`gemma4_loader.py`** — maps the vision tensors 1:1 (`model.` prefix, same
  module hierarchy as the HF checkpoint) and folds the checkpoint's
  `(2, 10240, 768)` `position_embedding_table` into one `(2304, 768)` row per
  patch at conversion time.

### Fixed-resolution input

Manifest v1 can only describe a fixed resize and a fixed number of embeddings,
so the build compiles one geometry: **768×768 → 48×48 patches → 3×3 pool →
256 soft tokens**. That is exactly what the native `Gemma4ImageProcessor`
produces for a square image at its default `max_soft_tokens = 280`. Non-square
images are stretched (the same choice as the Gemma 3 vision builds); cropping
or variable aspect ratios would need a newer manifest schema.

## Prebuilt model

The converted package is published on HuggingFace:
[`skkut/gemma-4-E2B-it-vision-q4f16_1-MLC`](https://huggingface.co/skkut/gemma-4-E2B-it-vision-q4f16_1-MLC)
(public — web-llm has no token plumbing for private repos). It contains
`mlc-model-manifest.json`, 95 weight shards (~3.1 GB), the tokenizer, the
compiled wasm and the model card.

The model card (the HF repo's `README.md`) is tracked here as
[model-card/README.md](model-card/README.md). To update it on the Hub:

```bash
hf upload skkut/gemma-4-E2B-it-vision-q4f16_1-MLC model-card/README.md README.md
```

## Verified

Results on the q4f16_1 build (3.1 GB of tensors, ~3.7 GB VRAM estimate) in
Electron 43 / `@mlc-ai/web-llm` 0.2.89 on an NVIDIA GPU:

- **Numeric parity:** the compiled wasm's `image_embed` output matches the
  HuggingFace `transformers` 5.15 `Gemma4VisionModel` + `Gemma4MultimodalEmbedder`
  reference (both float16):
  - synthetic shapes image: cosine **0.999998**, mean/std/norm identical to
    four decimals (reference fp16-vs-fp32 cosine is 0.999999);
  - 768×768 photo: cosine **0.999905** (reference fp16-vs-fp32 is 0.999938).
- **Chat:** the model answers correctly about images — on the shapes image it
  produces "The image features a bright blue background with a large red
  circle, a yellow square, and a green triangle."; on the photo, "A man with a
  shaved head and facial tattoos, dressed in dark, textured armor, stands
  looking out over a cityscape."
- **Smoke test:** 5/5 checks with a reference dump (manifest + wasm load,
  `[256, 1536]` embeddings, reference cosine, image question, text-only
  completion after reset), 4/4 without the reference.
- **Timings:** cold load of the 3 GB package ~32 s from a local HTTP server
  and ~73 s from HuggingFace (fetch + GPU upload);
  the image adapter call itself ~60 ms; a text-only "What is 2+2?" reply 0.1 s.
- Text and audio inputs are unchanged from the official text+audio build; the
  text-only check guards that the vision changes did not break generation.

## Build

Requires WSL2 Ubuntu with the v0_2_87 source toolchain (TVM `e345029` + llvm-17,
mlc-llm `44fd06d`, emsdk 3.1.56). [docs/BUILD.md](docs/BUILD.md) has the
toolchain setup and the long list of version traps; the commands are:

```bash
# inside WSL2, repo checked out anywhere (paths default to $HOME)
hf download google/gemma-4-E2B-it --revision 3e22461f65e89153144f8adb70e3b8c2cc9845a7 \
  --local-dir "$HOME/hf-model/gemma-4-e2b"

bash scripts/gen-config.sh       # mlc-chat-config.json + mlc-model-manifest.json
bash scripts/convert-weight.sh   # params_shard_*.bin + tensor-cache.json (~3 GB)
bash scripts/compile-webgpu.sh   # gemma-4-E2B-it-vision-q4f16_1_cs512-webgpu.wasm
```

The scripts read `V87_ROOT`, `HF_DIR`, `CONFIG_DIR`, `LIB_OUT`, `EMSDK` from
`scripts/common-env.sh` (all overridable). Two things not in the stock mlc-llm
tree are needed: `scripts/run-gen-config.py` shims the tokenizer FFI call that
the source-only toolchain lacks (Gemma 4's tokenizer settings are byte-fallback
BPE, matching the official package), and `apache-tvm-ffi-orcjit==0.1.2` must be
installed in the toolchain venv for the CPU quantization kernels that
`convert_weight` LLVM-JITs.

## Smoke test

```powershell
npm install
pwsh scripts/serve.ps1          # http.server on :8912, serves the repo's parent
npx electron smoke-test/run-electron.cjs
```

The page expects the converted model package under `dist/model/resolve/main/`
(`smoke-test/vision.js` explains the `model=`, `wasm=`, `img=`, `ref=`, `prompt=`
and `expect=` query parameters). If a reference embedding dump (`ref=`, raw
float32 `[256, 1536]`) is supplied, the page also prints the cosine against it.
`scripts/ref-vision-embeddings.py` reproduces that dump with
`transformers` from the original checkpoint.

The same server (CORS enabled, port 8912) is also the local model source for
the app's dev-tools Vision testing tab when testing a local rebuild
(`scripts/serve.py` sends `Access-Control-Allow-Origin: *` so the Electron app
can fetch `dist/model/` from its own origin). The published model is loaded
from HuggingFace, so normally the server is only needed for the smoke page.

## Using the model from web-llm

```js
const record = {
  model: "https://huggingface.co/skkut/gemma-4-E2B-it-vision-q4f16_1-MLC/resolve/main/",
  model_id: "gemma-4-E2B-it-vision-q4f16_1-MLC",
  model_lib:
    "https://huggingface.co/skkut/gemma-4-E2B-it-vision-q4f16_1-MLC/resolve/main/gemma-4-E2B-it-vision-q4f16_1_cs512-webgpu.wasm",
  model_manifest: "mlc-model-manifest.json",
  buffer_size_required_bytes: 201326592,
  vram_required_MB: 3728,
  required_features: ["shader-f16"],
  overrides: { context_window_size: 4096 },
};
const engine = await CreateMLCEngine(record.model_id, {
  appConfig: { model_list: [record] },
});
```

`model_manifest` is what makes web-llm use the artifact pipeline instead of the
legacy image path. Image inputs are ordinary chat content parts
(`{ type: "image_url", image_url: { url } }` next to one text part), with the
`image` processor and prompt tokens taken from the manifest. The model's
`mlc-chat-config.json` uses the `gemma4_instruction` template from mlc-llm.

## Repository layout

```
patches/v087/   mlc-llm source patch for the vision model + adapter
scripts/        build pipeline, reference-embedding generator, local HTTP server
smoke-test/     Electron + web-llm page (artifact load, parity, chat checks)
docs/           build notes and the toolchain write-up
model-card/     HuggingFace model card (README.md of the published model repo)
```

`dist/`, `hf-model/`, `node_modules/` are gitignored.

## Credits / license

Build scripts and patches: Apache-2.0 (see `LICENSE` and `NOTICE`). The patches
modify [MLC LLM](https://github.com/mlc-ai/mlc-llm) and quote
[Apache TVM](https://github.com/apache/tvm) APIs, both Apache-2.0. The converted
weights are derived from `google/gemma-4-E2B-it`, which Google publishes under
the Gemma Terms of Use.
