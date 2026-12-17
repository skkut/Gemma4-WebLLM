---
library_name: mlc-llm
base_model: google/gemma-4-E2B-it
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: image-text-to-text
tags:
- mlc-llm
- web-llm
- image-text-to-text
- audio-text-to-text
---

# gemma-4-E2B-it-vision-q4f16_1-MLC

This is [Google's Gemma 4 E2B instruction-tuned model](https://huggingface.co/google/gemma-4-E2B-it)
in MLC format `q4f16_1`, **with the vision tower enabled**, for
[@mlc-ai/web-llm](https://github.com/mlc-ai/web-llm) 0.2.89 on WebGPU.

The official `mlc-ai/gemma-4-E2B-it-q4f16_1-MLC` package supports text and audio
input only. This package adds the vision encoder and an `image_embed` adapter to
the compiled wasm and declares an `image` input in `mlc-model-manifest.json`.

The mlc-llm patch, conversion and compile scripts, and smoke test are in
[skkut/Gemma4-WebLLM](https://github.com/skkut/Gemma4-WebLLM).

- **Modalities:** text, audio, image
- **Quantization:** q4f16_1 (vision tower + projector stay float16, unquantized)
- **Context window:** 4096 · **prefill chunk:** 512 · **max batch:** 1
- **Image input:** fixed 768×768 stretch → 48×48 patches → 3×3 pool → **256 soft tokens**
- **VRAM:** ~3.7 GB (2.9 GB text/audio params + ~337 MB vision tower)
- **WebGPU:** requires `shader-f16`; `buffer_size_required_bytes` 201,326,592 (192 MiB)

## Image input

The manifest v1 format describes one fixed resize and one fixed embedding count, so
the compiled adapter takes a 768×768 image (the frontend stretches any input to that
size; `image_decode`, rgb_u8, NHWC). That matches what the native Gemma 4 image
processor produces for a square image at its default budget (48×48 patches, 3×3
pool, 256 soft tokens). The adapter outputs `[256, 1536]` float16 embeddings, and
web-llm inserts them between the manifest's begin-of-image (`255999`) and
end-of-image (`258882`) tokens in place of 256 placeholder tokens (`258880`).

Anti-aliased resizing is done by the browser (`createImageBitmap` + OffscreenCanvas);
non-square images are stretched, not cropped.

## Files

| File | Purpose |
| --- | --- |
| `mlc-chat-config.json` | model config (ctx 4096, chunk 512, max batch 1, `gemma4_instruction` template) |
| `mlc-model-manifest.json` | model package manifest: text + audio + image inputs, adapters |
| `tensor-cache.json` | weight manifest (2,341 tensor records) |
| `params_shard_0–94.bin` | quantized text/audio weights + float16 vision weights (~3.1 GB) |
| `tokenizer.json`, `tokenizer_config.json` | Gemma 4 tokenizer |
| `gemma-4-E2B-it-vision-q4f16_1_cs512-webgpu.wasm` | compiled model library (web-llm 0.2.89 / web-runtime 0.28.0-dev2 generation) |
| `mlc-build-info.json` | source and toolchain revisions |

## WebLLM usage

```ts
import { CreateMLCEngine } from "@mlc-ai/web-llm";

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

const response = await engine.chat.completions.create({
  messages: [
    {
      role: "user",
      content: [
        { type: "image_url", image_url: { url: "data:image/png;base64,..." } },
        { type: "text", text: "Describe this image." },
      ],
    },
  ],
  temperature: 0.2,
  max_tokens: 160,
});
console.log(response.choices[0].message.content);
```

`model_manifest` is what makes web-llm load the package through its artifact
pipeline (image content parts, `image_decode` processor, compiled adapters) rather
than the legacy fixed-prompt image path. Image URLs may be `data:image/...` base64
or `http(s)` URLs. Text-only messages and audio inputs work the same way as the
official package.

## Accuracy

The image adapter output was checked against the HuggingFace `transformers` 5.15
reference (`Gemma4VisionModel` + `Gemma4MultimodalEmbedder`, float16) on two
768×768 test images: cosine similarity **0.999998** (synthetic shapes) and
**0.999905** (photo); the reference's own fp16-vs-fp32 cosine is 0.999999 and
0.999938. Chat answers about both images were correct, as were text-only
completions.

## Build sources

- Model: [`google/gemma-4-E2B-it` @ `3e22461f65e89153144f8adb70e3b8c2cc9845a7`](https://huggingface.co/google/gemma-4-E2B-it/tree/3e22461f65e89153144f8adb70e3b8c2cc9845a7) (weights sha256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`)
- TVM: `apache/tvm@e345029cedf0be76a087fcad9c89a97bed4f7204` (v0_2_87 compiler generation)
- MLC-LLM: `mlc-ai/mlc-llm@44fd06d04f22c87820e205b0f2b2e5e6a1f6ca85` plus a [Gemma 4 vision patch](https://github.com/skkut/Gemma4-WebLLM/blob/master/patches/v087/gemma4-vision.patch) (vision encoder, `image_embed` adapter, manifest `image` task, folded position table)
- Build recipe, conversion/compile scripts and smoke test: [skkut/Gemma4-WebLLM](https://github.com/skkut/Gemma4-WebLLM)
- web-llm: 0.2.89 (`@mlc-ai/web-runtime` 0.28.0-dev2)

The vision patch leaves the vision tower and projector unquantized in float16 and
keeps the checkpoint's learned clip bounds; 4-bit quantization degrades image
embeddings badly (the same finding as Gemma 3 vision builds).

## License

The base weights are Google's Gemma 4 E2B model, published under the
[Gemma Terms of Use](https://ai.google.dev/gemma/docs/gemma_4_license). This MLC
conversion is derived from that model; the packaging and conversion follow the
Apache-2.0-licensed MLC LLM / Apache TVM toolchains. The build scripts and
mlc-llm patches in [skkut/Gemma4-WebLLM](https://github.com/skkut/Gemma4-WebLLM)
are Apache-2.0 (see its `LICENSE` and `NOTICE`).
