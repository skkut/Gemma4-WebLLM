// Gemma 4 E2B vision → web-llm 0.2.89 smoke test.
//
// Serve the repo's parent directory with scripts/serve.ps1 (http.server on
// :8912) and run `npm install` first so the page and the repo's node_modules
// copy of @mlc-ai/web-llm are same-origin:
//   /<repo>/smoke-test/vision.html
//   /<repo>/node_modules/@mlc-ai/web-llm/lib/index.js
//
// The default model is the locally converted package under dist/model/ (served
// with the HuggingFace-style resolve/main/ path web-llm's cleanModelUrl expects).
// Override with query params:
//   ?model=<url>  &wasm=<filename>  &img=<url>  &ref=<float32 binary url>
//   &prompt=<text> &expect=<comma,separated,keywords>
//
// Checks:
//   1. Model package manifest + compiled wasm load (interface ids agree)
//   2. Image adapter returns [256, 1536] float16 embeddings with sane stats
//   3. Optional: cosine vs a transformers-reference embedding dump > 0.99
//   4. Chat completion answers a question about an image (vision path)
//   5. Text-only chat completion still works (audio/text regression guard)

import { CreateMLCEngine } from "../node_modules/@mlc-ai/web-llm/lib/index.js";

const params = new URLSearchParams(location.search);
const MODEL_URL = params.get("model") || new URL("../dist/model/", location.href).href;
const WASM_FILE =
  params.get("wasm") || "gemma-4-E2B-it-vision-q4f16_1_cs512-webgpu.wasm";
const MODEL_ID = params.get("id") || "gemma-4-E2B-it-vision-q4f16_1-MLC";
const IMG_URL = params.get("img") || new URL("./assets/img_shapes.png", location.href).href;
const REF_URL = params.get("ref") || "";
const PROMPT =
  params.get("prompt") || "Describe the shapes and colors in this image in one sentence.";
const EXPECT = (params.get("expect") || "red,blue,yellow,green").split(",");

function resolvedModelBase(modelUrl) {
  let url = modelUrl.endsWith("/") ? modelUrl : modelUrl + "/";
  if (!/\/resolve\/[^/]+\//.test(url)) url += "resolve/main/";
  return url;
}
const MODEL_BASE = resolvedModelBase(MODEL_URL);
const LIB_URL = new URL(WASM_FILE, MODEL_BASE).href;

const logEl = document.getElementById("log");
function log(line, ok) {
  const div = document.createElement("div");
  div.className = ok === true ? "ok" : ok === false ? "fail" : "";
  div.textContent = line;
  logEl.appendChild(div);
}
window.addEventListener("error", (e) => {
  log(`[unhandled error] ${e.error?.stack ?? e.error ?? e.message}`);
});
window.addEventListener("unhandledrejection", (e) => {
  log(`[unhandled rejection] ${e.reason?.stack ?? e.reason}`);
});

const results = [];
function check(name, pass, detail) {
  results.push(pass);
  log(`[${pass ? "PASS" : "FAIL"}] ${name}${detail ? " — " + detail : ""}`, pass);
}
function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  const sign = s ? -1 : 1;
  if (e === 0) return sign * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : sign * Infinity;
  return sign * Math.pow(2, e - 15) * (1 + f / 1024);
}
function decodeF16(raw) {
  const u16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = f16ToF32(u16[i]);
  return out;
}
function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.sqrt(na * nb);
}

async function main() {
  const record = {
    model: MODEL_URL,
    model_id: MODEL_ID,
    model_lib: LIB_URL,
    model_manifest: "mlc-model-manifest.json",
    buffer_size_required_bytes: 201326592,
    vram_required_MB: 3728,
    required_features: ["shader-f16"],
    overrides: { context_window_size: 4096 },
  };
  log(`model url : ${MODEL_URL} (resolves to ${MODEL_BASE})`);
  log(`model lib : ${LIB_URL}`);
  if (!params.get("model")) {
    log("hint: query params model=, wasm=, img=, ref=, prompt=, expect= override defaults");
  }

  // 1. Load the model through its manifest.
  const t0 = performance.now();
  const engine = await CreateMLCEngine(MODEL_ID, {
    appConfig: { model_list: [record] },
    initProgressCallback: (p) => log(`[init] ${p.text}`),
  });
  const loadSec = ((performance.now() - t0) / 1000).toFixed(1);
  const pipeline = engine.loadedModelIdToPipeline.get(MODEL_ID);
  check(
    "model package manifest + wasm loaded",
    Boolean(pipeline && pipeline.artifact && pipeline.artifact.imageInput),
    `load ${loadSec}s, artifact=${Boolean(pipeline?.artifact)}`,
  );

  // 2. Image adapter embeddings.
  const part = { type: "image_url", image_url: { url: IMG_URL } };
  // The adapter helper returns a tensor to the caller's TVM scope (the chat
  // pipeline opens one around prefill), so open one around the direct call.
  pipeline.tvm.beginScope();
  let shape;
  let dtype;
  let raw;
  let embMs;
  try {
    const tEmb = performance.now();
    const emb = await pipeline.getArtifactImageEmbeddings(part);
    embMs = performance.now() - tEmb;
    shape = Array.from(emb.shape);
    dtype = emb.dtype;
    raw = await pipeline.copyTensorToCPUBytes(emb);
  } finally {
    pipeline.tvm.endScope();
  }
  log(`image adapter call: ${embMs.toFixed(0)} ms (decode + resize + vision tower + projector)`);
  const values = decodeF16(raw);
  let sum = 0;
  let sumsq = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    sumsq += values[i] * values[i];
  }
  const mean = sum / values.length;
  const std = Math.sqrt(sumsq / values.length - mean * mean);
  const norm = Math.sqrt(sumsq);
  const finite = values.every((v) => Number.isFinite(v));
  const shapeOk = shape.length === 2 && shape[0] === 256 && shape[1] === 1536;
  check(
    "image adapter returns [256, 1536] embeddings",
    shapeOk && finite && norm > 50,
    `shape=[${shape.join(", ")}] dtype=${dtype} finite=${finite} mean=${mean.toFixed(4)} std=${std.toFixed(4)} norm=${norm.toFixed(1)}`,
  );

  // 3. Optional numeric parity against a reference dump (float32 [256, 1536]).
  if (REF_URL) {
    try {
      const buf = await (await fetch(REF_URL)).arrayBuffer();
      const ref = new Float32Array(buf);
      const cos = cosine(values, ref);
      check(
        "cosine vs reference embeddings > 0.99",
        ref.length === values.length && cos > 0.99,
        `cos=${cos.toFixed(6)} (ref len ${ref.length})`,
      );
    } catch (e) {
      check("cosine vs reference embeddings > 0.99", false, `fetch failed: ${e}`);
    }
  }

  // 4. Vision chat completion.
  const tChat = performance.now();
  const reply = await engine.chat.completions.create({
    messages: [
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: IMG_URL } },
          { type: "text", text: PROMPT },
        ],
      },
    ],
    temperature: 0,
    max_tokens: 96,
  });
  const answer = (reply.choices[0]?.message?.content ?? "").trim();
  const lower = answer.toLowerCase();
  const matched = EXPECT.filter((k) => k && lower.includes(k.trim().toLowerCase()));
  log(`answer: ${JSON.stringify(answer)} (${((performance.now() - tChat) / 1000).toFixed(1)}s)`);
  check(
    "image question answered",
    answer.length > 10 && matched.length >= 2,
    `matched=${matched.join(",") || "none"} of [${EXPECT.join(", ")}]`,
  );

  // 5. Text-only control after reset.
  await engine.resetChat();
  const tText = performance.now();
  const reply2 = await engine.chat.completions.create({
    messages: [{ role: "user", content: "What is 2 + 2? Reply with just the number." }],
    temperature: 0,
    max_tokens: 8,
  });
  const answer2 = (reply2.choices[0]?.message?.content ?? "").trim();
  log(`text answer: ${JSON.stringify(answer2)} (${((performance.now() - tText) / 1000).toFixed(1)}s)`);
  check("text-only completion works", /4/.test(answer2), `answer=${JSON.stringify(answer2)}`);

  const passed = results.filter(Boolean).length;
  log(`${passed}/${results.length} checks passed`, passed === results.length);
  log("Done.");
}

main().catch((e) => {
  log(`[ERROR] ${e?.stack ?? e}`);
});
