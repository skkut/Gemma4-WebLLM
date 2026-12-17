#!/usr/bin/env python3
"""Compute reference vision embeddings with HuggingFace transformers.

This is the parity target for the compiled wasm's `image_embed` adapter. Run it
in a Python environment that has torch, transformers (with Gemma 4 support),
safetensors and pillow — not the mlc-llm build environment.

    python scripts/ref-vision-embeddings.py \
        --model-dir "$HOME/hf-model/gemma-4-e2b" \
        --image smoke-test/assets/img_shapes.png \
        --output dist/ref/img_shapes_ref_fp32.bin

The image is expected to be 768x768 (the compiled geometry). The output is the
projected [256, 1536] embedding as raw little-endian float32, in the layout the
smoke test's `ref=` URL parameter reads.
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4MultimodalEmbedder,
    Gemma4VisionModel,
)

IMAGE_SIZE = 768
PATCH_SIZE = 16


def patches_from_image(path):
    img = Image.open(path).convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected {IMAGE_SIZE}x{IMAGE_SIZE}, got {img.size}")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)  # C, H, W
    c, h, w = x.shape
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    patched = (
        x.reshape(c, gh, PATCH_SIZE, gw, PATCH_SIZE)
        .permute(1, 3, 2, 4, 0)
        .reshape(gh * gw, -1)
    )
    gx, gy = torch.meshgrid(torch.arange(gw), torch.arange(gh), indexing="xy")
    pos = torch.stack([gx, gy], dim=-1).reshape(gh * gw, 2)
    return patched.unsqueeze(0), pos.unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Gemma4Config.from_pretrained(args.model_dir)
    vcfg, tcfg = cfg.vision_config, cfg.text_config

    vision = Gemma4VisionModel(vcfg)
    embed = Gemma4MultimodalEmbedder(vcfg, tcfg)
    v_sd, e_sd = {}, {}
    with safe_open(os.path.join(args.model_dir, "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            if key.startswith("model.vision_tower."):
                v_sd[key[len("model.vision_tower.") :]] = f.get_tensor(key).to(dtype)
            elif key.startswith("model.embed_vision."):
                e_sd[key[len("model.embed_vision.") :]] = f.get_tensor(key).to(dtype)
    vision.load_state_dict(v_sd, strict=True)
    embed.load_state_dict(e_sd, strict=True)
    vision = vision.to(device=device, dtype=dtype).eval()
    embed = embed.to(device=device, dtype=dtype).eval()

    pv, pos = patches_from_image(args.image)
    pv = pv.to(device=device, dtype=dtype)
    pos = pos.to(device=device)
    with torch.no_grad():
        hidden = vision(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
        projected = embed(inputs_embeds=hidden)
    out = projected.float().cpu().numpy().astype("<f4")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.tofile(args.output)
    print(
        f"{args.output}: shape={out.shape} dtype={args.dtype} "
        f"mean={out.mean():.6f} std={out.std():.6f} norm={np.linalg.norm(out):.2f}"
    )


if __name__ == "__main__":
    main()
