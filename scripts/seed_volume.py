#!/usr/bin/env python3
"""Populate a RunPod Network Volume with FLUX.3 Image Klein.

Run this ONCE on a temporary pod that has the network volume mounted, e.g.:

    export HF_TOKEN=hf_...
    python scripts/seed_volume.py --dest /runpod-volume/flux-3-image-klein

It downloads only the files the handler needs (multi-GB weights):
  - text encoder, transformer, VAE, configs
  - variants/fp8r (Ada FP8)
It skips variants/nvfp4 (Blackwell-only) and preview images.

The prompt upsampler (separate 9B repo) is skipped unless --with-upsampler.
"""

import argparse
import os
import sys

MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/flux-3-image-klein")
UPSAMPLER_ID = os.environ.get("UPSAMPLER_ID", "black-forest-labs/flux-3-image-klein-pup")
DEFAULT_DEST = os.path.join(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume"), "flux-3-image-klein")

ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.md"]
IGNORE_PATTERNS = ["variants/nvfp4/*", "*.jpg", "*.jpeg", "*.png"]
REQUIRED = ("modular_model_index.json", "transformer", "text_encoder", "vae")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=DEFAULT_DEST, help=f"model dir (default {DEFAULT_DEST})")
    ap.add_argument("--model", default=MODEL_ID, help=f"HF repo id (default {MODEL_ID})")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    ap.add_argument("--with-upsampler", action="store_true", help="also download the 9B prompt upsampler (~19GB)")
    args = ap.parse_args()

    if not args.token:
        print("ERROR: HF_TOKEN is required (the model is gated).", file=sys.stderr)
        return 2

    from huggingface_hub import snapshot_download

    os.makedirs(args.dest, exist_ok=True)
    print(f"Downloading {args.model} -> {args.dest}", flush=True)
    snapshot_download(
        repo_id=args.model,
        local_dir=args.dest,
        token=args.token,
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
    )

    if args.with_upsampler:
        up_dir = os.path.join(args.dest, "prompt_upsampler")
        print(f"Downloading {UPSAMPLER_ID} -> {up_dir}", flush=True)
        snapshot_download(repo_id=UPSAMPLER_ID, local_dir=up_dir, token=args.token)

    missing = [e for e in REQUIRED if not os.path.exists(os.path.join(args.dest, e))]
    fp8 = os.path.join(args.dest, "variants", "fp8r", "model.safetensors")
    if missing:
        print(f"ERROR: incomplete snapshot, missing: {missing}", file=sys.stderr)
        return 1
    if not os.path.isfile(fp8):
        print("WARNING: variants/fp8r/model.safetensors missing; FP8 will be unavailable (bf16 only).", file=sys.stderr)

    size_gb = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, files in os.walk(args.dest)
        for f in files
    ) / 1e9
    print(f"Done. {args.dest} is ready ({size_gb:.1f} GB).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
