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
import shutil
import sys

# Allow importing the repo-root `.env` helper when run as `python scripts/seed_volume.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
from _dotenv import find_and_load  # noqa: E402

# Local dev: load the repo-root `.env`. Never overrides real env vars.
find_and_load(_REPO_ROOT)

MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/flux-3-image-klein")
UPSAMPLER_ID = os.environ.get("UPSAMPLER_ID", "black-forest-labs/flux-3-image-klein-pup")
DEFAULT_DEST = os.path.join(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume"), "flux-3-image-klein")

ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.md"]
IGNORE_PATTERNS = ["variants/nvfp4/*", "*.jpg", "*.jpeg", "*.png"]
REQUIRED = ("modular_model_index.json", "transformer", "text_encoder", "vae")

# Measured from the HF API: the 31 allowed files total 38.0 GB. A partial file is
# never larger than the file it becomes, so the peak footprint during a download is
# also ~38.5 GB (only metadata is extra, in <dest>/.cache/huggingface/).
MODEL_BYTES = 38.5e9
UPSAMPLER_BYTES = 19e9
SAFETY_BYTES = 2e9


def _dir_size(path):
    if not os.path.isdir(path):
        return 0
    return sum(
        os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files
    )


def _check_space(dest, extra):
    """Fail fast instead of dying with ENOSPC at 90% of a multi-GB download."""
    already = _dir_size(dest)
    need = max(0.0, (MODEL_BYTES + extra) - already) + SAFETY_BYTES
    free = shutil.disk_usage(dest).free
    print(
        f"space: {free / 1e9:.1f} GB free, ~{need / 1e9:.1f} GB still needed "
        f"({already / 1e9:.1f} GB already present)",
        flush=True,
    )
    if free < need:
        print(
            f"ERROR: not enough space. Free {free / 1e9:.1f} GB but need "
            f"~{need / 1e9:.1f} GB. Enlarge the network volume (it can grow, not shrink) "
            f"or pass a smaller --dest.",
            file=sys.stderr,
        )
        return False
    if free - need < 3e9:
        print("WARNING: less than 3 GB of headroom left after this download.", file=sys.stderr)
    return True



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
    if not _check_space(args.dest, UPSAMPLER_BYTES if args.with_upsampler else 0.0):
        return 1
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
