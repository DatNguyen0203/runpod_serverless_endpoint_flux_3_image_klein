# FLUX.3 Image Klein — RunPod Serverless

Serverless endpoint for **`black-forest-labs/flux-3-image-klein`** (5.6B, step-distilled). One model handles text-to-image and image editing with up to 10 reference images via diffusers' `Flux3DistilledModularPipeline` (16 steps, **no CFG / no negative prompt**).

## Model facts

| | |
|---|---|
| Repo | `black-forest-labs/flux-3-image-klein` (gated, FLUX Kommunity License) |
| Pipeline | `Flux3DistilledModularPipeline` — 16 steps, no guidance |
| Weights | transformer 5.5B + Qwen3-VL-4B text encoder + FLUX.2 VAE (fp32) |
| Prompt upsampler | separate 9B repo (`flux-3-image-klein-pup`), **off by default** |

**Memory (measured by BFL on a B200, distilled, no upsampler): ~31 GB peak bf16 / ~26 GB peak FP8.** This is higher than the raw weight size, so a 24 GB card cannot run bf16 fully on-GPU. This project defaults to **FP8 (`variants/fp8r`, compute ≥ 8.9 / Ada)** and falls back to **bf16 + CPU offload**. A 48 GB+ GPU runs bf16 without offload.

## Loading strategy

1. **Documented baseline first:** `ModularPipeline.from_pretrained(<model_dir>)`.
2. **Upsampler dropped** unless `USE_UPSAMPLER=1` (documented `blocks.sub_blocks.pop("prompt_upsampler")` + `blocks.init_pipeline(...)`). This avoids downloading/loading the separate 9B model.
3. **FP8 overlaid on top** via `Flux3Transformer2DModel.from_single_file(variants/fp8r)` + `update_components`.
4. **OOM recovery:** a `torch.cuda.OutOfMemoryError` (load or generate) frees the cache, rebuilds once in **bf16 + CPU offload**, and retries the request once.

The model dir resolves to: `FLUX3_MODEL_DIR` → `<RUNPOD_VOLUME_PATH>/flux-3-image-klein` → `/models/flux-3-image-klein`.

## Model download

The model is **never downloaded inside a job** by default. Populate the Network Volume once:

```bash
export HF_TOKEN=hf_...        # account must have accepted the FLUX Kommunity License
python scripts/seed_volume.py --dest /runpod-volume/flux-3-image-klein
```

`seed_volume.py` downloads only runtime files and **skips `variants/nvfp4`** (Blackwell-only). If the model is missing at runtime the handler fails fast with a clear message unless `AUTO_DOWNLOAD=1`. A download (when enabled) is guarded by a heartbeat lock that is treated as stale after **15 minutes** without a heartbeat.

## Build (amd64 only — no local build in this repo)

```bash
docker build -t <dockerhub-user>/flux3-klein-runpod:latest .   # ~12GB image, runtime only
docker push <dockerhub-user>/flux3-klein-runpod:latest
```

Build on amd64 CI (GitHub Actions) or an amd64 VM. `.runpod/hub.json` carries the Hub config. Dependencies are pinned **provisionally**; re-pin from `pip freeze` after the 4090 validation run.

## Validate on a 4090 pod (before serverless)

Full click-by-click walkthrough (volume creation, pod setup, seeding, reading logs, endpoint
creation, S3/R2, troubleshooting): **[`docs/RUNBOOK.md`](docs/RUNBOOK.md)**.

Short version on a pod that has the image and the volume mounted at `/runpod-volume`:

```bash
export HF_TOKEN=hf_...        # license already accepted on that account
python scripts/seed_volume.py --dest /runpod-volume/flux-3-image-klein   # once, ~38GB
export FLUX3_MODEL_DIR=/runpod-volume/flux-3-image-klein

python handler.py --input test_input.json        # writes outputs/test_input_0.webp
python handler.py --input test_input_2ref.json
python handler.py --input test_input_3ref.json
```

Each run prints a metadata JSON (**no** inline base64, so `timings` is never truncated) with
`precision`, `peak_vram_gb`, and the `timings.load|preprocess|encode|denoise|decode|upload`
split, and saves the images to `--out-dir` (default `outputs`).

## Env

| Var | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | — | gated-model token (required for seeding / AUTO_DOWNLOAD) |
| `FLUX3_MODEL_DIR` | resolved | explicit model dir |
| `RUNPOD_VOLUME_PATH` | `/runpod-volume` | network volume mount |
| `AUTO_DOWNLOAD` | `0` | allow first-start download (dev only) |
| `PRECISION` | `auto` | `auto` / `fp8` / `bf16` |
| `OFFLOAD` | `auto` | bf16 CPU offload (`auto` = on if < 40 GB VRAM) |
| `USE_UPSAMPLER` | `0` | load the 9B prompt upsampler |
| `DEFAULT_STEPS` | `16` | denoise steps |
| `DEFAULT_RESOLUTION` | `768` | width/height when none given and no refs |
| `MAX_INLINE_MB` | `10` | base64 fallback cap (RunPod response limit) |
| `S3_ENDPOINT_URL` | — | R2/S3/MinIO endpoint |
| `S3_BUCKET` | — | output bucket |
| `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | — | credentials |
| `S3_REGION` | `auto` | region |
| `S3_PREFIX` | `flux3` | key prefix |
| `S3_PUBLIC_BASE_URL` | — | public domain; else presigned URLs |
| `S3_URL_EXPIRES` | `3600` | presigned URL TTL (s) |

### Local development (`.env`)

Copy the template and fill in secrets, then run locally as usual:

```bash
cp .env.example .env          # then set HF_TOKEN in .env
python handler.py --input test_input.json
python scripts/seed_volume.py --dest /runpod-volume/flux-3-image-klein
```

`.env` is gitignored and auto-loaded by both `handler.py` and `scripts/seed_volume.py`
(searched upward from the file's directory). **Real environment variables always win**,
so the same code behaves normally on RunPod where no `.env` exists. On a serverless
worker, set these as endpoint environment variables instead.

## Drive the endpoint from the CLI (`.env`)

`scripts/runpod_client.py` submits and tracks jobs on a deployed endpoint. It reads the
same `.env` (`RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`, optional `RUNPOD_API_BASE`) and uses
only the stdlib, so no `export` and no `pip install` are needed:

```bash
cp .env.example .env      # fill in RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID
python scripts/runpod_client.py health
python scripts/runpod_client.py run --input test_input.json   # async /run -> job id
python scripts/runpod_client.py status <job_id> --watch       # poll + save images
python scripts/runpod_client.py logs <job_id>                 # live worker stdout (SSE, follows)
python scripts/runpod_client.py cancel <job_id>
```

Use `--sync` for `/runsync` (**warm worker only** — it cannot survive a cold start),
`--prompt "..."` instead of `--input`, and `--out-dir` to change where base64 images are
written (default `outputs/`). `status` prints the metadata (not the blobs) and exits
non-zero when the job did not `COMPLETE`; while the job is queued it shows the queue delay
and, after 90 s (`--queue-hint-after`), explains what a cold start is waiting on. `logs`
keeps reconnecting until the job reaches a terminal status (`--once` to stop after one
connection) — a queued job has no worker, hence no logs yet.

Set `ENV_FILE=/path/to/.env` to read a different file (the offline test harness uses this so it
never touches the repo's `.env`). If config is missing, the client prints which `.env` it loaded.

## API

```json
{
  "input": {
    "prompt": "A red fox in a snowy forest at golden hour, cinematic",
    "reference_images": ["https://.../ref1.jpg", "https://.../ref2.jpg"],
    "num_images_per_prompt": 1,
    "num_inference_steps": 16,
    "width": 768, "height": 768,
    "seed": 42,
    "output_format": "webp",
    "quality": 90,
    "boxes": [{"id": "1", "desc": "a cat", "bbox": [0.1, 0.2, 0.6, 0.7]}]
  }
}
```

- `prompt` required. `reference_images` = URLs by default (base64/data URI accepted for small images), **max 10**.
- `num_images_per_prompt` **default 1, max 2**. `output_format` = `webp` (default) / `png` / `jpeg`.
- Reference images are passed as the pipeline's `image` argument.

### Response

```json
{
  "images": ["https://cdn.example.com/flux3/....webp"],
  "storage": "s3",
  "output_format": "webp",
  "prompt": "...", "seed": 42, "num_inference_steps": 16,
  "num_images": 1, "num_reference_images": 2,
  "width": 1024, "height": 1024,
  "precision": "fp8",
  "peak_vram_gb": 26.4,
  "timings": {"load": 41.2, "preprocess": 0.4, "encode": 1.1, "denoise": 9.8, "decode": 0.6, "generate_total": 11.5, "upload": 0.3}
}
```

When S3 is **not** configured, `images` contains `data:image/...;base64,...` and `storage` is `"base64"`; the handler enforces `MAX_INLINE_MB` and errors if exceeded. Configure S3/R2 to return URLs (recommended).

On failure: `{"error": "..."}`.

## Files

- `Dockerfile` — CUDA 12.8 **runtime** / PyTorch 2.9.1 / diffusers 0.43.0, pinned, no model baked
- `handler.py` — from_pretrained baseline → FP8 overlay → OOM retry; S3 output; per-phase timings
- `scripts/seed_volume.py` — one-time volume population
- `scripts/runpod_client.py` — `.env`-driven CLI: `run` / `status` / `logs` / `cancel` / `health`
- `test_input.json`, `test_input_2ref.json`, `test_input_3ref.json` — local validation
- `docs/RUNBOOK.md` — step-by-step: seed pod, volume, validation, endpoint, S3/R2, troubleshooting
- `.runpod/hub.json` — Hub config

