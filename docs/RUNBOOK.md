# Runbook — zero → validated 4090 run → live endpoint

Follow the steps in order. Every command is copy-pasteable. Commands marked **(pod)** run
inside the RunPod GPU pod; **(local)** run on your Mac.

Facts this runbook relies on (from RunPod docs):

- Network volumes mount at **`/runpod-volume`** in Serverless workers. In a Pod you choose the
  container path — **set it to `/runpod-volume`** so the handler's default matches.
- A network volume is locked to **one datacenter**, so the Seed pod and the Serverless endpoint
  must be in that same datacenter. Pods require the volume to be attached **at deploy time**.
- `/runsync` is for quick jobs (results retrievable ~1 min, 5 min max). `/run` + `/status` is
  the safe path for anything slow, including a cold start that has to load ~20 GB of weights.
- Serverless `executionTimeout` default is 600 s (10 min), max 7 days.

---

## Step 1 **(local)** — Hugging Face access (once, ~2 min)

The weights repo is **gated**.

1. Open <https://huggingface.co/black-forest-labs/flux-3-image-klein> and click **Agree** /
   **Request access**. Wait until the model page shows you the files (no more gate banner).
2. Open <https://huggingface.co/settings/tokens> → **Create new token** → type **Read** → copy
   the `hf_...` string. That is your `HF_TOKEN`.

Sanity check that the token can actually read the repo:

```bash
HF_TOKEN=hf_your_token_here
curl -s -o /dev/null -w '%{http_code}\n' \
  -H "authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/api/models/black-forest-labs/flux-3-image-klein
```

`200` = good. `401` = wrong token. `403` = license not accepted yet.

---

## Step 2 **(local, browser)** — Create the Network Volume

1. Go to <https://console.runpod.io> → **Storage** → **New Network Volume**.
2. **Data center**: pick one where RTX 4090 (for the validation pod) *and* the serverless Ada
   GPUs (L4 / A6000 / L40S) are both available. Availability changes, so check
   <https://console.runpod.io/pods> → *GPU filter* for the same datacenter before committing.
   You cannot move the volume later.
3. **Name**: `flux3-weights`
4. **Size**: `50` GB is enough (measured: **38.0 GB** of weights; ~11 GB left over).
   Go to 80–100 GB **only** if you plan `--with-upsampler` (+19 GB) — a volume can be
   increased later but never decreased.
5. **Storage tier**: **Standard** (200–400 MB/s is enough; high-performance costs more).
6. **Create**.

Expected cost: ~$7/month for 100 GB at $0.07/GB-month (check current pricing page).

---

## Step 3 **(local, browser)** — Deploy the validation pod (RTX 4090)

1. <https://console.runpod.io> → **Pods** → **Deploy** → **GPU Pod**.
2. **GPU**: `RTX 4090` (24 GB VRAM), **Secure Cloud**, **same datacenter as the volume**.
3. **Pod template**: click **Change Template** → **Custom Image**, and paste the image we built
   in CI (it is public, no registry credentials needed):

   ```
   ghcr.io/datnguyen0203/runpod_serverless_endpoint_flux_3_image_klein:latest
   ```

   Using our own image means the pinned `torch` / `diffusers` / `transformers` versions are
   exactly the ones that will run serverless — that is the whole point of this validation.
4. **Container start command** — **important**, otherwise the image's `CMD` starts the
   serverless worker and exits immediately:

   ```
   sleep infinity
   ```

5. **Attach Network Volume**: select `flux3-weights`, and set the **container path** to
   **`/runpod-volume`**.
6. **Container disk**: `30` GB. **Volume disk**: leave empty (the network volume *is* the disk).
7. **Expose HTTP ports**: add `8000` (optional, only so you can download the generated test
   images through the proxy URL in Step 7).
8. **Deploy On-Demand** and wait for *Running*.

Open the pod's **Connect → Web Terminal** (or SSH using the Connect panel's ssh command).

> Alternative if the custom image is unavailable: any CUDA 12.8 / Python 3.12 pod image, then
> `pip install --break-system-packages` the pinned list from `Dockerfile` (lines 21–42) before
> continuing. The rest of the runbook is identical.

---

## Step 4 **(pod)** — Verify the environment

```bash
nvidia-smi
python -c "import torch, diffusers, transformers; \
print('torch', torch.__version__); \
print('diffusers', diffusers.__version__); \
print('transformers', transformers.__version__); \
print('gpu', torch.cuda.get_device_name(0), 'cap', torch.cuda.get_device_capability(0)); \
print('vram GB', round(torch.cuda.get_device_properties(0).total_memory/1e9,1))"
df -h /runpod-volume
```

Expect:
- `gpu ... cap (8, 9)` → Ada, so **FP8 (`variants/fp8r`) is usable** (needs ≥ 8.9).
- `vram GB 23.x` on a 4090.
- `/runpod-volume` mounted with ~100 G total.

If `cap` is `(8, 6)` you are on an A10G/A6000-Ampere — the handler will silently run bf16 and
you will not be testing the FP8 path you plan to use in production.

---

## Step 5 **(pod)** — Seed the network volume (one time, ~10–20 min)

```bash
cd /app                       # the repo is baked into the image
# (if you used a generic pod image instead: git clone <repo> && cd <repo>)

export HF_TOKEN=hf_your_token_here
export HF_HUB_ENABLE_HF_TRANSFER=1     # fast parallel download (already set in our image)

python scripts/seed_volume.py --dest /runpod-volume/flux-3-image-klein
```

`seed_volume.py` / `handler.py` also auto-load a local `.env` (`cp .env.example .env`), so on
your Mac you can skip the exports above. On a pod the exports are required — the image
deliberately contains **no** `.env`.

What it does: `snapshot_download` of **only** the runtime files (`*.json`, `*.safetensors`,
`*.txt`, `*.md`), **skipping `variants/nvfp4`** (Blackwell-only) and preview images. It also
skips the 9B prompt upsampler unless you pass `--with-upsampler`.

Verify:

```bash
du -sh /runpod-volume/flux-3-image-klein
ls /runpod-volume/flux-3-image-klein
ls -lh /runpod-volume/flux-3-image-klein/variants/fp8r/
```

Expect **~38 GB** (and the script prints a `space: ...` line first — with a 50 GB volume you
should see ~11 GB left after the download), `modular_model_index.json` + `transformer/` +
`text_encoder/` + `vae/`, and
`variants/fp8r/model.safetensors` present (⚠️ if that file is missing you can only run bf16 —
tell me).

If the download dies halfway, just re-run the same command: `snapshot_download` resumes.

---

## Step 6 **(pod)** — Run the three validation jobs

```bash
cd /app
export HF_TOKEN=hf_your_token_here
export FLUX3_MODEL_DIR=/runpod-volume/flux-3-image-klein   # explicit; avoids any guesswork

python handler.py --input test_input.json
python handler.py --input test_input_2ref.json
python handler.py --input test_input_3ref.json

ls -lh /app/outputs
```

Each run prints a metadata JSON (`precision`, `peak_vram_gb`, `timings`, `images` paths) and
writes the real images to `/app/outputs/<test_name>_0.webp` (or `.png`).

Each `python handler.py` is a **new process**, so every run pays the model load again. That is
useful once (it measures cold start), but if you also want generation-only timings, run all
three inside a single process:

```bash
python - <<'PY'
import json
from handler import handler
for f in ("test_input.json", "test_input_2ref.json", "test_input_3ref.json"):
    r = handler({"input": json.load(open(f))["input"]})
    r.pop("images", None)
    print(f, "->", json.dumps(r))
PY
```

To view/download the images, use the web terminal's file browser, or:

```bash
cd /app/outputs && python3 -m http.server 8000
```

then open `https://<POD_ID>-8000.proxy.runpod.net/test_input_0.webp` (needs the HTTP port you
exposed in Step 3).

---

## Step 7 — Read the results (what "good" looks like)

Three log lines matter per run:

```
[flux3-klein] device cap=(8, 9) vram=23.5GB precision=fp8 upsampler=False
[flux3-klein] pipeline ready (fp8) in 180.4s
[flux3-klein] job timings {'load': 180.4, 'preprocess': 0.6, 'encode': 1.9, 'denoise': 12.4, 'decode': 0.8, 'generate_total': 15.7, 'upload': 0.2} peak_vram=24.9GB mode=fp8
```

| Signal | Good | Investigate |
|---|---|---|
| `precision` | `fp8` on a 4090 | `bf16+offload` right away = **FP8 load OOM'd** (log shows `OOM while loading`) |
| `peak_vram_gb` | ≤ ~23.5 on a 24 GB card | ≥ 24 = fragmentation risk; lower resolution or use 48 GB |
| `timings.load` | 120–300 s from the volume | > 600 s = volume throughput problem (Troubleshooting) |
| `timings.denoise` | ~10–20 s at 768², 16 steps | > 60 s = you are on CPU offload, not FP8 |
| `_2ref` / `_3ref` images | references clearly respected | refs ignored → tell me; may need `boxes` or prompt phrasing changes |
| `images` | paths that exist and open | — |

BFL measured **~31 GB bf16 / ~26 GB FP8 peak** (B200, distilled, no upsampler) — both are
**above 24 GB**, so an OOM and the automatic `bf16 + CPU offload` retry on a 4090 is an expected
outcome, not necessarily a bug. If it happens, note the log line and the extra wall time.

---

## Step 8 **(pod)** — Capture exact versions and report back

```bash
pip freeze > /app/freeze.txt
cat /app/freeze.txt
```

Send me:

1. The three metadata JSONs (or just the `job timings ... peak_vram=...` lines).
2. `freeze.txt`.
3. Any traceback in full.
4. Two or three generated images from `_2ref` / `_3ref`.
5. Verdict: at 768² does quality hold? (If not, we raise `DEFAULT_RESOLUTION`.)

I then re-pin `Dockerfile` from your `freeze.txt` and fix whatever the run exposed.

---

## Step 9 **(local, browser)** — Tear down the pod, keep the volume

**Pods → your pod → Terminate**. **Do not delete `flux3-weights`** — it holds the ~38 GB
download and the endpoint will use it.

```bash
# optional: pull artifacts down from your Mac
scp -P <POD_SSH_PORT> root@<POD_IP>:/app/freeze.txt .
scp -P <POD_SSH_PORT> -r root@<POD_IP>:/app/outputs .
```


---

## Step 10 **(local, browser)** — Create the Serverless endpoint

1. <https://console.runpod.io> → **Serverless** → **New Endpoint** → **Custom**.
2. **Endpoint name**: `flux3-klein`
3. **Container image**:
   ```
   ghcr.io/datnguyen0203/runpod_serverless_endpoint_flux_3_image_klein:latest
   ```
   It is public, so no registry auth. For reproducibility pin the digest
   (`...@sha256:<digest>` from the CI run) instead of `:latest`.
4. **Container disk**: `40` GB (image ~12 GB + temp space).
5. **GPUs**: `ADA_24` (L4, 24 GB — cheapest, will likely hit the bf16+offload fallback) or
   `ADA_48_PRO` (48 GB Ada Pro — FP8 fits comfortably; recommended for production). Only GPUs
   available in the volume's datacenter can be scheduled.
6. **Min workers** `0`, **Max workers** `1` to start.
7. **Idle timeout**: `5` s (cheapest) or `60` s (fewer cold starts). **Execution timeout**:
   `900000` ms (15 min) so a cold-start job is not killed at the 10 min default.
8. **Advanced → Network Volumes** → attach **`flux3-weights`** (mounts at `/runpod-volume`).
9. **Environment variables**:

   | Key | Value |
   |---|---|
   | `FLUX3_MODEL_DIR` | `/runpod-volume/flux-3-image-klein` |
   | `HF_HOME` | `/runpod-volume/hf` |
   | `DEFAULT_RESOLUTION` | `768` |
   | `MAX_INLINE_MB` | `10` |
   | `S3_ENDPOINT_URL` / `S3_BUCKET` / `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | see Step 12 |
   | `S3_PUBLIC_BASE_URL` (optional) | e.g. `https://cdn.yourdomain.com` |

   Do **not** set `AUTO_DOWNLOAD=1`: the volume is already seeded and a download inside a job
   would blow past every timeout. `HF_TOKEN` is not needed at runtime once the volume is seeded.

10. **Deploy**, then copy the **Endpoint ID** from the endpoint page.

---

## Step 11 **(local)** — Smoke test

Put the credentials in `.env` once — the CLI reads it directly, so there are no exports to
forget:

```bash
cp .env.example .env
# then edit .env:
#   RUNPOD_API_KEY=rpa_...
#   RUNPOD_ENDPOINT_ID=...
```

Submit **asynchronously** first — a multi-minute cold start is not what `/runsync` is for:

```bash
python scripts/runpod_client.py run --input test_input.json
# -> {"id": "<JOB_ID>", "status": "IN_QUEUE"}
python scripts/runpod_client.py status <JOB_ID> --watch   # polls until terminal
python scripts/runpod_client.py logs <JOB_ID>             # live worker stdout (SSE)
```

`status --watch` prints the metadata (never the base64 blobs) and writes inline images to
`outputs/<JOB_ID>_0.webp`. It exits non-zero when the job did not `COMPLETE`. The equivalent
raw curl:

```bash
curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "authorization: Bearer $RUNPOD_API_KEY" \
  -H "content-type: application/json" \
  -d @test_input.json
# -> {"id":"<JOB_ID>","status":"IN_QUEUE"}
```

Poll until `COMPLETED`:

```bash
JOB_ID=<JOB_ID>
curl -s "https://api.runpod.ai/v2/$ENDPOINT_ID/status/$JOB_ID" \
  -H "authorization: Bearer $RUNPOD_API_KEY"
```

A successful cold-start response looks like:

```json
{"status":"COMPLETED","output":{
  "images":["https://cdn.example.com/flux3/1732...-ab12.webp"],
  "storage":"s3","output_format":"webp","precision":"fp8","peak_vram_gb":24.7,
  "timings":{"load":181.2,"preprocess":0.5,"encode":1.8,"denoise":12.1,
             "decode":0.8,"generate_total":15.4,"upload":0.4}}}
```

Once a worker is warm, `/runsync` is fine for interactive use:

```bash
python scripts/runpod_client.py run --prompt "a red fox in a snowy forest at golden hour" --sync
```

```bash
curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/runsync" \
  -H "authorization: Bearer $RUNPOD_API_KEY" \
  -H "content-type: application/json" \
  -d '{"input":{"prompt":"a red fox in a snowy forest at golden hour","output_format":"webp"}}'
```

The handler converts exceptions into a `{"error": "..."}` body (HTTP 200), so always inspect the
body. Common ones are listed in Troubleshooting.


---

## Step 12 **(local)** — Object storage for outputs (R2 recommended)

Without S3 configured the handler returns inline `data:image/...;base64` and enforces
`MAX_INLINE_MB`; that is a fallback, not a production path.

**Cloudflare R2** (no egress fees):

1. Cloudflare dashboard → **R2** → **Create bucket** → `flux3-outputs`.
2. **Manage R2 API Tokens** → **Create API token** → *Object Read & Write*, restricted to that
   bucket → copy **Access Key ID** + **Secret Access Key**; endpoint is
   `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`.
3. Make it publicly readable: enable the **r2.dev** public URL (fine for testing) or attach a
   custom domain. That base URL becomes `S3_PUBLIC_BASE_URL`. Without it the handler returns
   presigned URLs valid for `S3_URL_EXPIRES` seconds (default 3600).

Endpoint env:

```
S3_ENDPOINT_URL=https://<ACCOUNT_ID>.r2.cloudflarestorage.com
S3_BUCKET=flux3-outputs
S3_ACCESS_KEY_ID=...
S3_SECRET_ACCESS_KEY=...
S3_REGION=auto
S3_PREFIX=flux3
S3_PUBLIC_BASE_URL=https://pub-xxxxxxxx.r2.dev     # optional
S3_URL_EXPIRES=3600
```

Test before deploying: set the same vars on the pod and run
`python handler.py --input test_input.json` — the metadata JSON should show `"storage": "s3"` and
the saved file should have come from the bucket URL.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| HF API returns `403` | license not accepted for that account | accept at the model page, re-issue token |
| `seed_volume.py`: `incomplete snapshot, missing: [...]` | download interrupted | re-run; it resumes |
| Handler: `model not found` + `AUTO_DOWNLOAD is 0` | volume not seeded / wrong path | `du -sh /runpod-volume/flux-3-image-klein`, then set `FLUX3_MODEL_DIR` |
| `OOM while loading` then `bf16+offload` | FP8 does not fit in 24 GB | expected on 4090/L4; use `ADA_48_PRO` for FP8 speed |
| `timings.denoise` > 60 s | running with CPU offload | as above, or lower `width`/`height` |
| `timings.load` > 600 s | volume throughput (~200–400 MB/s standard) | high-performance tier, or smaller model dir |
| Job killed after 10 min | default `executionTimeout` | raise to `900000` ms |
| Job `IN_QUEUE` for 10+ min, `health` shows `initializing=0`, `running=0`, `throttled=0` | no worker was ever created: the endpoint is pinned to the volume's datacenter (EU-RO-1) and only accepts the listed GPU types | widen GPU types (e.g. `ADA_24,ADA_48_PRO,AMPERE_24`), then cancel + resubmit; if it persists, read the endpoint's **Workers** tab — it names the reason (waiting for GPU / image pull / volume mount) |
| `health` shows `idle`/`ready` = your `workersMax` | those are capacity slots, not live containers | do not read it as "workers are up"; `initializing`/`running` are the real signals |
| `logs <job_id>` prints only `[IN_QUEUE]` | the container has not started, so there is no stdout yet | expected before a worker exists; check the Workers tab |
| `/runsync` times out / `404` | cold start + short result retention | use `/run` + `/status` |
| Job stuck `IN_QUEUE` | no worker schedulable (GPU/datacenter) | check GPU availability in the volume's datacenter, raise max workers |
| `unexpected keyword argument 'boxes'` | older diffusers | keep the pinned `diffusers==0.43.0` |
| References visibly ignored | refs not passed / too large | pass URLs; keep base64 under `MAX_INLINE_MB` |

## Cost sketch (verify current pricing)

- Network volume 100 GB standard: ~$7/month, billed while it exists (even with 0 workers).
- 4090 validation pod: a couple of hours on-demand.
- Serverless: per-second billing only while a worker runs. `min workers = 0` keeps idle cost at
  zero, at the price of a cold start (roughly 2–5 min to read ~20 GB from the volume).

