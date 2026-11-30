"""RunPod Serverless handler for FLUX.3 Image Klein (step-distilled).

Model: black-forest-labs/flux-3-image-klein  (Flux3DistilledModularPipeline)
  - 16-step distilled, no classifier-free guidance (no negative_prompt/guidance_scale).
  - Text-to-image and image editing with up to 10 reference images.
  - The 9B prompt upsampler is a SEPARATE repo and is OFF by default.

Loading strategy (per worker, lazy):
  1. Documented path first: `ModularPipeline.from_pretrained(model_dir)`.
  2. Drop the `prompt_upsampler` step unless USE_UPSAMPLER=1, using the documented
     `blocks.sub_blocks.pop("prompt_upsampler")` + `blocks.init_pipeline(...)`, so the
     separate 9B model is neither downloaded nor loaded.
  3. Overlay the FP8 (`variants/fp8r`) transformer via `update_components` on Ada+
     (compute >= 8.9); otherwise bf16.
  4. On `torch.cuda.OutOfMemoryError`, free the cache, reload once in bf16 + CPU
     offload, and retry the request once.

The model is NEVER downloaded inside a job by default. Pre-populate the volume with
`scripts/seed_volume.py`, or set AUTO_DOWNLOAD=1 (dev only) to allow a first-start
download guarded by a heartbeat lock.

See README.md for the full env/request/response contract.
"""

import base64
import io
import json
import os
import threading
import time
import traceback

import runpod

from _dotenv import find_and_load

# Local dev: load a `.env` next to this file. Never overrides real env vars, so
# RunPod-injected config wins and nothing changes when `.env` is absent.
find_and_load(os.path.dirname(os.path.abspath(__file__)))

MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/flux-3-image-klein")
UPSAMPLER_ID = os.environ.get("UPSAMPLER_ID", "black-forest-labs/flux-3-image-klein-pup")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

MODEL_DIR_ENV = os.environ.get("FLUX3_MODEL_DIR", "")
VOLUME_PATH = os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume")
CONTAINER_FALLBACK = "/models/flux-3-image-klein"
_REQUIRED_ENTRIES = ("modular_model_index.json", "transformer", "text_encoder", "vae")

PRECISION = os.environ.get("PRECISION", "auto").lower()
OFFLOAD = os.environ.get("OFFLOAD", "auto").lower()
USE_UPSAMPLER = os.environ.get("USE_UPSAMPLER", "0") == "1"
AUTO_DOWNLOAD = os.environ.get("AUTO_DOWNLOAD", "0") == "1"

DEFAULT_STEPS = int(os.environ.get("DEFAULT_STEPS", "16"))
DEFAULT_RESOLUTION = int(os.environ.get("DEFAULT_RESOLUTION", "768"))
MAX_REFS = 10
MAX_IMAGES = 2
MAX_INLINE_BYTES = int(os.environ.get("MAX_INLINE_MB", "10")) * 1024 * 1024

# S3-compatible output storage (Cloudflare R2 / AWS S3 / MinIO).
S3_ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL", "")
S3_BUCKET = os.environ.get("S3_BUCKET", "")
S3_ACCESS_KEY_ID = os.environ.get("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.environ.get("S3_SECRET_ACCESS_KEY", "")
S3_REGION = os.environ.get("S3_REGION", "auto")
S3_PREFIX = os.environ.get("S3_PREFIX", "flux3")
S3_PUBLIC_BASE_URL = os.environ.get("S3_PUBLIC_BASE_URL", "").rstrip("/")
S3_URL_EXPIRES = int(os.environ.get("S3_URL_EXPIRES", "3600"))

_PIPE = None
_PIPE_MODE = None          # "fp8" | "bf16+offload" | "bf16"
_HAS_UPSAMPLER = False     # True only when the upsampler weights were found and kept
_PIPE_LOAD_S = 0.0
_PIPE_LOCK = threading.Lock()

_FORMAT_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}
_FORMAT_MIME = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "webp": "image/webp"}


def log(*a):
    print("[flux3-klein]", *a, flush=True)


def _model_ready(path):
    return bool(path) and all(os.path.exists(os.path.join(path, e)) for e in _REQUIRED_ENTRIES)


def _resolve_model_dir():
    if MODEL_DIR_ENV:
        return MODEL_DIR_ENV
    volume_dir = os.path.join(VOLUME_PATH, "flux-3-image-klein")
    if _model_ready(volume_dir):
        return volume_dir
    if _model_ready(CONTAINER_FALLBACK):
        return CONTAINER_FALLBACK
    if os.path.isdir(VOLUME_PATH):
        return volume_dir
    return CONTAINER_FALLBACK


def _lock_path(path):
    path = path.rstrip("/")
    return os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.lock")


class _HeartbeatLock:
    """Cross-process download lock: file holds {"pid", "ts"}, refreshed every 60s.

    A lock is considered stale after `stale` seconds without a heartbeat (default
    15 min), so a crashed/killed worker cannot block the volume forever.
    """

    def __init__(self, path, stale=900, beat=60):
        self.path = path
        self.stale = stale
        self.beat = beat
        self._fd = None
        self._stop = threading.Event()
        self._thread = None

    def _write(self):
        payload = json.dumps({"pid": os.getpid(), "ts": time.time()})
        os.ftruncate(self._fd, 0)
        os.lseek(self._fd, 0, os.SEEK_SET)
        os.write(self._fd, payload.encode())
        os.fsync(self._fd)
        os.utime(self.path, None)

    def _beat_loop(self):
        while not self._stop.wait(self.beat):
            try:
                self._write()
            except OSError:
                return

    def acquire(self, wait_timeout=3600, ready_fn=None):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        start = time.time()
        while True:
            try:
                self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                self._write()
                self._stop.clear()
                self._thread = threading.Thread(target=self._beat_loop, daemon=True)
                self._thread.start()
                return True
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(self.path)
                except OSError:
                    age = 0.0
                if age > self.stale:
                    log(f"removing stale download lock (age {age:.0f}s)")
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                    continue
                if ready_fn is not None and ready_fn():
                    return False  # another worker finished the download
                if time.time() - start > wait_timeout:
                    raise RuntimeError(f"timed out waiting for download lock {self.path}")
                time.sleep(10)

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        try:
            os.remove(self.path)
        except OSError:
            pass


def _download_patterns():
    # Only the runtime files. Exclude nvfp4 (Blackwell-only) and preview images.
    return {
        "allow_patterns": ["*.json", "*.safetensors", "*.txt", "*.md"],
        "ignore_patterns": ["variants/nvfp4/*", "*.jpg", "*.jpeg", "*.png"],
    }


def _download(repo_id, dest, token):
    from huggingface_hub import snapshot_download

    pats = _download_patterns()
    log(f"downloading {repo_id} -> {dest}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=dest,
        token=token,
        allow_patterns=pats["allow_patterns"],
        ignore_patterns=pats["ignore_patterns"],
    )


def _ensure_model():
    path = _resolve_model_dir()
    if _model_ready(path):
        log(f"model found at {path}")
        return path
    if not AUTO_DOWNLOAD:
        raise RuntimeError(
            f"model not found at {path} and AUTO_DOWNLOAD is off. "
            "Pre-populate the volume with `python scripts/seed_volume.py` (recommended), "
            "or set AUTO_DOWNLOAD=1 to download on first start."
        )
    if not HF_TOKEN:
        raise RuntimeError("AUTO_DOWNLOAD=1 but HF_TOKEN is unset (the model is gated).")
    os.makedirs(path, exist_ok=True)
    lock = _HeartbeatLock(_lock_path(path))
    acquired = lock.acquire(ready_fn=lambda: _model_ready(path))
    try:
        if _model_ready(path):
            log("model became available while waiting on the download lock")
            return path
        _download(MODEL_ID, path, HF_TOKEN)
    finally:
        if acquired:
            lock.release()
    if not _model_ready(path):
        raise RuntimeError(f"download finished but {path} is still incomplete")
    log("model download complete")
    return path


def _fp8_ckpt(model_path):
    p = os.path.join(model_path, "variants", "fp8r", "model.safetensors")
    return p if os.path.isfile(p) else None


def _cuda_cap():
    import torch

    if not torch.cuda.is_available():
        return (0, 0)
    return tuple(torch.cuda.get_device_capability())


def _vram_gb():
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def _initial_mode(model_path):
    if PRECISION == "bf16" or not _fp8_ckpt(model_path):
        return "bf16"
    if PRECISION == "fp8":
        return "fp8"
    return "fp8" if _cuda_cap() >= (8, 9) else "bf16"


def _upsampler_present(model_path):
    d = os.path.join(model_path, "prompt_upsampler")
    return os.path.isfile(os.path.join(d, "config.json")) or os.path.isfile(
        os.path.join(d, "model.safetensors")
    )


def _build(model_path, mode, force_offload=False):
    """Build the pipeline with `ModularPipeline.from_pretrained`, then overlay FP8/offload."""
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    manager = ComponentsManager()

    # 1) Documented path first.
    pipeline = ModularPipeline.from_pretrained(
        model_path,
        components_manager=manager,
        token=HF_TOKEN,
        local_files_only=True,
    )

    # 2) Drop the separate 9B prompt upsampler unless enabled AND its weights exist.
    global _HAS_UPSAMPLER
    keep_upsampler = USE_UPSAMPLER and _upsampler_present(model_path)
    _HAS_UPSAMPLER = keep_upsampler
    if USE_UPSAMPLER and not keep_upsampler:
        log("USE_UPSAMPLER=1 but prompt_upsampler weights are missing; dropping the step")
    if not keep_upsampler:
        blocks = pipeline.blocks  # public deepcopy of the auto-detected blocks
        if blocks.sub_blocks.pop("prompt_upsampler", None) is not None:
            pipeline = blocks.init_pipeline(model_path, components_manager=manager)

    dtype = {"vae": torch.float32, "default": torch.bfloat16}

    if mode == "fp8":
        from diffusers import BFLQuantizationConfig, Flux3Transformer2DModel

        # 3) FP8 transformer overlaid on top of the documented baseline.
        transformer = Flux3Transformer2DModel.from_single_file(
            _fp8_ckpt(model_path),
            config=model_path,
            subfolder="transformer",
            quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16),
            dtype=torch.bfloat16,
            token=HF_TOKEN,
        )
        names = [n for n in pipeline.component_names if n != "transformer"]
        pipeline.load_components(names=names, dtype=dtype, token=HF_TOKEN, local_files_only=True)
        pipeline.update_components(transformer=transformer)
        pipeline.to("cuda")
        log("loaded fp8r transformer on GPU")
        return pipeline, manager, "fp8"

    # bf16: load every component (including the transformer) from the snapshot.
    pipeline.load_components(dtype=dtype, token=HF_TOKEN, local_files_only=True)
    offload = force_offload or OFFLOAD == "1" or (OFFLOAD == "auto" and _vram_gb() < 40)
    if offload:
        manager.enable_auto_cpu_offload(device="cuda")
        log("bf16 loaded with auto CPU offload")
        return pipeline, manager, "bf16+offload"
    pipeline.to("cuda")
    log("bf16 loaded on GPU (no offload)")
    return pipeline, manager, "bf16"


def _free_cuda():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def _is_oom(exc):
    import torch

    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return isinstance(exc, oom) if oom else False


def _rebuild(model_path, mode, force_offload=False):
    global _PIPE, _manager, _PIPE_MODE, _PIPE_LOAD_S
    _safe_unload()
    t0 = time.time()
    _PIPE, _manager, _PIPE_MODE = _build(model_path, mode, force_offload=force_offload)
    _PIPE_LOAD_S = time.time() - t0
    log(f"pipeline rebuilt ({_PIPE_MODE}) in {_PIPE_LOAD_S:.1f}s")
    return _PIPE


def _safe_unload():
    global _PIPE, _manager
    _PIPE = None
    _manager = None
    _free_cuda()


_manager = None


def get_pipeline():
    """Return the cached pipeline, building it once (thread-safe)."""
    global _PIPE, _manager, _PIPE_MODE, _PIPE_LOAD_S
    if _PIPE is not None:
        return _PIPE
    with _PIPE_LOCK:
        if _PIPE is not None:
            return _PIPE
        model_path = _ensure_model()
        mode = _initial_mode(model_path)
        log(f"device cap={_cuda_cap()} vram={_vram_gb():.1f}GB precision={mode} upsampler={USE_UPSAMPLER}")
        t0 = time.time()
        try:
            _PIPE, _manager, _PIPE_MODE = _build(model_path, mode)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                log("OOM while loading -> retry in bf16 + CPU offload")
                _free_cuda()
                _PIPE, _manager, _PIPE_MODE = _build(model_path, "bf16", force_offload=True)
            else:
                raise
        _PIPE_LOAD_S = time.time() - t0
        log(f"pipeline ready ({_PIPE_MODE}) in {_PIPE_LOAD_S:.1f}s")
    return _PIPE


def _to_pil(item):
    from PIL import Image

    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, str) and item.startswith(("http://", "https://")):
        import requests

        r = requests.get(item, timeout=60)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    s = item
    if isinstance(s, str) and s.startswith("data:"):
        s = s.split(",", 1)[1]
    if isinstance(s, str) and len(s) > MAX_INLINE_BYTES:
        raise ValueError(
            f"inline base64 reference image is {len(s) / 1e6:.1f}MB, above the {MAX_INLINE_BYTES / 1e6:.0f}MB cap. "
            "Pass a URL for large reference images."
        )
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def _load_refs(raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [raw]
    refs = list(raw)
    if len(refs) > MAX_REFS:
        raise ValueError(f"at most {MAX_REFS} reference images are supported (got {len(refs)})")
    return [_to_pil(x) for x in refs] or None


def _encode_image(img, fmt, quality):
    buf = io.BytesIO()
    if fmt == "png":
        img.save(buf, format="PNG", optimize=True)
    elif fmt in ("jpeg", "jpg"):
        img.save(buf, format="JPEG", quality=quality)
    elif fmt == "webp":
        img.save(buf, format="WEBP", quality=quality, method=6)
    else:
        raise ValueError(f"unsupported output_format {fmt!r} (use png/jpeg/webp)")
    return buf.getvalue()


def _s3_enabled():
    return bool(S3_BUCKET and S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY)


def _s3_client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL or None,
        region_name=S3_REGION,
        aws_access_key_id=S3_ACCESS_KEY_ID,
        aws_secret_access_key=S3_SECRET_ACCESS_KEY,
        config=Config(signature_version="s3v4"),
    )


def _upload(data, fmt):
    """Upload bytes to S3/R2 and return a URL, or None when S3 is not configured."""
    if not _s3_enabled():
        return None
    import uuid

    ext = _FORMAT_EXT[fmt]
    key = f"{S3_PREFIX}/{int(time.time())}-{uuid.uuid4().hex}.{ext}"
    client = _s3_client()
    client.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=data,
        ContentType=_FORMAT_MIME[fmt],
        CacheControl="public, max-age=31536000",
    )
    if S3_PUBLIC_BASE_URL:
        return f"{S3_PUBLIC_BASE_URL}/{key}"
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": S3_BUCKET, "Key": key},
        ExpiresIn=S3_URL_EXPIRES,
    )


def _render(images, fmt, quality):
    """Return (items, storage). Uses URLs when S3 is configured, else base64 with a size check."""
    items, inline_bytes, any_b64 = [], 0, False
    for img in images:
        data = _encode_image(img, fmt, quality)
        url = _upload(data, fmt)
        if url:
            items.append(url)
        else:
            b64 = base64.b64encode(data).decode("ascii")
            inline_bytes += len(b64)
            any_b64 = True
            items.append(f"data:{_FORMAT_MIME[fmt]};base64,{b64}")
    if any_b64 and inline_bytes > MAX_INLINE_BYTES:
        raise RuntimeError(
            f"inline base64 output is {inline_bytes / 1e6:.1f}MB, above the {MAX_INLINE_BYTES / 1e6:.0f}MB cap. "
            "Configure S3_BUCKET/S3_ACCESS_KEY_ID/S3_SECRET_ACCESS_KEY (and optionally S3_PUBLIC_BASE_URL) "
            "to return URLs, or request fewer/smaller images."
        )
    return items, ("base64" if any_b64 else "s3")


class _PhaseTimer:
    """Approximate encode/denoise/decode split via PyTorch forward hooks (CUDA-synced)."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.times = {"encode": 0.0, "denoise": 0.0, "decode": 0.0}
        self._handles = []

    def _wrap(self, module, key):
        import torch

        state = {"t": 0.0}

        def pre(_m, _i):
            torch.cuda.synchronize()
            state["t"] = time.perf_counter()

        def post(_m, _i, _o):
            torch.cuda.synchronize()
            self.times[key] += time.perf_counter() - state["t"]

        self._handles.append(module.register_forward_pre_hook(pre))
        self._handles.append(module.register_forward_hook(post))

    def __enter__(self):
        try:
            import torch

            if not torch.cuda.is_available():
                return self
            for name, key in (("text_encoder", "encode"), ("transformer", "denoise"), ("vae", "decode")):
                module = getattr(self.pipe, name, None)
                if module is not None:
                    self._wrap(module, key)
        except Exception:  # noqa: BLE001
            self._handles = []
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                pass
        self._handles = []
        return False


def _invoke(pipe, kwargs, want_caption):
    with _PhaseTimer(pipe) as timer:
        if want_caption:
            out = pipe(**kwargs, output=["images", "prompt"])
            images, used_prompt = out["images"], out.get("prompt", kwargs["prompt"])
        else:
            images = pipe(**kwargs, output="images")
            used_prompt = kwargs["prompt"]
    return images, used_prompt, timer.times


def generate(job_input):
    prompt = job_input.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise ValueError("`prompt` (non-empty string) is required")

    t_pre0 = time.perf_counter()
    refs = _load_refs(job_input.get("reference_images") or job_input.get("image"))
    boxes = job_input.get("boxes")
    num_images = int(job_input.get("num_images_per_prompt") or job_input.get("num_images") or 1)
    num_images = max(1, min(num_images, MAX_IMAGES))
    steps = int(job_input.get("num_inference_steps") or DEFAULT_STEPS)
    fmt = str(job_input.get("output_format") or "webp").lower()
    if fmt not in _FORMAT_EXT:
        raise ValueError("output_format must be png, jpeg, or webp")
    quality = int(job_input.get("quality") or 90)

    height = job_input.get("height")
    width = job_input.get("width")
    if refs is None and height is None and width is None:
        height = width = DEFAULT_RESOLUTION
    height = int(height) if height else None
    width = int(width) if width else None

    seed = int(job_input["seed"]) if job_input.get("seed") is not None else int(time.time() * 1000) % (2**63 - 1)
    preprocess_s = time.perf_counter() - t_pre0

    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    kwargs = {
        "prompt": prompt,
        "generator": torch.Generator().manual_seed(seed),
        "num_inference_steps": steps,
        "num_images_per_prompt": num_images,
    }
    if refs is not None:
        kwargs["image"] = refs
    if boxes is not None:
        kwargs["boxes"] = boxes
    full_hd = (width, height) == (1920, 1080)
    if height is not None:
        # Generate on the latent grid, then crop four rows from each edge.
        kwargs["height"] = 1088 if full_hd else height
    if width is not None:
        kwargs["width"] = width

    model_path = _resolve_model_dir()
    t_gen0 = time.perf_counter()
    try:
        images, used_prompt, phases = _invoke(get_pipeline(), kwargs, _HAS_UPSAMPLER)
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        log("OutOfMemoryError during generation -> rebuild bf16 + CPU offload and retry once")
        _rebuild(model_path, "bf16", force_offload=True)
        images, used_prompt, phases = _invoke(_PIPE, kwargs, _HAS_UPSAMPLER)
    generate_s = time.perf_counter() - t_gen0

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    t_up0 = time.perf_counter()
    if full_hd:
        if not images or any(image.size != (1920, 1088) for image in images):
            raise ValueError("expected 1920 x 1088 pipeline output for the 1080p crop")
        images = [image.crop((0, 4, 1920, 1084)) for image in images]
    items, storage = _render(images, fmt, quality)
    upload_s = time.perf_counter() - t_up0

    out_w, out_h = images[0].size if images else (width or DEFAULT_RESOLUTION, height or DEFAULT_RESOLUTION)
    timings = {
        "load": round(_PIPE_LOAD_S, 3),
        "preprocess": round(preprocess_s, 3),
        "encode": round(phases["encode"], 3),
        "denoise": round(phases["denoise"], 3),
        "decode": round(phases["decode"], 3),
        "generate_total": round(generate_s, 3),
        "upload": round(upload_s, 3),
    }
    log(f"job timings {timings} peak_vram={peak_gb:.2f}GB mode={_PIPE_MODE}")

    return {
        "images": items,
        "storage": storage,
        "output_format": fmt,
        "prompt": used_prompt,
        "seed": seed,
        "num_inference_steps": steps,
        "num_images": len(images),
        "num_reference_images": len(refs) if refs else 0,
        "width": out_w,
        "height": out_h,
        "precision": _PIPE_MODE,
        "peak_vram_gb": round(peak_gb, 2),
        "timings": timings,
    }


def handler(job):
    job_input = job.get("input") or {}
    try:
        return generate(job_input)
    except Exception as exc:  # noqa: BLE001
        log("job failed:", repr(exc))
        log(traceback.format_exc())
        return {"error": repr(exc)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="path to a test_input.json for a single local run")
    parser.add_argument("--out-dir", default="outputs", help="local mode: where to save the images (default: outputs)")
    args, _ = parser.parse_known_args()

    if args.input:
        # Local validation run: one job, images saved to disk so they can be inspected.
        with open(args.input, "r", encoding="utf-8") as f:
            payload = json.load(f)
        result = handler({"input": payload.get("input", payload)})

        saved = []
        if "error" not in result:
            ext = _FORMAT_EXT.get(result.get("output_format") or "webp", "webp")
            stem = os.path.splitext(os.path.basename(args.input))[0]
            os.makedirs(args.out_dir, exist_ok=True)
            for i, item in enumerate(result.get("images") or []):
                if item.startswith("data:"):
                    raw = base64.b64decode(item.split(",", 1)[1])
                else:
                    import requests

                    resp = requests.get(item, timeout=120)
                    resp.raise_for_status()
                    raw = resp.content
                path = os.path.abspath(os.path.join(args.out_dir, f"{stem}_{i}.{ext}"))
                with open(path, "wb") as f:
                    f.write(raw)
                saved.append(path)

        # Print metadata only: inline base64 payloads would hide the timings/peak VRAM.
        meta = {k: v for k, v in result.items() if k != "images"}
        if saved:
            meta["images"] = saved
        elif "images" in result:
            meta["images"] = [str(i)[:64] + "..." for i in result["images"]]
        print(json.dumps(meta, indent=2))
    else:
        # Warm the model in the background so the worker pings RunPod immediately;
        # the first job blocks on the same lock until weights are ready.
        threading.Thread(target=get_pipeline, daemon=True).start()
        runpod.serverless.start({"handler": handler})




