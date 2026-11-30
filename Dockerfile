# FLUX.3 Image Klein (distilled) - RunPod Serverless worker
# CUDA 12.8 runtime (no compiler needed: every dep ships a cp312 wheel).
# FP8 (fp8r) requires Ada+ (compute 8.9).
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    HF_HUB_ENABLE_HF_TRANSFER=1

# System python runtime + curl/git for hub downloads. No build-essential: all
# pinned deps below have manylinux cp312 wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv \
        git curl ca-certificates \
    && ln -sf /usr/bin/python3 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/*

# PyTorch (CUDA 12.8 wheels) - pinned.
RUN pip install --break-system-packages --no-cache-dir \
        torch==2.9.1 torchvision==0.24.1 \
        --index-url https://download.pytorch.org/whl/cu128

# Runtime stack. Versions are PROVISIONAL: they satisfy the declared
# constraints of diffusers 0.43.0 (hf-hub>=1.32,<3.0; safetensors>=0.8.0;
# transformers>=4.41.2). Re-pin from `pip freeze` after the 4090 validation run.
RUN pip install --break-system-packages --no-cache-dir \
        "diffusers==0.43.0" \
        "transformers==5.24.1" \
        "accelerate==1.16.0" \
        "huggingface_hub==2.5.0" \
        "hf_transfer==0.1.9" \
        "safetensors==0.8.0" \
        "sentencepiece==0.2.3" \
        "protobuf==7.36.2" \
        "ftfy==6.3.1" \
        "pillow==13.0.0" \
        "numpy==2.5.5" \
        "requests==2.34.2" \
        "boto3==1.44.12" \
        "runpod==2.4.0"

# The model is NOT baked in. Populate a Network Volume with scripts/seed_volume.py
# (or set AUTO_DOWNLOAD=1). Keeps the image small so it builds on ordinary CI.
ENV MODEL_ID=black-forest-labs/flux-3-image-klein

WORKDIR /app
COPY . /app
RUN chmod +x /app/entrypoint.sh

# Invoke bash explicitly: the script lives in the WORKDIR, and an absolute
# interpreter path makes the container immune to a lost exec bit or CRLF shebang.
CMD ["/bin/bash", "/app/entrypoint.sh"]
