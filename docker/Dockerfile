# Headless GPU training worker for lora-factory v2 (Google Cloud Batch L4 Spot)
# Built EXCLUSIVELY via Google Cloud Build (`gcloud builds submit`) -> Artifact Registry.
# Never run local `docker build` on amazonia-vm.

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_cache \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TORCH_CUDA_ARCH_LIST="8.9"

# Pin reproducible ostris/ai-toolkit commit (verified 2026-11-28)
ARG AI_TOOLKIT_COMMIT=89680b0e84a6aa0540d44b93025056b128369e54

RUN apt-get update && apt-get install --no-install-recommends -y \
    git \
    curl \
    ca-certificates \
    build-essential \
    python3.12 \
    python3.12-dev \
    python3-pip \
    python3-venv \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/bin/python

WORKDIR /app

# Install PyTorch CUDA 12.6 (broad compatibility with GCP Cloud Batch L4 drivers >= 560)
RUN python -m pip install --break-system-packages \
    torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu126

# Clone ostris/ai-toolkit at pinned commit
RUN git clone https://github.com/ostris/ai-toolkit.git /app/ai-toolkit \
    && cd /app/ai-toolkit \
    && git checkout "${AI_TOOLKIT_COMMIT}" \
    && git submodule update --init --recursive

WORKDIR /app/ai-toolkit

# Install headless training requirements (keep av/librosa/mutagen imported by config_modules,
# drop video-only torchcodec & web UI servers)
RUN grep -vE '^(torchcodec|gradio|fastapi|uvicorn)' requirements_base.txt > requirements_headless.txt \
    && python -m pip install --break-system-packages -r requirements_headless.txt scipy==1.12.0 \
    && python -c "import torch, diffusers, transformers, peft, safetensors, bitsandbytes, optimum.quanto; from jobs import ExtensionJob; from extensions_built_in.sd_trainer.SDTrainer import SDTrainer; print('ai-toolkit worker build OK:', torch.__version__, diffusers.__version__, ExtensionJob.__name__, SDTrainer.__name__)"

COPY entrypoint.py /app/entrypoint.py
RUN chmod +x /app/entrypoint.py

ENTRYPOINT ["python", "/app/entrypoint.py"]
