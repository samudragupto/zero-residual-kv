FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    CUDA_HOME=/usr/local/cuda-12.4 \
    TORCH_CUDA_ARCH_LIST="8.9" \
    ZRKV_BUILD_CUDA="1" \
    PATH="/opt/venv/bin:/usr/local/cuda-12.4/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    python3-pip \
    git \
    make \
    ninja-build \
    clang-format \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt requirements.lock pyproject.toml setup.py ./
COPY src ./src

RUN python3.10 -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 \
    && /opt/venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt \
    && ZRKV_BUILD_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 /opt/venv/bin/pip install --no-build-isolation --no-deps -e .

COPY . .
RUN ln -s /opt/venv /workspace/.venv && mkdir -p /cache/huggingface results figures

CMD ["make", "reproduce"]
