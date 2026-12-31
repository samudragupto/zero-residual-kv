# Reproducibility Guide

## Option A: WSL2 (Windows 11 + NVIDIA RTX 4060 Laptop GPU)

### Prerequisites
- Windows NVIDIA driver installed (do **not** install a Linux GPU driver inside WSL2).
- WSL2 Ubuntu (22.04 or 24.04) with `gcc`, `g++`, `make`, and `uv` (or Python 3.10).
- CUDA Toolkit 12.4 (`nvcc` 12.4), Nsight Compute (`ncu`), and Nsight Systems (`nsys`).
- HuggingFace cache directory (e.g., `export HF_HOME=/mnt/d/hf_cache`).

> **Storage tip:** On laptops with limited `C:\` space, store the WSL2 distribution on `D:\` (`wsl --manage Ubuntu --move D:\wsl\Ubuntu`) and point `HF_HOME`, `UV_CACHE_DIR`, and `PIP_CACHE_DIR` to `/mnt/d/...`.

### Step-by-Step

```bash
git clone <repo-url>
cd zero-residual-kv

export HF_HOME=/mnt/d/hf_cache
export TORCH_CUDA_ARCH_LIST=8.9
export CUDA_HOME=$HOME/.local/cuda-12.4

# 1. Create Python 3.10 venv and install pinned dependencies
make install

# 2. Compile CUDA kernels for sm_89
make build-cuda

# 3. Verify environment gate (GPU 8.9, nvcc 12.4, ncu, nsys, torch cu124, HF_HOME)
make doctor

# 4. Run full reproducible pipeline (tests + GPU gates + 5-seed benchmarks + 300 dpi figures)
make reproduce
```

Individual targets:
- `make lint` — `ruff`, `black --check`, `mypy`
- `make test` — CPU unit tests with ≥80% coverage gate
- `make test-gpu` — HF parity, CUDA vs fallback byte-for-byte, repair equivalence, residual = 0 hard gate
- `make bench` — RQ1–RQ3 5-seed suite + Nsight profile -> `results/`
- `make figures` — regenerates all 4 PNG+PDF figures at 300 dpi -> `figures/`

## Option B: Docker (`nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04`)

Requires Docker with the NVIDIA Container Toolkit enabled.

```bash
docker build -t zrkv:0.1.0 .
docker run --rm --gpus all \
  -v /path/to/hf_cache:/cache/huggingface \
  -v "$(pwd)/results:/workspace/results" \
  -v "$(pwd)/figures:/workspace/figures" \
  zrkv:0.1.0
```
