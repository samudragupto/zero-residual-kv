# CI/CD & Self-Hosted GPU Runner Guide

## Workflows

1. **`.github/workflows/ci.yml`** (every push & PR to `main`):
   - `ruff`, `black --check`, `mypy src`, `clang-format --dry-run --Werror` on `src/zrkv/csrc/*`.
   - CPU unit tests with `pytest --cov` (fails below **80%** coverage).
   - CUDA compile check inside `nvidia/cuda:12.4.1-devel-ubuntu22.04` with `ZRKV_BUILD_CUDA=1` and `TORCH_CUDA_ARCH_LIST=8.9`.
   - `gitleaks` secret scanning and `pip-audit` dependency auditing on `requirements.lock`.
2. **`.github/workflows/gpu-validation.yml`** (`workflow_dispatch` + weekly Monday 03:00 UTC schedule):
   - Runs on self-hosted runner labelled `[self-hosted, linux, x64, gpu, rtx4060]`.
   - Runs `make doctor`, `make build-cuda`, `pytest -m gpu`, and either `experiments/smoke.py` or full `experiments/run_all.py` + `experiments/make_figures.py`.
   - Uploads `results/`, `figures/`, and `junit-gpu.xml` as artifacts.
3. **`.github/workflows/release.yml`** (on tags `v*`):
   - Builds sdist and wheel (`ZRKV_BUILD_CUDA=0`), bundles `results/` and `figures/`, generates `SHA256SUMS.txt`, and publishes a GitHub Release.

## Registering the Self-Hosted Runner in WSL2

1. In GitHub repository settings: **Settings → Actions → Runners → New self-hosted runner → Linux x64**.
2. Inside WSL2 Ubuntu:
   ```bash
   mkdir -p ~/actions-runner && cd ~/actions-runner
   # Download and verify the runner tarball from GitHub UI instructions
   ./config.sh --url https://github.com/<owner>/zero-residual-kv \
     --token <ONE_TIME_TOKEN> \
     --labels self-hosted,linux,x64,gpu,rtx4060
   ./run.sh
   ```
3. Ensure `HF_HOME=/mnt/d/hf_cache` and `CUDA_HOME=$HOME/.local/cuda-12.4` are accessible to the runner user.

## Security Rules (Mandatory)

- **Never** run self-hosted GPU runners on `pull_request` events from external forks (arbitrary untrusted code execution on your host GPU).
- Restrict `gpu-validation.yml` strictly to `workflow_dispatch` and `schedule`.
- Pin `permissions: contents: read` in `gpu-validation.yml`.
- Rotate runner registration tokens if compromised and never commit `.env` or tokens.
