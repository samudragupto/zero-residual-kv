# Zero-Residual KV (`zrkv`) — Implementation Plan

> **Zero-Residual Inference: CUDA-Accelerated Selective KV-Cache Scrubbing for DPDP-Aligned Multi-Tenant LLMs**
> Target venue: ISB Data Science Summit 2027 (Track: Responsible AI / Digital Trust / Privacy)

---

## 1. Research Questions (Fixed — Do Not Alter Without Approval)

- **RQ1 (Overhead):** What latency does physically scrubbing evicted PII KV rows add, compared with naive masking or naive deletion, across sequence lengths 512 to 4096?
- **RQ2 (Influence / the core gap):** Does physical erasure of PII rows remove the PII's influence on the model? Physical erasure cannot remove the influence on later tokens' K/V, which were computed while attending to the PII. Quantify this residual influence and show whether suffix repair closes it, and at what compute cost.
- **RQ3 (Systems):** Does a fused CUDA scrub-and-compact kernel reduce overhead compared with a PyTorch-native erase (`index_select`, copy, `fill_`, new allocations)?

---

## 2. Threat Model & Policies

### Threat Model
- **In scope:**
  - KV-arena rows (K and V, per layer, per token).
  - Scratch buffers used during eviction/compaction.
  - Host copies created by `zrkv` code.
- **Out of scope (declared limitations):**
  - Forward-pass activation workspaces and intermediate buffers.
  - Model weights.
  - OS swap.
  - Driver-level memory remanence.
  - Physical attacks on hardware.
- **Mandatory disclaimer:** Software overwrite is not a guaranteed forensic erasure against physical attacks.

### Policies

| ID | Name | Behaviour |
|----|------|-----------|
| P0 | `naive_mask` | Attention mask zeroes PII positions. KV rows stay in VRAM. |
| P1 | `naive_delete` | `index_select` compaction. Old tensors freed to the caching allocator with no overwrite. |
| P2 | `zrkv_scrub` | Fused scrub-and-compact. Physical erasure, no suffix repair. |
| P3 | `zrkv_scrub_repair` | P2 plus causal suffix recomputation (gap-preserving absolute positions). |
| P4 | `oracle` | Full recomputation from scratch on the PII-free sequence (gold standard). |

---

## 3. Target Environment & Memory Budget

### Verified Host Environment
- **Host:** Lenovo LOQ 15APH8, AMD Ryzen 7 7840HS, 16 GB DDR5, Windows 11.
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU, Ada Lovelace, compute capability **8.9** (`sm_89`), **8188 MiB** GDDR6 VRAM.
- **Host NVIDIA driver:** `621.47` (Windows driver only — **never** install a Linux GPU driver inside WSL2).
- **WSL2 runtime:** `Ubuntu` (Ubuntu 24.04.4 LTS, noble), stored at `D:\wsl\Ubuntu` (moved from `C:\` so builds/venvs have >100 GB free). `gcc` 13.3.0, `g++`, `make`, and `uv` available. CUDA Toolkit 12.4.1 (`V12.4.131`), Nsight Compute (`2024.1.1.0`), and Nsight Systems (`2023.4.4.54`) are installed user-locally in `$HOME/.local/cuda-12.4` via official NVIDIA `.deb` packages (no `sudo`, strictly no Linux GPU driver). `nvcc` compiles `sm_89` directly with GCC 13.3.0 (no `-allow-unsupported-compiler` flag needed).
- **Python:** 3.10 in a `uv`-managed `.venv` (`/home/user/.venvs/zero-residual-kv` on fast WSL ext4).
- **PyTorch:** `2.5.1+cu124`. CUDA extensions built with `TORCH_CUDA_ARCH_LIST="8.9"` and `-gencode arch=compute_89,code=sm_89`.
- **Disk & Caches:** Heavy caches are directed to `/mnt/d`:
  - `HF_HOME=/mnt/d/hf_cache`
  - `UV_CACHE_DIR=/mnt/d/uv_cache`
  - `PIP_CACHE_DIR=/mnt/d/pip_cache`
  - `TMPDIR=/mnt/d/tmp`
- **Profiling:** Nsight Compute (`ncu` 2024.1.1.0) and Nsight Systems (`nsys` 2023.4.4.54) installed under `$HOME/.local/cuda-12.4`.

### Memory Budget

| Component | Configuration | Approximate VRAM |
|-----------|--------------|------------------|
| Dev model | `Qwen/Qwen2.5-1.5B-Instruct` FP16 | ~3.1 GB weights |
| Final model | `Qwen/Qwen2.5-3B-Instruct` NF4 4-bit (bitsandbytes) | ~2.0 GB weights |
| KV cache (3B, per token) | 36 layers × 2 KV heads × 128 dim × 2 (K,V) × 2 B | 36,864 B / token |
| KV cache (3B, 4096 tokens) | 4096 × 36,864 B | ~144 MiB (~150 MB) |
| Scratch buffer (3B, 4096 tokens) | Same footprint as arena (scrubbed in fused launch) | ~144 MiB (~150 MB) |

> **Hard rule:** Do **not** attempt `Qwen/Qwen2.5-3B-Instruct` in FP16. Log peak VRAM for every experiment.

---

## 4. Planned Repository Layout

```text
zero-residual-kv/
├── .github/workflows/{ci.yml, gpu-validation.yml, release.yml}
├── .github/dependabot.yml
├── docs/{PLAN.md, threat_model.md, methodology.md, reproduce.md, ci.md, abstract.md}
├── configs/{experiment_default.yaml, experiment_smoke.yaml}
├── scripts/doctor.py
├── src/zrkv/
│   ├── __init__.py
│   ├── engine/{qwen2_forward.py, weights.py, session.py}
│   ├── cache/{kv_arena.py, metadata.py}
│   ├── policies/{base.py, naive_mask.py, naive_delete.py, zrkv_scrub.py, zrkv_repair.py, oracle.py}
│   ├── pii/{detector.py, canary.py}
│   ├── metrics/{residual.py, influence.py, perplexity.py, latency.py, stats.py}
│   ├── csrc/{scrub_kernels.cu, scrub_kernels.cuh, bindings.cpp}
│   └── _fallback.py
├── benchmarks/{bench_eviction.py, bench_end_to_end.py}
├── experiments/{run_all.py, smoke.py, make_figures.py}
├── tests/{test_fallback_semantics.py, test_parity_hf.py, test_kernels_gpu.py,
│          test_residual_scan.py, test_pii_detector.py, test_repair_equivalence.py}
├── figures/
├── results/
├── setup.py
├── pyproject.toml
├── requirements.txt
├── requirements.lock
├── Dockerfile
├── Makefile
├── .pre-commit-config.yaml
├── .gitignore
├── CITATION.cff
├── LICENSE
├── CHANGELOG.md
├── CONTRIBUTING.md
├── SECURITY.md
└── README.md
```

---

## 5. Phase Breakdown and Gates

| Phase | Deliverable | Hard GATE (must pass before continuing) |
|-------|-------------|-----------------------------------------|
| **0** | Repo init, `docs/PLAN.md`, `.gitignore`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `requirements.lock`, `setup.py` stub, `scripts/doctor.py`, `Makefile`, Python 3.10 `.venv` + PyTorch 2.5.1+cu124, user-local CUDA Toolkit 12.4.1 (`nvcc`, `ncu`, `nsys`). | `make doctor` passes (GPU 8.9, VRAM, driver, `nvcc` 12.4, `ncu`, `nsys`, `torch` CUDA, `HF_HOME`). |
| **1** | Custom Qwen2 forward pass (`qwen2_forward.py`) + safetensors weight loader (`weights.py`). RMSNorm (`eps=1e-6`), RoPE (`theta=1e6`), GQA via SDPA, SwiGLU, QKV biases, tied embeddings. | HF logits parity test passes on 3 prompts: 100% top-1 agreement and max abs logit diff < `2e-2` in FP16. |
| **2** | Contiguous FP16 KV arena `[L, 2, S_max, H_kv, D]` storing post-RoPE keys at absolute `position_ids`, device metadata (`tenant_id`, `session_id`, `abs_pos`, `pii_flag`, `live`), redacted host-side token/PII span map. | Arena unit tests and RoPE / absolute-position tests pass. |
| **3** | CUDA kernels (`gather_survivors_kernel`, `writeback_and_scrub_kernel`, `verify_zero_kernel`, `hash_rows_kernel`, `forensic_dump_kernel`) + PyTorch C++ bindings (`scrub_and_compact`) + pure-PyTorch `_fallback.py`. Built only when `ZRKV_BUILD_CUDA=1`. | `test_kernels_gpu` matches `_fallback` byte-for-byte; `verify_zero_kernel` returns 0; `scratch` scrubbed in fused launch. |
| **4** | All five policies (`P0`–`P4`) and `SecureKVEngine` / session API with zero-alloc, zero-sync hot path in `evict()`. | `test_repair_equivalence`: P3 matches P4 logits within tolerance using gap-preserving absolute positions. |
| **5** | Synthetic PII detector (Aadhaar + optional Verhoeff, PAN, Indian mobile `+91`, payment cards + Luhn, IFSC, email; optional Presidio hook) + per-run random canary generator. | Golden-file tests pass; precision and recall on synthetic corpus reported. |
| **6** | Metrics (`residual.py`, `influence.py`, `perplexity.py`, `latency.py`, `stats.py`): 64-bit FNV-1a residual scanner, KL vs P4, greedy canary extraction rate, WikiText-2 PPL, CUDA event timing (20 warmup, median of 100), 5-seed bootstrap CIs. | Residual scanner hard gate: P0/P1 > 0 `residual_rows`, P2/P3/P4 == 0 `residual_rows`. |
| **7** | Benchmarks (`bench_eviction.py`, `bench_end_to_end.py`), experiment runners (`run_all.py`, `smoke.py`), Nsight Compute profiling report, and 300 dpi PNG+PDF poster figures (`make_figures.py`). | `make reproduce` runs end-to-end cleanly; all figures generated from `results/` with seeds and hardware metadata. |
| **8** | Documentation (`README.md`, `threat_model.md`, `methodology.md`, `reproduce.md`, `ci.md`, `abstract.md` ≤ 300 words), CI/CD workflows (`ci.yml`, `gpu-validation.yml`, `release.yml`), `dependabot.yml`, `Dockerfile`, `.pre-commit-config.yaml`, `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`. | CI green on `main`; GPU validation workflow validated. |

---

## 6. Key Engineering Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| `C:\` disk nearly full (16 GB free, 97% used) | Installs/caches could fail or stall Windows | Redirect `HF_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `TMPDIR` to `/mnt/d/...`; keep Python `.venv` on WSL ext4 (`/home/user/.venvs/zero-residual-kv`); delete downloaded installers immediately. |
| Ubuntu 24.04 ships GCC 13 vs CUDA 12.4 | `nvcc` host-compiler mismatch errors | Verify GCC version compatibility during CUDA setup; pass `-allow-unsupported-compiler` in `setup.py` / `nvcc` flags only if required, or use GCC 12 if available. |
| No passwordless `sudo` in automated shell | Cannot run `apt install cuda-toolkit-12-4` | Install CUDA Toolkit 12.4.1 user-locally into `$HOME/.local/cuda-12.4` via NVIDIA's official runfile with `--toolkit --toolkitpath=...` (no driver install). |
| Hot-path allocation or hidden host sync in `evict()` | Inflates latency, breaks Rule 6 | Pre-allocate arena, scratch, mask, and metadata tensors; avoid `.item()`, `.cpu()`, or `torch.cuda.synchronize()` inside `evict()`; audit with CUDA events and allocator stats. |
| Caching allocator drops or overwrites freed P1 blocks | Weak/flaky forensic residual probe | Record raw `data_ptr()` before freeing in P1; never call `torch.cuda.empty_cache()` during forensic probes so segments stay mapped. |
| Post-compaction RoPE position corruption | Mismatch between P3 and P4 oracle logits | Store K post-RoPE at absolute `position_ids`; pass original gap-preserving `position_ids` during decode, suffix repair, and P4 oracle runs. |
| `scratch` buffer leaks evicted PII KV rows | Violates zero-residual guarantee | Scrub both the vacated arena tail `[new_len, old_len)` and the used region of `scratch` inside the same fused `writeback_and_scrub_kernel` launch. |
| PII logging leakage | Violates Rules 3–4 | Redact or SHA-256 hash raw prompts before logging at INFO level; label all synthetic data `SYNTHETIC`; generate canaries randomly per run. |
| WSL2 vs Windows model cache path mismatch | Duplicate downloads / wasted disk | Always set `HF_HOME=/mnt/d/hf_cache` inside WSL2 (maps to `D:\hf_cache`). |
