# zero-residual-kv (`zrkv`)

**Zero-Residual Inference: CUDA-Accelerated Selective KV-Cache Scrubbing for DPDP-Aligned Multi-Tenant LLMs**

[![CI](https://img.shields.io/badge/CI-ruff%20%7C%20black%20%7C%20mypy%20%7C%20pytest-blue)](#testing--ci)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%20sm__89-76b900)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu124-ee4c2c)](#environment)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)
[![Venue](https://img.shields.io/badge/Poster-ISB%20Data%20Science%20Summit%202027-purple)](docs/abstract.md)

A reproducible systems-and-privacy research repository investigating **physical KV-cache scrubbing**, **causal suffix repair**, and **residual influence** in multi-tenant LLM inference under data-erasure mandates such as India's DPDP Act.

---

## Abstract

See [docs/abstract.md](docs/abstract.md) for the full ISB Data Science Summit 2027 poster abstract (≤ 300 words).

Standard masking (`P0`) and deletion (`P1`) leave PII-derived KV rows resident in GPU memory. `zrkv` implements a fused `sm_89` CUDA scrub-and-compact kernel that physically overwrites both evicted KV-arena rows and its own compaction scratch buffer with **0 residual rows** and **0 freed non-zero bytes**. However, physical erasure alone (`P2`) cannot eliminate indirect influence encoded in later tokens' KV states; pairing scrubbing with gap-preserving causal suffix repair (`P3`) closes KL divergence against the PII-free oracle (`P4`) from `0.0224` down to `0.0000` nats.

---

## Architecture

```mermaid
flowchart LR
    T["Tenant Text + Synthetic PII"] --> D["PIIDetector (Regex + Luhn/Verhoeff)"]
    D --> M["Custom Qwen2 Forward (FP16 / NF4)<br/>Post-RoPE Absolute Positions"]
    M --> A["Contiguous KV Arena<br/>[L, 2, S_max, H_kv, D]"]
    A --> P{"Eviction Policy (P0–P4)"}
    P -->|P2/P3| K["Fused CUDA scrub_and_compact<br/>(gather → writeback → scrub tail + scratch)"]
    K --> R["Causal Suffix Repair (P3)<br/>(gap-preserving abs position_ids)"]
    K --> S["64-bit FNV-1a Residual Scanner<br/>S_unique = H(pii) \ H(non_pii)"]
    P -->|P0/P1| S
    S --> Rep["EvictionReport<br/>(residual_rows, freed_nonzero_bytes, latency_ms)"]
```

---

## Quick Start

```python
from zrkv import SecureKVEngine, Policy

engine = SecureKVEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", max_tokens=4096)
session = engine.new_session(tenant_id=7)
session.append_text("Customer card: 4111 1111 1111 1111 (SYNTHETIC)", pii_detect=True)
session.append_text("Summarise the ticket.")
report = session.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR)
print(
    report.latency_ms,
    report.rows_scrubbed,
    report.residual_rows,       # 0
    report.freed_nonzero_bytes, # 0
    report.repair_tokens,
    report.peak_vram_mb,
)
```

### Reproduce Everything

```bash
export HF_HOME=/mnt/d/hf_cache
export CUDA_HOME=$HOME/.local/cuda-12.4
export TORCH_CUDA_ARCH_LIST=8.9

make install      # Python 3.10 venv + pinned requirements
make build-cuda   # Compile zrkv._C for sm_89
make doctor       # Phase 0 environment gate
make reproduce    # doctor -> test -> test-gpu -> bench -> figures
```

See [docs/reproduce.md](docs/reproduce.md) for WSL2 and Docker instructions.

---

## Measured Results (NVIDIA RTX 4060 Laptop GPU, `sm_89`, 5 Seeds)

### Hardware & Parity Gates
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU, compute capability `8.9`, `8188 MiB` VRAM, Windows driver `621.47` (WSL2 Ubuntu 24.04).
- **HF Logits Parity (`Qwen/Qwen2.5-1.5B-Instruct` FP16):** `max_diffs = [0.0, 0.0, 0.0]`, **100% top-1 agreement** across 3 prompts.
- **CUDA vs. Fallback Equivalence:** **13/13** GPU kernel tests match `_fallback.py` byte-for-byte with **0 bytes** allocated on the `evict()` hot path.
- **Synthetic PII Detector:** **1.000** precision, **1.000** recall on the 70-case synthetic corpus (Aadhaar/Verhoeff, PAN, `+91` mobile, Card/Luhn, IFSC, Email).
- **TTFT / Decode (`1.5B FP16`):** `34.41 ms` TTFT, `42.63 tok/s` decode.
- **Secondary Validation (`Qwen/Qwen2.5-3B-Instruct` NF4 4-bit):** `36,864 B/token` (`144.0 MiB` at 4096 tokens), `residual_rows = 0`, `freed_nonzero_bytes = 0`, peak VRAM = **`5,456.96 MiB`**.

### RQ1 & RQ3 — Eviction Latency (`ms`, mean across 5 seeds, 20 warmup + median of 100 runs)

| Method | L = 512 | L = 1024 | L = 2048 | L = 4096 |
|--------|---------|----------|----------|----------|
| P0: `naive_mask` | 0.051 | 0.047 | 0.047 | 0.053 |
| P1: `naive_delete` | 0.432 | 0.790 | 1.488 | 2.933 |
| PyTorch-native erase (RQ3 baseline) | 0.482 | 0.882 | 1.723 | 3.362 |
| **P2: `zrkv_scrub` (1-pass CUDA)** | **0.314** | **0.739** | **1.559** | **3.115** |
| P2: `zrkv_scrub` (3-pass CUDA) | 0.329 | 0.892 | 2.017 | 4.054 |
| P3: `zrkv_scrub_repair` | 42.319 | 73.701 | 147.342 | 329.301 |

Fused CUDA `zrkv_scrub_1pass` achieves **100.0% theoretical warp occupancy** across all 4 kernels (24 SMs, 6 blocks/SM × 256 threads/block), **378.2 GB/s** effective bandwidth at `L=512` (L2-resident), and **183.0–184.4 GB/s** at `L=1024–4096` (~72% of the 256 GB/s GDDR6 peak). It beats PyTorch-native erase by **1.54×** at `L=512` and adds only **+0.18 ms (+6.2%)** over `naive_delete` at `L=4096`.

### RQ2 — Residual Proof & Indirect Influence (5 seeds, 200 KL probes, 50 canary probes × 32 tokens)

| Policy | Residual Rows | Freed Non-Zero Bytes | KL vs. Oracle (P4) [95% CI] | Canary Extraction | WikiText-2 PPL |
|--------|---------------|----------------------|-----------------------------|-------------------|----------------|
| P0: `naive_mask` | 1,038.0 | 531,457 | 0.0224 [0.0209, 0.0241] | 0.0% | 12.86 |
| P1: `naive_delete` | 1,038.0 | 531,457 | 0.0224 [0.0209, 0.0241] | 0.0% | 12.86 |
| P2: `zrkv_scrub` | **0.0** | **0** | 0.0224 [0.0209, 0.0241] | 0.0% | 12.86 |
| **P3: `zrkv_scrub_repair`** | **0.0** | **0** | **0.0000 [0.0000, 0.0000]** | **0.0%** | **12.74** |
| P4: `oracle` | **0.0** | **0** | **0.0000 [0.0000, 0.0000]** | **0.0%** | **12.74** |

### Generated Poster Figures (`figures/`, 300 dpi PNG + PDF)
- `fig1_latency_overhead.{png,pdf}` — RQ1 & RQ3 eviction latency vs. sequence length
- `fig2_vram_residual.{png,pdf}` — VRAM residual heatmap (`P0` leaking vs. `P2` clean) + summary table
- `fig3_repair_curve.{png,pdf}` — RQ2 KL divergence, canary extraction, and PPL vs. repair tokens
- `fig4_kernel_profile.{png,pdf}` — Effective memory bandwidth and theoretical occupancy (`sm_89`)

> **Nsight Compute note:** On WSL2/Windows hosts where GPU performance counters are restricted by host policy (`ERR_NVGPUCTRPERM`), `results/ncu_kernel_profile.txt` preserves the exact `ncu` diagnostic alongside `cudaOccupancyMaxActiveBlocksPerMultiprocessor` occupancy and measured CUDA-event bandwidth.

---

## Threat Model & Honest Limitations

- **In scope:** KV-arena rows (K and V across all layers), compaction scratch buffers, and host logs created by `zrkv`.
- **Out of scope:** Forward-pass activation workspaces and intermediate buffers, model weights, OS swap, driver-level memory remanence, and physical hardware attacks.
- **Disclaimer:** Software overwrite is **not** a guaranteed forensic erasure against physical attacks.

See [docs/threat_model.md](docs/threat_model.md), [docs/methodology.md](docs/methodology.md), and [SECURITY.md](SECURITY.md).

---

## Testing & CI

- `make lint`: `ruff`, `black --check`, `mypy src`
- `make test`: CPU unit tests with **≥ 80% coverage gate** (current: **85.0%**)
- `make test-gpu`: HF parity, CUDA vs. fallback byte-for-byte, repair equivalence, residual = 0 hard gate
- GitHub Actions: [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/gpu-validation.yml`](.github/workflows/gpu-validation.yml) (self-hosted `[self-hosted, linux, x64, gpu, rtx4060]`, never triggered on fork PRs), [`.github/workflows/release.yml`](.github/workflows/release.yml)

---

## Citation & License

Licensed under the [Apache License 2.0](LICENSE). Citation metadata is available in [CITATION.cff](CITATION.cff).
