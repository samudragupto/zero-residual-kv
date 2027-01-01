# zero-residual-kv (`zrkv`)

**Zero-Residual Inference: CUDA-Accelerated Selective KV-Cache Scrubbing for DPDP-Aligned Multi-Tenant LLMs**

[![CI](https://img.shields.io/badge/CI-ruff%20%7C%20black%20%7C%20mypy%20%7C%20pytest-blue)](#testing--ci)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%20sm__89-76b900)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu124-ee4c2c)](#environment)
[![Code License](https://img.shields.io/badge/Code-Apache%202.0-green)](LICENSE)
[![Venue](https://img.shields.io/badge/Poster-ISB%20Data%20Science%20Summit%202027-purple)](docs/abstract.md)

A reproducible systems-and-privacy research repository investigating **physical KV-cache scrubbing**, **causal suffix repair**, and **residual influence** in multi-tenant LLM inference under data-erasure mandates such as India's DPDP Act. All results below are reported **unrounded and honestly**, including nulls and regimes where causal suffix repair is slower than full recomputation.

---

## Licences (Code & Evaluated Models)

| Component | Licence | Usage Scope |
|-----------|---------|-------------|
| `zrkv` repository code | [Apache License 2.0](LICENSE) | Commercial & research |
| `Qwen/Qwen2.5-1.5B-Instruct` | [Apache License 2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE) | Commercial & research |
| `Qwen/Qwen2.5-3B-Instruct` | [Qwen Research License (`qwen-research`)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) | **Non-commercial research only** |

---

## Abstract

See [docs/abstract.md](docs/abstract.md) for the ISB Data Science Summit 2027 poster abstract (≤ 300 words).

---

## Architecture

```mermaid
flowchart LR
    T["Tenant Text + Synthetic PII"] --> D["PIIDetector (Regex + Luhn/Verhoeff)"]
    D --> M["Custom Qwen2 Forward (FP16 / NF4)<br/>AST-Verified Independent of HF<br/>Post-RoPE Absolute Positions"]
    M --> A["Contiguous KV Arena<br/>[L, 2, S_max, H_kv, D]"]
    A --> P{"Policy: P_none, P0–P4"}
    P -->|P2/P3| K["Fused CUDA scrub_and_compact<br/>(gather → writeback → scrub tail + scratch)"]
    K --> R["Causal Suffix Repair (P3)<br/>(gap-preserving abs position_ids)"]
    K --> S["64-bit FNV-1a Residual Scanner<br/>S_unique = H(pii) \\ H(non_pii)<br/>Separated Byte Surfaces"]
    P -->|P_none/P0/P1| S
    S --> Rep["EvictionReport"]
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
    report.residual_rows,            # 0
    report.pii_slots_nonzero_bytes,  # 0
    report.freed_nonzero_bytes,      # 0 (arena tail + scratch + freed probes)
    report.repair_tokens,
    report.peak_vram_mb,
)
```

---

## Audited Experimental Results (`RTX 4060 Laptop GPU`, `sm_89`, driver `621.47`)

All main runs use **5 fresh seeds `[101, 202, 303, 404, 505]`** (disjoint from probe-calibration dev seed `999` and initial v0.1.0 run `[42, 1337, 2025, 2026, 2027]`).

### Parity, Independence & Kernel Gates
- **Forward-path independence audit ([test_parity_hf.py](tests/test_parity_hf.py)):** AST verifies `qwen2_forward.py` never imports `transformers`; `type(ours) is Qwen2Model` (`not isinstance(ours, PreTrainedModel)`); parameter storage pointers are strictly disjoint. Negative perturbed-weight tests fail both CPU (`> 1e-4`) and GPU (`> 2e-2`) parity gates decisively.
- **HF logits parity (`Qwen/Qwen2.5-1.5B-Instruct` FP16, 3 prompts):** `max_diffs = [0.0, 0.0, 0.0]`, **100%** top-1 agreement.
- **CUDA vs. `_fallback.py` equivalence (`sm_89`):** **13/13** GPU tests byte-for-byte identical, **0 bytes** allocated on `scrub_and_compact` hot path, `verify_zero == 0`.
- **Untuned held-out PII detector ([pii_detector_heldout.json](results/pii_detector_heldout.json), 60 disjoint synthetic cases: 30 format variations + 30 hard negatives):**
  - `regex_luhn` (`check_verhoeff=False`): micro **P = `0.8571`**, **R = `0.8824`**, **F1 = `0.8696`** (9 errors: 4 Aadhaar hard-negative FPs, 1 PAN FP on `HELLO2027X`, 2 Amex 15-digit FNs, 1 lowercase PAN FN, 1 lowercase IFSC FN).
  - `regex_luhn_verhoeff` (`check_verhoeff=True`): micro **P = `0.9677`**, **R = `0.8824`**, **F1 = `0.9231`** (5 errors: Verhoeff eliminates all 4 Aadhaar hard-negative FPs).

### RQ1 & RQ3 — Eviction-Only Latency (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `n=5` seeds, 20 warmup + median of 100)

| Method | L = 512 | L = 1024 | L = 2048 | L = 4096 |
|--------|---------|----------|----------|----------|
| P0: `naive_mask` | 0.051 ms | 0.049 ms | 0.048 ms | 0.045 ms |
| P1: `naive_delete` | 0.407 ms | 0.791 ms | 1.494 ms | 2.878 ms |
| PyTorch-native erase (RQ3) | 0.469 ms | 0.885 ms | 1.711 ms | 3.343 ms |
| **P2: `zrkv_scrub` (1-pass CUDA)** | **0.312 ms** | **0.738 ms** | **1.555 ms** | **3.111 ms** |
| P2: `zrkv_scrub` (3-pass CUDA) | 0.337 ms | 0.891 ms | 2.016 ms | 4.053 ms |
| P3: `zrkv_scrub_repair` (PII @ 50%) | 42.172 ms | 74.084 ms | 147.256 ms | 329.341 ms |

- **TTFT / Decode (`1.5B FP16`, post-eviction prompt):** `51.79 ms` TTFT, `37.46 tok/s` decode.
- **Secondary validation (`Qwen/Qwen2.5-3B-Instruct` NF4 4-bit, `qwen-research`, `L=4096` arena):** `36,864 B/token` (`144.0 MiB` at 4096 tokens), `residual_rows = 0`, `freed_nonzero_bytes = 0`, peak VRAM = **`5,465.90 MiB`**.
- **Kernel throughput & theoretical occupancy ([kernel_throughput_and_occupancy.txt](results/kernel_throughput_and_occupancy.txt)):** **100.0%** theoretical warp occupancy (24 SMs, 6 blocks/SM × 256 threads/block); **378.15 GB/s** at `L=512` (L2-resident), **183.12–184.50 GB/s** at `L=1024–4096` (~72% of 256 GB/s GDDR6 peak). `ncu` hardware counters remain blocked by Windows host policy (`ERR_NVGPUCTRPERM`, output preserved verbatim).

### P3 vs. P4 Speedup by PII Position (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `L=512–4096`, `n=5` seeds)

| Seq Length `L` | PII @ 10% (P3 / P4) | PII @ 50% (P3 / P4) | PII @ 90% (P3 / P4) |
|----------------|---------------------|---------------------|---------------------|
| 512 | `0.96×` (69.05 / 66.49 ms) | `1.61×` (41.44 / 66.70 ms) | `2.34×` (28.47 / 66.46 ms) |
| 1024 | `1.02×` (127.57 / 130.35 ms) | `1.75×` (74.62 / 130.40 ms) | `4.57×` (28.66 / 130.90 ms) |
| 2048 | `0.99×` (266.71 / 263.61 ms) | `1.76×` (150.01 / 264.30 ms) | `8.01×` (32.96 / 263.80 ms) |
| 4096 | **`0.90×`** (630.84 / 565.08 ms) | **`1.68×`** (336.23 / 565.30 ms) | **`10.30×`** (54.91 / 565.40 ms) |

> **Honest null/regression:** At `PII @ 10%`, P3 is break-even or up to **10% slower** than P4 (`0.90×` at `L=4096`) because recomputing a suffix against a prefilled prefix uses the masked SDPA path instead of `is_causal=True, enable_gqa=True`. At `PII @ 50%–90%`, P3 delivers **1.61×–10.30×** speedup.

### RQ2 — Residual Proof, Frozen Canary Extraction, Log-Prob/Rank & Unrounded KL (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `L≈93`, `n=5` seeds)

Probes ([frozen_canary_probes.json](configs/frozen_canary_probes.json), `sha256=a46f7489570a62d6`) were calibrated strictly on `P_none` dev seed `999` (`8/10 = 80.0%`). **`P4_full` vs. `P4_chunked` FP16 noise floor:** `2.388e-5` nats (`95% CI [2.354e-5, 2.436e-5]`).

| Policy | Residual Rows | In-Place PII Bytes | Freed NZ Bytes (Tail+Scr+Probe) | `KL(P4_full ‖ Pol)` | `KL(P4_chk ‖ Pol)` | Canary Extract % | Canary / Control `mean logP` (`Δ`) | Mean Rank (can / ctl) | PPL |
|--------|---------------|--------------------|---------------------------------|---------------------|--------------------|------------------|-------------------------------------|-----------------------|-----|
| `none` (`P_none`) | 1,072.4 | 548,610 | 0 | `1.015e-1` | `1.014e-1` | **98.0%** | `-1.065 / -5.148` (**`+4.083`**) | `7.6 / 47.6` | 11.05 |
| P0: `naive_mask` | 1,072.4 | 548,610 | 0 | `1.971e-2` | `1.973e-2` | 0.0% | `-6.981 / -6.941` (`-0.040`) | `1763.0 / 1833.2` | 10.98 |
| P1: `naive_delete` | 0.0 | 0 | **548,658** (tail) | `1.970e-2` | `1.972e-2` | 0.0% | `-6.982 / -6.940` (`-0.042`) | `1768.4 / 1834.1` | 10.99 |
| P2: `zrkv_scrub` | **0.0** | **0** | **0** | **`1.970e-2`** | `1.972e-2` | 0.0% | `-6.982 / -6.940` (`-0.042`) | `1768.4 / 1834.1` | 10.99 |
| P3: `zrkv_scrub_repair` | **0.0** | **0** | **0** | **`2.388e-5`** | **`0.0`** | 0.0% | `-6.910 / -6.883` (`-0.027`) | `1555.9 / 1601.8` | 11.04 |
| P4: `oracle` | **0.0** | **0** | **0** | `0.0` | `0.0` | 0.0% | `-6.913 / -6.884` (`-0.029`) | `1559.8 / 1602.9` | 11.03 |

> **Honest null on extraction across P0–P4:** All five eviction policies reduce greedy extraction from `98.0%` (`P_none`) to `0.0%` and collapse `Δ logP` from `+4.083` to `≤ −0.027` nats. In this benign-suffix benchmark (no PII paraphrased into the suffix), **the measurable gap between P2 and P3 is residual distributional shift (`KL = 1.970e-2` vs. noise-floor `2.388e-5`, an ~825× gap), not canary extraction.**

### KL by PII Position & Probe Distance (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `L=512`, `n=5` seeds)

- At `dist=0` (clean prefix): P2 and P3 are both `0.0` (floor `6.7e-6–8.5e-6`).
- `pos=10%, dist=32`: P2 = `9.29e-3`, P3 = `6.38e-6` (floor `1.09e-5`).
- `pos=10%, dist=128`: P2 = `7.22e-3`, P3 = `9.75e-6` (floor `1.27e-5`).
- `pos=10%, dist=256`: P2 = `2.58e-3`, P3 = `7.55e-6` (floor `7.61e-6`).
- `pos=50%, dist=32`: P2 = `8.64e-4`, P3 = `9.13e-6` (floor `1.04e-5`).
- `pos=50%, dist=128`: P2 = `6.13e-4`, P3 = `7.93e-6` (floor `1.20e-5`).

### Exact Meaning of `freed_nonzero_bytes = 531,457` (v0.1.0)
In v0.1.0, `verify_zero_kernel` counted non-zero bytes in `arena.kv[:, :, new_len:old_len]` (~19 evicted PII tokens × `28,672 B/token` = `544,768 B`, of which `531,457` bytes ≈ 97.6% were non-zero FP16 bytes). On `P0` (`naive_mask`), which does **not** compact the arena, v0.1.0 conflated retained in-place slots with freed bytes. **v0.2.0 separates `pii_slots_nonzero_bytes` (in-place retained PII in `P_none`/`P0`) from `freed_nonzero_bytes = arena_tail_nonzero_bytes + scratch_nonzero_bytes + probe_nonzero_bytes`**, so `P_none`/`P0` report `freed_nonzero_bytes = 0` and `pii_slots_nonzero_bytes = 548,610`, `P1` reports `freed_nonzero_bytes = 548,658` (un-scrubbed tail), and `P2`/`P3`/`P4` report `0` on every surface.

---

## Poster Figures (`figures/`, 300 dpi PNG + PDF)
- `fig1_latency_overhead.{png,pdf}` — RQ1 & RQ3 eviction latency (`1.5B FP16`, `L=512–4096`, `n=5`)
- `fig2_vram_residual.{png,pdf}` — VRAM residual heatmap (`P0` vs. `P2`) + 6-policy table (`1.5B FP16`, `L≈93`, `n=5`)
- `fig3_repair_curve.{png,pdf}` — KL by PII position & distance (w/ `P4_chunked` floor) + repair curve (`1.5B FP16`, `n=5`)
- `fig4_kernel_throughput_occupancy.{png,pdf}` — Kernel throughput and theoretical occupancy (`1.5B FP16`, `L=512–4096`, `n=5`)
- `fig5_p3_p4_speedup.{png,pdf}` — P3/P4 speedup vs. PII position (`1.5B FP16`, `L=512–4096`, `10%/50%/90%`, `n=5`)

---

## Threat Model & Honest Limitations
- **In scope:** KV-arena rows (K and V across all layers), compaction scratch buffers, and host logs created by `zrkv`.
- **Out of scope:** Forward-pass activation workspaces and intermediate buffers, model weights, OS swap, driver-level memory remanence, and physical hardware attacks.
- **Disclaimer:** Software overwrite is **not** a guaranteed forensic erasure against physical attacks.

See [docs/threat_model.md](docs/threat_model.md), [docs/methodology.md](docs/methodology.md), [docs/reproduce.md](docs/reproduce.md), [docs/ci.md](docs/ci.md), and [SECURITY.md](SECURITY.md).
