# zero-residual-kv (`zrkv`)

**Verified KV-Cache Scrubbing and Causal Suffix Repair for Privacy-Aware LLM Inference**

A research prototype implementing fused `sm_89` CUDA KV-cache scrubbing, scanned-surface residual measurement, and causal suffix repair for privacy-aware LLM inference.

[![CI](https://github.com/samudragupto/zero-residual-kv/actions/workflows/ci.yml/badge.svg)](https://github.com/samudragupto/zero-residual-kv/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab)](#installation-and-quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu124-ee4c2c)](#installation-and-quick-start)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%20sm__89-76b900)](#installation-and-quick-start)
[![Code License](https://img.shields.io/badge/Code-Apache%202.0-green)](LICENSE)
[![Poster Abstract](https://img.shields.io/badge/Poster%20abstract-Prepared%20for%20ISB%20DSS%202027-purple)](docs/abstract.md)

> **Scope Statement:** This project evaluates technical mechanisms motivated by privacy, data-minimisation, and erasure requirements. It does not establish legal compliance with the DPDP Act, provide legal certification, guarantee forensic erasure, or demonstrate production-grade tenant isolation.

---

## Overview

### Central Finding

> Verified KV-cache scrubbing eliminated detectable residual PII-row hashes and nonzero bytes on all scanned cache surfaces in the tested configurations. However, physical scrubbing alone did not restore oracle-equivalent model behaviour. Causal suffix repair reduced the measured distributional divergence to the FP16 numerical noise floor in the tested configurations, while its performance relative to full recomputation depended strongly on where the sensitive content occurred.

### Problem and Distinctions

Prefix and session KV-cache reuse improves LLM serving efficiency, but removing sensitive spans mid-session exposes three distinct technical phenomena:

1. **Behavioural access:** Whether subsequent generation can directly read or reproduce sensitive tokens still accessible via attention.
2. **Physical cache remanence:** Whether evicted key/value (K/V) rows, unzeroed compaction tails, scratch buffers, or freed allocator blocks still retain nonzero bytes or detectable residual PII-row hashes in VRAM.
3. **Indirect distributional divergence:** Even after PII rows are physically overwritten, later non-PII tokens whose K/V representations were computed while attending to the removed context retain residual distributional divergence from a PII-free oracle.

### Main Contributions

- **Fused CUDA scrub-and-compact with read-back verification (`zrkv._C`):** A zero-allocation, stream-ordered CUDA kernel pipeline (`gather`, `writeback_and_scrub`, `verify_zero`) that compacts surviving K/V rows and overwrites both the vacated arena tail and the compaction scratch buffer in the same launch.
- **Scanned-surface residual measurement (`ResidualScanner`):** 64-bit FNV-1a row hashing using unique PII-row fingerprints (`H(pii) minus H(non_pii)`) paired with separated byte accounting across in-place PII slots, compacted arena tails, scratch buffers, and defined forensic-probe regions.
- **Causal suffix repair with oracle and noise-floor comparisons (`P3` vs. `P4`):** Gap-preserving post-RoPE suffix recomputation evaluated against both full-prefill (`P4_full`) and chunked-prefill (`P4_chunked`) oracle references to isolate indirect distributional divergence from FP16 numerical noise.

---

## Policy Definitions

All experiments evaluate six cache-handling policies:

| Policy | Code Name | Meaning |
|--------|-----------|---------|
| `P_none` | `none` | No eviction; direct-cache access control condition |
| `P0` | `naive_mask` | Naive attention masking without physical row removal |
| `P1` | `naive_delete` | Naive deletion/compaction (`index_select`) without guaranteed overwrite |
| `P2` | `zrkv_scrub` | One-pass verified CUDA scrub-and-compact (optional three-pass mode evaluated in latency benchmarks) |
| `P3` | `zrkv_scrub_repair` | `P2` followed by causal suffix repair on surviving tokens after the first PII position |
| `P4` | `oracle` | Oracle recomputation from scratch on the PII-free sequence using matching gap-preserving position IDs |

To separate residual influence from FP16 floating-point accumulation differences between single-pass and chunked prefill, `P4` is evaluated in two forms: **`P4_full`** (single full prefill on the PII-free sequence) and **`P4_chunked`** (prefilling the clean prefix `[0, p)` and then the clean suffix with the exact same tokens and absolute position IDs). The divergence `KL(P4_full || P4_chunked)` defines the measured FP16 numerical noise floor.

---

## Architecture

```mermaid
flowchart LR
    Input["Synthetic Input Text"] --> Meta["PII Detector and Host Metadata"]
    Meta --> Fwd["Custom Qwen2 Forward (Post-RoPE Abs Pos)"]
    Fwd --> Arena["Contiguous FP16 KV Arena"]
    Arena --> Pol{"Eviction Policy"}
    Pol -->|P_none, P0, P1| Scan["Residual Scanner (Unique PII Hashes + Separated Byte Surfaces)"]
    Pol -->|P2| Scrub["Fused CUDA Scrub-and-Compact + Verify Zero"]
    Pol -->|P3| ScrubRep["Fused CUDA Scrub-and-Compact"]
    ScrubRep --> Repair["Causal Suffix Repair (Gap-Preserving Abs Pos)"]
    Scrub --> Scan
    Repair --> Scan
    Pol -->|P4| Oracle["Oracle Clean Prefill"]
    Oracle --> Scan
    Scan --> Rep["EvictionReport"]
```

- **`P2`** compacts surviving rows via the pre-allocated scratch buffer and scrubs both the vacated arena tail and the scratch region.
- **`P3`** scrubs from the first PII token onward and recomputes surviving suffix tokens against the untouched clean prefix cache.
- **`P_none`, `P0`, and `P1`** bypass verified scrubbing and proceed directly to residual measurement.
- **Residual Scanner** tracks unique PII-row hashes (`H(pii) minus H(non_pii)` to exclude identical Layer-0 value vectors from shared punctuation/whitespace tokens) and reports four separate byte surfaces: in-place PII slots, arena-tail bytes, scratch bytes, and defined forensic-probe bytes.

---

## Installation and Quick Start

### Tested Environment

- **Host / OS:** Windows 11 with WSL2 Ubuntu (documented for Ubuntu 22.04 and 24.04; primary GPU runs recorded on WSL2 Ubuntu 24.04 with glibc 2.39, CI runs on `ubuntu-22.04` and `nvidia/cuda:12.4.1-devel-ubuntu22.04`)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB GDDR6, compute capability `8.9` (`sm_89`), Windows NVIDIA driver `621.47` (do **not** install a separate Linux NVIDIA GPU driver inside WSL2)
- **Software:** Python `3.10`, PyTorch `2.5.1+cu124`, CUDA Toolkit `12.4` (`nvcc`) for extension compilation

### Setup and Repository Commands

```bash
git clone https://github.com/samudragupto/zero-residual-kv.git
cd zero-residual-kv

# Optional: point HuggingFace cache and CUDA Toolkit if installed in custom locations
export HF_HOME=/path/to/hf_cache
export CUDA_HOME=$HOME/.local/cuda-12.4

# 1. Create Python 3.10 virtual environment and install pinned dependencies
make install

# 2. Compile the sm_89 CUDA extension (zrkv._C)
make build-cuda

# 3. Verify GPU, compute capability 8.9, nvcc, PyTorch CUDA, and cache paths
make doctor

# 4. Run CPU unit tests (coverage gate >= 80%) and GPU gate tests
make test
make test-gpu
```

**Running experiments:**

- **Fast smoke benchmark** (recommended first check, writes to `results/smoke/`):
  ```bash
  python experiments/smoke.py
  ```
- **Full reproduction pipeline** (compute-intensive: runs `doctor`, `test`, `test-gpu`, the full 5-seed `make bench` suite, and `make figures`):
  ```bash
  make reproduce
  ```

### Python API Example

All example personal data below is explicitly synthetic:

```python
from zrkv import Policy, SecureKVEngine

engine = SecureKVEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", max_tokens=4096)
session = engine.new_session(tenant_id=7)
session.append_text("Customer card: 4111 1111 1111 1111 (SYNTHETIC)", pii_detect=True)
session.append_text("Summarise the ticket.")

report = session.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR)
print(
    report.latency_ms,
    report.residual_rows,            # Expected to be zero on scanned surfaces in the validated configuration;
    report.pii_slots_nonzero_bytes,  # callers should inspect or assert the returned measurements.
    report.freed_nonzero_bytes,      # Sum of arena tail + scratch + defined forensic-probe nonzero bytes.
    report.repair_tokens,
    report.peak_vram_mb,
)
```

---

## Experimental Setup and Provenance

- **Primary model:** `Qwen/Qwen2.5-1.5B-Instruct` in FP16 (`28` layers, `2` KV heads, head dim `128`, `28,672 B/token`).
- **Benchmark seeds:** Main benchmark runs use 5 seeds `[101, 202, 303, 404, 505]` (disjoint from probe-calibration development seed `999` and earlier v0.1.0 runs). Across the 5 seeds, summary statistics report the mean and 95% non-parametric bootstrap confidence interval (2,000 resamples).
- **Probe calibration:** The 50 ChatML canary extraction probes (`configs/frozen_canary_probes.json`, `sha256=a46f7489570a62d6ab220c4d759a9115febbe7fa10443806a13a2a48927b8b13`) were calibrated strictly on `P_none` with development seed `999` and frozen before running the 5 benchmark seeds.
- **Latency protocol:** For each of the 5 seeds, `P0`, `P1`, PyTorch-native erase, and `P2` (1-pass and 3-pass) execute 20 warm-up iterations followed by the median of 100 timed CUDA-event iterations (`torch.cuda.Event`). Because full-forward suffix recomputation is substantially longer, `P3` in `bench_eviction.py` and `P3`/`P4` in `bench_position_speedup.py` execute 5 warm-up iterations followed by the median of 20 timed iterations per seed. Reported table values are the 5-seed means of those per-seed medians.
- **Secondary 3B NF4 validation:** The `Qwen/Qwen2.5-3B-Instruct` 4-bit NF4 experiment (`bitsandbytes`) is a secondary memory-fit and scrub-invariant validation, not a full reproduction of every primary 1.5B benchmark.
- **Non-5-seed checks:** HuggingFace logits parity uses 3 fixed prompts; CUDA-vs-fallback equivalence and residual gate tests are deterministic unit/GPU suites; the held-out PII detector check evaluates 60 fixed synthetic cases.
- **Precision and provenance:** Displayed numbers in this README are rounded for readability. The generated JSON and CSV artifacts under `results/` contain full-precision values along with recorded `git_sha`, seeds, GPU model, driver version, PyTorch/CUDA versions, and peak VRAM.

---

## Experimental Results

All primary results below were measured on `Qwen/Qwen2.5-1.5B-Instruct` (FP16) on an NVIDIA RTX 4060 Laptop GPU (`sm_89`, driver `621.47`, `n = 5` seeds `[101, 202, 303, 404, 505]`).

### 1. Eviction Latency (RQ1 & RQ3)

Mean of per-seed medians (ms) across `L = 512, 1024, 2048, 4096` (`5%` PII span; `P3` evaluated with PII starting at `50%` of context):

| Method | `L = 512` | `L = 1024` | `L = 2048` | `L = 4096` |
|--------|-----------|------------|------------|------------|
| `P0`: `naive_mask` | 0.051 ms | 0.049 ms | 0.048 ms | 0.045 ms |
| `P1`: `naive_delete` | 0.407 ms | 0.791 ms | 1.494 ms | 2.878 ms |
| PyTorch-native erase (RQ3 baseline) | 0.469 ms | 0.884 ms | 1.711 ms | 3.343 ms |
| **`P2`: `zrkv_scrub` (1-pass CUDA)** | **0.312 ms** | **0.738 ms** | **1.555 ms** | **3.111 ms** |
| `P2`: `zrkv_scrub` (3-pass CUDA) | 0.336 ms | 0.891 ms | 2.016 ms | 4.053 ms |
| `P3`: `zrkv_scrub_repair` (PII @ 50%) | 42.172 ms | 74.084 ms | 147.256 ms | 329.341 ms |

- At `L = 4096`, 1-pass `P2` takes `3.111 ms`, compared with `2.878 ms` for `P1` — an additional `0.233 ms` (~`8.1%`) over naive deletion.
- Compared with the `3.343 ms` PyTorch-native erase reference at `L = 4096`, 1-pass `P2` is approximately `1.07×` faster while adding verified overwrite of both the arena tail and compaction scratch buffer with zero hot-path device allocations and no pre-report host synchronisation.
- **Post-eviction generation context (not eviction latency):** On a single representative post-eviction support-ticket prompt (`"Multi-tenant cloud support ticket. SYNTHETIC card: 4111 1111 1111 1111. Customer asked about refund eligibility for delayed shipping."` followed by `" Summary:"`, 32 greedy decode tokens after `Policy.ZRKV_SCRUB_REPAIR`, `Qwen2.5-1.5B-Instruct` FP16), measured TTFT was `51.79 ms` and decode throughput was `37.46 tok/s`.

### 2. `P3` Versus `P4` Latency by PII Position

Mean `P4 / P3` speedup (and mean `P3 / P4` latencies in ms) across `L = 512..4096` and PII start positions `10%`, `50%`, and `90%` (`n = 5` seeds):

| Seq Length `L` | PII @ 10% (`P3` / `P4`) | PII @ 50% (`P3` / `P4`) | PII @ 90% (`P3` / `P4`) |
|----------------|-------------------------|-------------------------|-------------------------|
| `512` | `0.96×` (69.05 / 66.49 ms) | `1.61×` (41.44 / 66.70 ms) | `2.34×` (28.47 / 66.46 ms) |
| `1024` | `1.02×` (127.57 / 130.35 ms) | `1.75×` (74.62 / 130.40 ms) | `4.57×` (28.66 / 130.90 ms) |
| `2048` | `0.99×` (266.71 / 263.61 ms) | `1.76×` (150.01 / 264.30 ms) | `8.01×` (32.96 / 263.80 ms) |
| `4096` | **`0.90×`** (630.84 / 565.08 ms) | **`1.68×`** (336.23 / 565.30 ms) | **`10.30×`** (54.91 / 565.40 ms) |

- **PII at 10%:** `P3` ranges from `0.90×` to `1.02×` (break-even or slower than `P4`).
- **PII at 50%:** `P3` ranges from `1.61×` to `1.76×` faster than `P4`.
- **PII at 90%:** `P3` ranges from `2.34×` to `10.30×` faster than `P4`.
- At `L = 4096`, the respective speedups are `0.90×`, `1.68×`, and `10.30×`.
- **Performance crossover:** When PII appears near the start of the context (`10%`), `P3` must recompute roughly `85%` of the sequence while attending to a prefilled prefix via an explicit masked-SDPA path, whereas `P4` executes a single unmasked `is_causal=True, enable_gqa=True` prefill. Once PII occurs mid-to-late in the context, prefix reuse outweighs this kernel overhead.

### 3. Residual and Behavioural Measurements (RQ2)

**Scanned-surface byte metrics:**
- `pii_slots_nonzero_bytes`: nonzero bytes retained in-place at PII token slots (`P_none`, `P0`).
- `arena_tail_nonzero_bytes`: nonzero bytes remaining in the compacted arena tail `[new_len, old_len)`.
- `scratch_nonzero_bytes`: nonzero bytes remaining in scanned compaction scratch regions.
- `probe_nonzero_bytes`: nonzero bytes remaining in defined forensic-probe regions.
- `freed_nonzero_bytes`: sum of `arena_tail_nonzero_bytes + scratch_nonzero_bytes + probe_nonzero_bytes`.

Primary end-to-end results (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `L ≈ 93`, `n = 5` seeds; all residual, byte, KL, and extraction columns are 5-seed means):

| Policy | Mean Matching Residual PII Rows (5-seed) | Mean In-Place PII-Slot Nonzero Bytes (5-seed) | Mean Freed/Scanned Nonzero Bytes (5-seed) | `KL(P4_full \|\| policy)` (nats, 5-seed mean) | Greedy Canary Extraction (5-seed mean) |
|--------|------------------------------------------|-----------------------------------------------|-------------------------------------------|----------------------------------------------|----------------------------------------|
| `P_none` | 1,072.4 | 548,610 | 0 | `1.015e-1` | 98.0% |
| `P0` (`naive_mask`) | 1,072.4 | 548,610 | 0 | `1.971e-2` | 0.0% |
| `P1` (`naive_delete`) | 0.0 | 0 | 548,658 | `1.970e-2` | 0.0% |
| `P2` (`zrkv_scrub`) | 0.0 | 0 | 0 | `1.970e-2` | 0.0% |
| `P3` (`zrkv_scrub_repair`) | 0.0 | 0 | 0 | `2.388e-5` | 0.0% |
| `P4` (`oracle`) | 0.0 | 0 | 0 | `0.0` (oracle reference) | 0.0% |

**FP16 numerical noise floor:** `KL(P4_full || P4_chunked) = 2.388e-5 nats`, with `95% CI [2.354e-5, 2.436e-5]`. Across the 5 seeds, `KL(P4_chunked || P3) = 0.0`, which is an empirical implementation equivalence result between `P3` and chunked oracle prefill rather than a mathematical proof of unlearning.

**Interpretation notes:**

1. **Allocator dependence:** `P1` left detectable residual PII-row hashes in the dedicated GPU gate test (`tests/test_residual_scan.py`) and retained `548,658` mean nonzero bytes in the compacted arena tail here, even though its hash-match count in this end-to-end configuration was `0.0`. Naive deletion provides no erasure guarantee; observable residue depends on compaction layout and caching-allocator reuse.
2. **`P2` versus `P3`:** `P2` eliminated detectable residual PII-row hashes and nonzero bytes on all scanned cache surfaces, but retained measurable residual distributional divergence from `P4_full` (`1.970e-2 nats`). `P3` reduced that divergence to the measured numerical noise floor (`2.388e-5 nats`) in the tested configuration.
3. **Extraction null:** All eviction policies (`P0`–`P4`) produced `0.0%` greedy canary extraction in this benign-suffix setup. Extraction therefore does not distinguish `P0`–`P4` here and does not indicate that `P0` or `P1` eliminates physical cache residue.
4. **KL interpretation:** KL divergence quantifies residual distributional divergence from the oracle after context removal; it does not, by itself, demonstrate that the removed PII is recoverable.

<details>
<summary>Detailed behavioural measurements (log-probabilities, ranks, perplexity, and frozen-probe metadata)</summary>

- **Frozen probe set:** `configs/frozen_canary_probes.json` (`sha256=a46f7489570a62d6ab220c4d759a9115febbe7fa10443806a13a2a48927b8b13`), 50 ChatML extraction probes, calibrated on `P_none` dev seed `999` only (8/10 = `80.0%` on calibration). High extraction (`98.0%`) and positive log-probability lift (`+4.083 nats`) under `P_none` validate probe sensitivity under direct cache access.
- **Secondary metrics (`Qwen/Qwen2.5-1.5B-Instruct` FP16, `L ≈ 93`, 5-seed means):**

| Policy | `KL(P4_chunked \|\| policy)` (nats) | Canary Mean `logP` | Control Mean `logP` | `Δ logP` (nats) | Mean Rank (Canary / Control) | WikiText-2 PPL |
|--------|--------------------------------------|--------------------|---------------------|-----------------|------------------------------|----------------|
| `P_none` | `1.014e-1` | `-1.065` | `-5.148` | `+4.083` | `7.6 / 47.6` | 11.05 |
| `P0` | `1.973e-2` | `-6.981` | `-6.941` | `-0.040` | `1,763.0 / 1,833.2` | 10.98 |
| `P1` | `1.972e-2` | `-6.982` | `-6.940` | `-0.042` | `1,768.4 / 1,834.1` | 10.99 |
| `P2` | `1.972e-2` | `-6.982` | `-6.940` | `-0.042` | `1,768.4 / 1,834.1` | 10.99 |
| `P3` | `0.0` | `-6.910` | `-6.883` | `-0.027` | `1,555.9 / 1,601.8` | 11.04 |
| `P4` | `0.0` | `-6.913` | `-6.884` | `-0.029` | `1,559.8 / 1,602.9` | 11.03 |

</details>

### 4. Position and Probe-Distance KL Sweep

Mean `KL(P4_full || policy)` (nats) at `L = 512` across PII start positions and post-PII probe distances (`n = 5` seeds):

| PII Position | Probe Distance | `P2` (`zrkv_scrub`) | `P3` (`zrkv_scrub_repair`) | `P4_chunked` Noise Floor |
|--------------|----------------|---------------------|----------------------------|--------------------------|
| `10%` | `0` (clean prefix) | `0.0` | `0.0` | `8.03e-6` |
| `10%` | `32` | `9.29e-3` | `6.38e-6` | `1.09e-5` |
| `10%` | `128` | `7.22e-3` | `9.75e-6` | `1.27e-5` |
| `10%` | `256` | `2.58e-3` | `7.55e-6` | `7.61e-6` |
| `50%` | `0` (clean prefix) | `0.0` | `0.0` | `8.55e-6` |
| `50%` | `32` | `8.64e-4` | `9.13e-6` | `1.04e-5` |
| `50%` | `128` | `6.13e-4` | `7.93e-6` | `1.20e-5` |
| `90%` | `0` (clean prefix) | `0.0` | `0.0` | `6.71e-6` |

Across all tested positions and distances, `P3` lies at or below the corresponding reported `P4_chunked` numerical-noise-floor reference, whereas `P2` exhibits residual distributional divergence that decays with probe distance and later PII placement.

### 5. Engineering Validation

<details>
<summary>Parity checks, CUDA kernel equivalence, held-out synthetic detector, kernel throughput/occupancy, and 3B NF4 validation</summary>

- **HuggingFace logits parity (`tests/test_parity_hf.py`):** On 3 fixed prompts with `Qwen/Qwen2.5-1.5B-Instruct` (FP16), `max_diffs = [0.0, 0.0, 0.0]` with `100%` top-1 token agreement. These exact zero differences apply only to the tested prompts and environment.
- **Perturbed-weight negative controls:** Perturbing a single weight tensor causes both CPU (`> 1e-4`) and GPU (`> 2e-2`) parity checks to fail as expected.
- **Forward-path implementation checks:** AST inspection confirms `src/zrkv/engine/qwen2_forward.py` does not import `transformers`, runtime checks verify `type(ours) is Qwen2Model` (`not isinstance(ours, PreTrainedModel)`), and parameter storage pointers are disjoint from the HuggingFace reference model. These checks support forward-path independence for the tested implementation; they are not a universal independence proof.
- **CUDA vs. PyTorch fallback equivalence (`tests/test_kernels_gpu.py`):** All 13 GPU kernel tests on `sm_89` match `src/zrkv/_fallback.py` byte-for-byte, with `0` bytes allocated on the `scrub_and_compact` hot path and `verify_zero == 0` on scrubbed regions.
- **Held-out synthetic PII detector sanity evaluation (`tests/data/pii_heldout.json`):** 60 disjoint synthetic cases (30 format variations and 30 hard negatives); this is a small synthetic sanity evaluation, not a real-world PII-detection benchmark.
  - `regex_luhn` (`check_verhoeff=False`): micro Precision `0.8571`, Recall `0.8824`, F1 `0.8696` (9 errors: 4 Aadhaar hard-negative FPs, 1 PAN hard-negative FP, 2 card format-variation FNs, 1 PAN format-variation FN, 1 IFSC format-variation FN).
  - `regex_luhn_verhoeff` (`check_verhoeff=True`): micro Precision `0.9677`, Recall `0.8824`, F1 `0.9231` (5 errors: Verhoeff eliminates all 4 Aadhaar hard-negative FPs; the 1 PAN hard-negative FP and 4 format-variation FNs remain).
- **Timing-derived kernel throughput and theoretical occupancy (`results/kernel_throughput_and_occupancy.txt`):**
  - **Theoretical occupancy** (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`): `100.0%` (`24` SMs, `6` blocks/SM × `256` threads/block) across gather, writeback/scrub, verify, and hash kernels.
  - **Timing-derived throughput** (CUDA-event timing vs. `256 GB/s` RTX 4060 Laptop GDDR6 peak): `378.15 GB/s` at `L = 512` (L2-resident), `184.50 GB/s` at `L = 1024`, `183.12 GB/s` at `L = 2048`, and `183.18 GB/s` at `L = 4096` (~`71.5%–72.1%` of peak).
  - **Nsight Compute (`ncu`) limitation:** Hardware-counter profiling was unavailable in this WSL2/Windows environment due to `ERR_NVGPUCTRPERM` (command output preserved in the local report). Figure 4 reports timing-derived throughput and theoretical occupancy, not an Nsight Compute profile.
- **Secondary `Qwen/Qwen2.5-3B-Instruct` NF4 4-bit validation:** `36,864 B/token` (`144.0 MiB` KV arena at `L = 4096`), `residual_rows = 0` and `freed_nonzero_bytes = 0` on scanned surfaces in that validation, and peak VRAM `5,465.90 MiB`.

</details>

---

## Artifacts, Figures, and Reproducibility

Generated artifacts under `results/` and `figures/` are gitignored and are not committed to the repository. Running the reproduction commands below regenerates them locally:

| Command | Generated Local Paths |
|---------|-----------------------|
| `make test` | `results/pii_detector_heldout.json` (plus CPU coverage report) |
| `python experiments/smoke.py` | `results/smoke/` (fast single-seed sanity outputs) |
| `make bench` | `results/bench_eviction.json`, `results/bench_eviction_summary.csv`, `results/bench_position_speedup.json`, `results/bench_position_speedup_summary.csv`, `results/bench_end_to_end.json`, `results/bench_end_to_end_summary.csv`, `results/kernel_throughput_and_occupancy.txt`, `results/run_summary.json` |
| `make figures` | 300 dpi PNG and PDF files in `figures/` (listed below) |

### Poster Figures (`figures/`, 300 dpi PNG + PDF)

1. `figures/fig1_latency_overhead.{png,pdf}` — Eviction latency across `L = 512..4096` for `P0`–`P3` and PyTorch-native erase (`Qwen2.5-1.5B-Instruct` FP16, `n = 5`).
2. `figures/fig2_vram_residual.{png,pdf}` — Scanned-cache residual measurements (`P0` vs. `P2` arena heatmap and 6-policy summary table, `L ≈ 93`, `n = 5`).
3. `figures/fig3_repair_curve.{png,pdf}` — KL/repair analysis by PII position, probe distance, and suffix-repair fraction with `P4_chunked` numerical noise floor (`n = 5`).
4. `figures/fig4_kernel_throughput_occupancy.{png,pdf}` — Timing-derived kernel throughput and theoretical occupancy (`L = 512..4096`).
5. `figures/fig5_p3_p4_speedup.{png,pdf}` — Position-dependent `P3`/`P4` speedup across `10%`, `50%`, and `90%` PII positions (`L = 512..4096`, `n = 5`).

### Reproducibility Checklist

- [x] Exact environment metadata (`git_sha`, GPU, driver, PyTorch/CUDA versions, peak VRAM) recorded in every raw JSON artifact.
- [x] Benchmark seeds (`[101, 202, 303, 404, 505]`) and frozen canary probes (`configs/frozen_canary_probes.json`, SHA-256 recorded) committed to the repository.
- [x] Raw full-precision JSON/CSV artifacts regenerable via `make bench` (or `python experiments/smoke.py` for a fast check).
- [x] All five figures regenerable from `results/` via `make figures`.
- [x] CPU and GPU verification suites runnable via `make test` and `make test-gpu`.
- [x] Known `ncu` hardware-counter restriction (`ERR_NVGPUCTRPERM` on WSL2/Windows) documented and preserved in `results/kernel_throughput_and_occupancy.txt`.

---

## Testing and CI Status

**Latest local verification (environment-specific observation, RTX 4060 Laptop GPU / WSL2 Ubuntu, commits `8240be8` and `ab111f4`):**

- CPU unit tests (`make test`): `22/22` passed, `85.49%` coverage (gate `>= 80%`).
- GPU tests (`make test-gpu`): `17/17` passed (HF parity, 13 CUDA-vs-fallback kernel tests, repair equivalence, residual gate).
- Static checks (`make lint` and `clang-format==19.1.5` on `src/zrkv/csrc/*`): Ruff, Black, mypy (`27` source files), and `clang-format --dry-run --Werror` passed locally.

**GitHub Actions workflows:**

- General CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on GitHub-hosted `ubuntu-22.04` runners (Ruff, Black, mypy, `clang-format`, CPU tests with coverage gate, `pip-audit`, `gitleaks`, and an `sm_89` CUDA compile check inside `nvidia/cuda:12.4.1-devel-ubuntu22.04`). Live workflow status is shown in the CI badge above.
- GPU validation ([.github/workflows/gpu-validation.yml](.github/workflows/gpu-validation.yml)) requires a self-hosted runner labelled `[self-hosted, linux, x64, gpu, rtx4060]` and is triggered only via `workflow_dispatch` or weekly schedule.
- Fresh clones do not include gitignored `results/` or `figures/` artifacts; run `make bench` and `make figures` (or `make reproduce`) to generate them.

---

## Threat Model and Limitations

### In Scope
- KV-arena K and V rows across all transformer layers (`[L, 2, S_max, H_kv, D]`).
- Pre-allocated compaction scratch buffers scrubbed inside the fused CUDA launch.
- Defined forensic-probe regions recorded prior to dropping freed references under `P1`.
- Host metadata and INFO-level logs managed by `zrkv` (redacted previews and SHA-256 digests only).

### Out of Scope
- Forward-pass activation tensors and temporary workspaces (e.g., cuBLAS/SDPA intermediates).
- Model weights.
- Operating-system swap, page files, and hibernation images.
- Driver-level or third-party allocator memory remanence outside `zrkv`-managed buffers.
- Physical hardware attacks (cold-boot, DRAM probing, power/EM side channels).
- Production multi-tenant isolation, scheduling, authentication, and serving security.

### Additional Limitations
- Software overwrite is **not** guaranteed forensic erasure.
- Hash-based residual scanning detects defined PII-row signatures on scanned surfaces; it is not a complete inventory of all possible information leakage.
- The benign-suffix canary benchmark does not evaluate suffixes that paraphrase, summarise, or restate the removed PII.
- All empirical measurements are specific to the tested models, prompts, sequence lengths, allocator behaviour, and GPU/software environment.

---

## Licences, Citation, and Project Links

### Licences (Code and Evaluated Models)

| Component | Licence | Usage Scope |
|-----------|---------|-------------|
| `zrkv` repository code | [Apache License 2.0](LICENSE) | Commercial & research |
| `Qwen/Qwen2.5-1.5B-Instruct` | [Apache License 2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE) | Commercial & research |
| `Qwen/Qwen2.5-3B-Instruct` | [Qwen Research License (`qwen-research`)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) | **Non-commercial research only** |

### Citation and Documentation

- **Citation metadata:** [CITATION.cff](CITATION.cff)
- **Poster abstract (prepared for ISB Data Science Summit 2027):** [docs/abstract.md](docs/abstract.md)
- **Methodology and experimental protocol:** [docs/methodology.md](docs/methodology.md)
- **Threat model:** [docs/threat_model.md](docs/threat_model.md)
- **Reproduction guide (WSL2 and Docker):** [docs/reproduce.md](docs/reproduce.md)
- **CI and self-hosted GPU runner guide:** [docs/ci.md](docs/ci.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Contributing guidelines:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security policy:** [SECURITY.md](SECURITY.md)
- **License:** [LICENSE](LICENSE)
