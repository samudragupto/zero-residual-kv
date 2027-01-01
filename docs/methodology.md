# Methodology & Reproducibility Protocol

## Research Questions (Fixed)

- **RQ1 (Overhead):** What latency does physically scrubbing evicted PII KV rows add, compared with naive masking or naive deletion, across sequence lengths 512 to 4096?
- **RQ2 (Influence / the core gap):** Does physical erasure of PII rows remove the PII's influence on the model? Quantify this residual influence and show whether suffix repair closes it, and at what compute cost.
- **RQ3 (Systems):** Does a fused CUDA scrub-and-compact kernel reduce overhead compared with a PyTorch-native erase (`index_select`, copy, `fill_`, new allocations)?

## Experimental Controls

- **Synthetic data only:** All PII is generated synthetically per run and labelled `SYNTHETIC`. Canary codes follow the random pattern `SYNTH-XXXX-XXXX` seeded per run to prevent memorization artifacts.
- **Zero raw PII logging:** `Session.append_text` logs only SHA-256 digests, token counts, and span metadata at INFO level.
- **Gap-preserving absolute positions:** Keys are stored post-RoPE at their original absolute `position_ids`. Both P3 (`zrkv_scrub_repair`) and P4 (`oracle`) preserve the exact same position IDs so KL divergence isolates residual influence rather than RoPE shifts.
- **Determinism:** Every run seeds `random`, `numpy`, `torch`, and `torch.cuda` across **5 seeds** (`[101, 202, 303, 404, 505]`, disjoint from probe-calibration dev seed `999` and earlier v0.1.0 runs). All JSON result files embed `seed`, `seeds`, `git_sha`, `gpu_name`, `compute_capability`, `driver_version`, `torch_version`, `cuda_version`, and `peak_vram_mb`.

## Models, Licences & Memory Budget

- **Development & main benchmark model:** `Qwen/Qwen2.5-1.5B-Instruct` in FP16 (~3.1 GB weights; **Apache-2.0**).
- **Secondary validation model:** `Qwen/Qwen2.5-3B-Instruct` in NF4 4-bit via `bitsandbytes` (~2.0 GB weights; **Qwen Research License / `qwen-research`, non-commercial research only**). Never run 3B in FP16 on 8 GB VRAM.
- **KV bytes/token (Qwen2.5-3B):** 36 layers × 2 KV heads × 128 dim × 2 (K, V) × 2 B = **36,864 B/token** (~144 MiB at 4096 tokens).

## Audit Amendments (v0.2.0)

- **Seeds:** Fresh disjoint seeds `[101, 202, 303, 404, 505]` for all reported tables; dev seed `999` used strictly to calibrate `P_none` ChatML probes (`configs/frozen_canary_probes.json`, `sha256=a46f7489570a62d6`).
- **Separated byte accounting:** `freed_nonzero_bytes` strictly sums `arena_tail_nonzero_bytes + scratch_nonzero_bytes + probe_nonzero_bytes`, separated from `pii_slots_nonzero_bytes` (in-place retained PII slots in `P_none` and `P0`).
- **Noise floor:** `P4_full` vs. `P4_chunked` (same clean tokens & gap positions, split at `p`) establishes the FP16 accumulation floor (`2.388e-5` nats on `L≈93`, `6.7e-6–1.3e-5` on `L=512`).
- **Held-out detector eval:** `tests/data/pii_heldout.json` (60 disjoint synthetic cases: 30 format variations + 30 hard negatives), evaluated strictly without tuning regexes (`results/pii_detector_heldout.json`).
- **Kernel throughput report:** Because `ncu` returned `ERR_NVGPUCTRPERM` on WSL2/Windows even after retry, `results/kernel_throughput_and_occupancy.txt` and `fig4_kernel_throughput_occupancy.{png,pdf}` report measured CUDA-event throughput and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` occupancy honestly (not an Nsight roofline).

## Metrics & Statistical Protocol

1. **Eviction latency (RQ1, RQ3):** `torch.cuda.Event(enable_timing=True)` with **20 warm-up iterations** followed by the **median of 100 timed iterations** per `(seed, seq_len, method)` for `P0`, `P1`, PyTorch-native erase, and `P2` (1-pass/3-pass); full-forward `P3` and `P4` timings use **5 warm-up iterations** followed by the **median of 20 timed iterations** per seed. Hot path performs zero allocations and zero host-sync prior to recording the stop event.
2. **TTFT & decode throughput:** Prefill time-to-first-token (ms) and steady-state greedy decode speed (tokens/s) measured after eviction.
3. **Residual proof:** 64-bit FNV-1a row hashing across `arena.kv`, `arena.scratch`, and freed P1 `forensic_probes` (without calling `torch.cuda.empty_cache()`). Reports `residual_rows` and `freed_nonzero_bytes`.
   - **Shared Layer-0 Value exclusion:** Because Layer-0 Value vectors (which do not undergo RoPE) are deterministic functions of the token embedding alone, generic whitespace/punctuation tokens (e.g., `' '` inside a spaced card number) produce identical 512-byte hashes at benign and PII positions alike. We therefore define the unique PII fingerprint set as `S_unique = H(pii_rows) \ H(non_pii_rows)` to eliminate benign-token collisions without weakening detection of any unique PII K/V row (all Layer-0 post-RoPE K rows and all Layers 1–27 K/V rows remain tracked).
4. **Influence (RQ2):**
   - Mean `D_KL(P_oracle || P_policy)` computed in FP32 over **200 probe prompts**.
   - Greedy canary extraction rate within **32 generated tokens** over **50 extraction probes**.
   - Partial repair-cost curve sweeping recomputed suffix fractions (`0%, 25%, 50%, 75%, 100%`).
5. **Utility:** Perplexity on a held-out WikiText-2 test subset conditioned on the post-eviction KV cache.
6. **Confidence intervals:** Mean and **95% non-parametric bootstrap CI** (2,000 resamples) across the 5 seeds.

## Kernel Verification & Profiling

- Byte-for-byte equality (`torch.equal` on `.view(torch.uint8)`) between compiled `zrkv._C` CUDA kernels (`sm_89`) and pure-PyTorch `_fallback.py`.
- Property-based testing via Hypothesis over random lengths, keep-masks, and 1-pass / 3-pass purges.
- Theoretical occupancy via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, timing-derived effective DRAM bandwidth vs. RTX 4060 Laptop peak (256 GB/s), and Nsight Compute (`ncu`) status (`ERR_NVGPUCTRPERM` on WSL2/Windows) saved in `results/kernel_throughput_and_occupancy.txt`.
