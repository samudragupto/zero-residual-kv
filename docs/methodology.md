# Methodology & Reproducibility Protocol

## Research Questions (Fixed)

- **RQ1 (Overhead):** What latency does physically scrubbing evicted PII KV rows add, compared with naive masking or naive deletion, across sequence lengths 512 to 4096?
- **RQ2 (Influence / the core gap):** Does physical erasure of PII rows remove the PII's influence on the model? Quantify this residual influence and show whether suffix repair closes it, and at what compute cost.
- **RQ3 (Systems):** Does a fused CUDA scrub-and-compact kernel reduce overhead compared with a PyTorch-native erase (`index_select`, copy, `fill_`, new allocations)?

## Experimental Controls

- **Synthetic data only:** All PII is generated synthetically per run and labelled `SYNTHETIC`. Canary codes follow the random pattern `SYNTH-XXXX-XXXX` seeded per run to prevent memorization artifacts.
- **Zero raw PII logging:** `Session.append_text` logs only SHA-256 digests, token counts, and span metadata at INFO level.
- **Gap-preserving absolute positions:** Keys are stored post-RoPE at their original absolute `position_ids`. Both P3 (`zrkv_scrub_repair`) and P4 (`oracle`) preserve the exact same position IDs so KL divergence isolates residual influence rather than RoPE shifts.
- **Determinism:** Every run seeds `random`, `numpy`, `torch`, and `torch.cuda` across **5 seeds** (`42, 1337, 2025, 2026, 2027`). All JSON result files embed `seed`, `seeds`, `git_sha`, `gpu_name`, `compute_capability`, `driver_version`, `torch_version`, `cuda_version`, and `peak_vram_mb`.

## Models & Memory Budget

- **Development & main benchmark model:** `Qwen/Qwen2.5-1.5B-Instruct` in FP16 (~3.1 GB weights).
- **Secondary validation model:** `Qwen/Qwen2.5-3B-Instruct` in NF4 4-bit via `bitsandbytes` (~2.0 GB weights). Never run 3B in FP16 on 8 GB VRAM.
- **KV bytes/token (Qwen2.5-3B):** 36 layers × 2 KV heads × 128 dim × 2 (K, V) × 2 B = **36,864 B/token** (~144 MiB at 4096 tokens).

## Metrics & Statistical Protocol

1. **Eviction latency (RQ1, RQ3):** `torch.cuda.Event(enable_timing=True)` with **20 warm-up iterations** followed by the **median of 100 timed iterations** per `(seed, seq_len, method)`. Hot path performs zero allocations and zero host-sync prior to recording the stop event.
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
- Theoretical occupancy via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, measured effective DRAM bandwidth vs. RTX 4060 Laptop peak (256 GB/s), and Nsight Compute (`ncu`) CLI output saved in `results/ncu_kernel_profile.txt`.
