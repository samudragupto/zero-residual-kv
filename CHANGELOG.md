# Changelog

All notable changes to `zero-residual-kv` (`zrkv`) are documented in this file.

## [0.1.0] - 2027-01-01
### Added
- Standalone Qwen2 FP16 / NF4 4-bit forward pass and safetensors weight loader (`src/zrkv/engine/`).
- Contiguous FP16 KV-cache arena `[L, 2, S_max, H_kv, D]` with post-RoPE storage and device/host metadata (`src/zrkv/cache/`).
- Fused CUDA scrub-and-compact kernels (`gather_survivors_kernel`, `writeback_and_scrub_kernel`, `verify_zero_kernel`, `hash_rows_kernel`, `forensic_dump_kernel`) built for `sm_89` plus pure-PyTorch `_fallback.py`.
- All five eviction policies: P0 (`naive_mask`), P1 (`naive_delete`), P2 (`zrkv_scrub`), P3 (`zrkv_scrub_repair`), P4 (`oracle`).
- Synthetic Indian/financial PII detector (Aadhaar + Verhoeff, PAN, `+91` mobile, payment cards + Luhn, IFSC, email) and random per-run canary generator.
- 64-bit FNV-1a residual scanner, KL/canary influence metrics, WikiText-2 perplexity, CUDA-event latency timer, and 5-seed bootstrap CI statistics.
- Reproducible RQ1–RQ3 benchmark suite, Nsight Compute occupancy/bandwidth profile, and 300 dpi PNG/PDF poster figure generator.
- GitHub Actions CI, self-hosted GPU validation workflow, release workflow, Dependabot, Dockerfile, and full documentation.
