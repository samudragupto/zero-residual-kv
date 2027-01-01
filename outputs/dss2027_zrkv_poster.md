# DSS 2027 Research Poster — `zero-residual-kv` (`zrkv`)

## Masthead & Metadata

- **Banner:** DATA SCIENCE SUMMIT 2027 • ISB INSTITUTE OF DATA SCIENCE (IIDS), HYDERABAD • 29 JANUARY 2027
- **Title (verbatim from `docs/abstract.md`):** Zero-Residual Inference: CUDA-Accelerated Selective KV-Cache Scrubbing for DPDP-Aligned Multi-Tenant LLMs
- **Authors:** Arrhat Nag, Jaishree S, Chathuriya Ekshitha, Abishek Sunil Saraswathi
- **Affiliation:** Department of Data Science, Dr. M.G.R. Educational And Research Institute
- **Contact:** `arrhatnag1@gmail.com`
- **Repository & License:** `https://github.com/samudragupto/zero-residual-kv` (`Apache-2.0`)

## Key Findings Strip

1. 1-pass CUDA scrub-and-compact costs **+0.233 ms** (+8.1%) over naive deletion at `L=4096`; separate residual scans at `L≈93` show 0 detectable residue on scanned surfaces [1, 2].
2. Scrubbing alone does not restore oracle behaviour (KL **1.970e-2** nats); suffix repair reaches the FP16 noise floor (`2.388e-5` nats).
3. Repair versus full recomputation depends on PII position: `0.90×` at `10%`, **10.30×** at `90%` (`L=4096`).

---

## Column 1 — Problem and Method

### WHY DELETING A PROMPT IS NOT ENOUGH

- **Direct Access:** Retained KV rows remain readable; `P_none` (no-eviction control, not an eviction failure) shows `98.0%` canary extraction [3].
- **Physical Remanence:** Masking (`P0`) retains `548,610` in-place nonzero bytes; deletion (`P1`) leaves `548,658` unzeroed tail bytes.
- **Distributional Divergence:** Physical scrubbing alone (`P2`) removes scanned residue but leaves later K/V states computed with the PII in context (KL `1.970e-2` nats vs. oracle).

### POLICY DEFINITIONS

| Policy | Behaviour (KV-cache serving [4]) |
|--------|----------------------------------|
| `P_none` | No-eviction control; full cache retained. |
| `P0` | `naive_mask`: mask PII; rows stay in VRAM. |
| `P1` | `naive_delete`: slice compaction, no overwrite. |
| `P2` | `zrkv_scrub`: CUDA scrub-and-compact only. |
| `P3` | `zrkv_scrub_repair`: `P2` + suffix recompute. |
| `P4` | `oracle`: full PII-free recomputation. |

### SYSTEM ARCHITECTURE (`zrkv`)

Pre-rendered SVG from `docs/architecture.mmd` using pinned `@mermaid-js/mermaid-cli@11.4.2` (zero runtime CDN). Matches `README.md`. *(Code audit note: in the current implementation, `verify_zero` runs inside `ResidualScanner` rather than inside `scrub_and_compact`.)*

### FORMAL DEFINITIONS

- **Unique PII-Row Hashes (64-bit FNV-1a):** $\mathcal{S}_{\text{unique}} = H(\mathcal{R}_{\text{PII}}) \setminus H(\mathcal{R}_{\text{non-PII}})$
- **Freed-Surface Bytes:** $B_{\text{freed}} = B_{\text{tail}} + B_{\text{scratch}} + B_{\text{probe}}$
- **Causal Suffix Repair & Divergence (RoPE [6]):** Keep $[0, p_0)$; recompute $t \in \mathcal{S}_{\text{surv}} \cap [p_0, L)$ at $\text{pos}(t)$. $\mathcal{L}_{\text{div}}(\pi) = D_{\text{KL}}(P_{\text{oracle,full}}\,\|\,P_{\pi})$, $\epsilon_{\text{FP16}} = 2.388\times 10^{-5}\text{ nats}$.

---

## Column 2 — Results on Erasure and Behaviour

### PHYSICAL SCRUBBING & RESIDUAL SCANNING

- **Figure 1 (`figures/poster/fig2_vram_residual.svg`):** Scanned-cache residuals on seed `101` (Qwen2.5 [5]): `P2` leaves `0` matching PII-row hashes, while `P0` retains `1,062` rows in place.

### SIX-POLICY BENCHMARK TABLE

`Qwen/Qwen2.5-1.5B-Instruct` (FP16) • RTX 4060 `sm_89` (driver `621.47`) • $L \approx 93$ • $n = 5$ seeds `[101, 202, 303, 404, 505]` (5-seed means):

| Policy | Resid. Rows | In-Place B | Freed B | $\mathcal{L}_{\text{div}}(\pi)$ | Extract |
|--------|------------:|-----------:|--------:|----------------------------------:|--------:|
| `P_none` | 1,072.4 | 548,610 | 0 | `1.015e-1` | 98.0% |
| `P0` (mask) | 1,072.4 | 548,610 | 0 | `1.971e-2` | 0.0% |
| `P1` (delete) | 0.0\* | 0 | 548,658 | `1.970e-2` | 0.0% |
| `P2` (scrub) | 0.0 | 0 | 0 | `1.970e-2` | 0.0% |
| **`P3` (repair)** | **0.0** | **0** | **0** | **`2.388e-5`†** | **0.0%** |
| `P4` (oracle) | 0.0 | 0 | 0 | `0.0` (ref) | 0.0% |

- \*`P1` leaked residual hashes in the GPU gate test (`tests/test_residual_scan.py`); residue depends on allocator reuse.
- †Matches $\epsilon_{\text{FP16}} = 2.388\times 10^{-5}$ nats ($95\%$ CI $[2.354\times 10^{-5}, 2.436\times 10^{-5}]$); $D_{\text{KL}}(P_{\text{oracle,chunked}}\,\|\,P_3) = 0.0$. Canary $\Delta\log P$: `+4.083` (`P_none`) to `≤ −0.027` (`P0`–`P4`); WikiText-2 [7] PPL `10.98–11.05`.

### DISTRIBUTIONAL REPAIR ANALYSIS

- **Figure 2 (`figures/poster/fig3_repair_curve.svg`):** Partial repair first increases KL because `P3` scrubs the full suffix before recomputing only a partial prefix, truncating unrecomputed tokens; only full suffix recomputation reaches the noise floor. *(Note: `P2 @ 90%` is omitted from the `L=512` distance-panel legend because fewer than 32 post-PII tokens remain at 90% depth, leaving only `dist = 0`, `KL = 0.0`.)*

---

## Column 3 — Cost, Limits, and Implications

### EVICTION LATENCY OVERHEAD

- **Figure 3 (`figures/poster/fig1_latency_overhead.svg`):** One-pass `P2` takes `3.111 ms` at $L=4096$ (`P1`: `2.878 ms`; PyTorch-native: `3.343 ms`, `1.07×` slower).

### POSITION-DEPENDENT REPAIR SPEEDUP

- **Figure 4 (`figures/poster/fig5_p3_p4_speedup.svg`):** Prefix reuse speeds up `P3` for mid/late PII, crossing below `1×` at `10%` depth due to masked SDPA vs. causal prefill.

| Seq $L$ | `P3/P4` @ 10% | `P3/P4` @ 50% | `P3/P4` @ 90% |
|---------|--------------:|--------------:|--------------:|
| `512` | 0.96× | 1.61× | 2.34× |
| `1024` | 1.02× | 1.75× | 4.57× |
| `2048` | 0.99× | 1.76× | 8.01× |
| **`4096`** | **0.90×** | **1.68×** | **10.30×** |

### LIMITATIONS

- This research prototype evaluates technical mechanisms; it does not establish DPDP Act legal compliance, guaranteed forensic erasure, or production multi-tenant isolation.
- **In scope:** KV-arena K/V, scratch, `P1` probes, `zrkv` host logs. **Out of scope:** activations, weights, OS swap, driver remanence, physical attacks, paraphrased suffixes.
- All eviction policies, including P0 and P1, show 0% greedy extraction in this benign-suffix setup, so extraction does not separate them.
- KL measures divergence from the oracle; it does not show the PII is recoverable.

### IMPLICATIONS

- Combine physical KV-cache scrubbing with causal suffix repair.
- Results suggest routing to repair for mid or late PII and to full recomputation for early PII.
- Check tail and scratch buffers on-device, without hot-path allocations.

### VALIDATION SUMMARY

- **Parity/Kernels:** HF FP16 `max_diff = 0.0`; `13/13` CUDA tests identical; `0` hot-path allocs.
- **Detector/3B NF4 [8]:** $F_1 = 0.9231$ (`n=60`). 3B NF4: `0` rows, `144.0 MiB` arena, `5,465.90 MiB` peak.
- **Occupancy:** Theoretical warp occupancy `100%`, calculated from launch configuration; Nsight Compute counters unavailable (`ERR_NVGPUCTRPERM`).

---

## References (All VERIFIED in `docs/references_verification.md`)

- [1] Wu et al., *I Know What You Asked*, NDSS 2025.
- [2] Sorensen & Khlaaf, *LeftoverLocals*, arXiv:2401.16603, 2024.
- [3] Carlini et al., *The Secret Sharer*, USENIX Security 2019, pp. 267–284.
- [4] Kwon et al., *PagedAttention*, SOSP 2023, arXiv:2309.06180.
- [5] Qwen Team, *Qwen2.5 Technical Report*, arXiv:2412.15115, 2024.
- [6] Su et al., *RoFormer*, arXiv:2104.09864, 2021.
- [7] Merity et al., *Pointer Sentinel Mixture Models*, arXiv:1609.07843, 2016.
- [8] Dettmers et al., *QLoRA*, arXiv:2305.14314, 2023.

## Acknowledgements

We thank Dr. M.G.R. Educational and Research Institute and its Department of Data Science for their support and encouragement. We also acknowledge the developers of PyTorch, Hugging Face Transformers and Qwen2.5, whose open tools and models made this work possible.

---

## Claim-to-Source Audit Log

| Poster Claim / Number | Exact Source File & Field | Exact Raw Value / Note |
|----------------------|---------------------------|------------------------|
| Title | `docs/abstract.md` (`#` heading), `CITATION.cff` (`title`) | Verbatim match |
| Authors, Affiliation, Contact | User-supplied metadata | `Arrhat Nag, Jaishree S, Chathuriya Ekshitha, Abishek Sunil Saraswathi`; `Department of Data Science, Dr. M.G.R. Educational And Research Institute`; `arrhatnag1@gmail.com` |
| Seeds `[101, 202, 303, 404, 505]`, dev seed `999`, SHA-256 `a46f7489570a62d6`, driver `621.47` | `results/bench_end_to_end.json` (`metadata`, `config`) | Exact metadata |
| Heatmap seed `101`: `P0` = `1,062` rows, `P2` = `0` rows | `results/bench_end_to_end.json` (`heatmap_snapshot`), `benchmarks/bench_end_to_end.py` | Recorded on `seed_idx == 0` (`seed = 101`) |
| `P_none`: `1,072.4` rows, `548,610` in-place B, `0` freed B, `KL = 1.015e-1`, `98.0%`, `ΔlogP = +4.083`, PPL `11.05` | `results/bench_end_to_end_summary.csv` (row `none`) | Exact: `1072.4`, `548610.4`, `0.0`, `0.101484`, `0.98`, `+4.082847`, `11.0493` |
| `P0`: `1,072.4` rows, `548,610` in-place B, `0` freed B, `KL = 1.971e-2`, `0.0%`, PPL `10.98` | `results/bench_end_to_end_summary.csv` (row `naive_mask`) | Exact: `1072.4`, `548610.4`, `0.0`, `0.019715`, `0.0`, `10.9842` |
| `P1`: `0.0` rows (e2e; leaks in `test_residual_scan.py`), `0` in-place B, `548,658` freed B, `KL = 1.970e-2`, `0.0%` | `results/bench_end_to_end_summary.csv` (row `naive_delete`) | Exact: `0.0`, `0.0`, `548658.4`, `0.019697`, `0.0` |
| `P2`: `0.0` rows, `0` in-place B, `0` freed B, `KL = 1.970e-2`, `0.0%` | `results/bench_end_to_end_summary.csv` (row `zrkv_scrub`) | Exact: `0.0`, `0.0`, `0.0`, `0.019697`, `0.0` |
| `P3`: `0.0` rows, `0` in-place B, `0` freed B, `KL = 2.388e-5`, `0.0%`, `ΔlogP = -0.027`, PPL `11.04` | `results/bench_end_to_end_summary.csv` (row `zrkv_scrub_repair`) | Exact: `2.388107e-5`, `kl_vs_p4_chunked_mean = 0.0`, `-0.026737`, `11.0370` |
| `P4`: `0.0` rows, `0` in-place B, `0` freed B, `KL = 0.0`, `0.0%` | `results/bench_end_to_end_summary.csv` (row `oracle`) | Reference baseline |
| `P4_chunked` FP16 noise floor `2.388e-5` nats, `95% CI [2.354e-5, 2.436e-5]` | `results/bench_end_to_end.json` (`p4_chunked_noise_floor_kl_mean`, `p4_chunked_noise_floor_kl_ci`) | Exact: `2.388107e-5`, `[2.353636e-5, 2.436231e-5]` |
| Eviction latency `L=4096`: `P1 = 2.878 ms`, `P2 1p = 3.111 ms`, `PyTorch-native = 3.343 ms` (`+0.233 ms`, `+8.1%`, `1.07×`) — excludes `verify_zero` | `results/bench_eviction_summary.csv`, `benchmarks/bench_eviction.py:206` | Exact: `2.877725`, `3.110758`, `3.343350` ms |
| `P3/P4` speedup `L=512..4096` (`10%/50%/90%`): `0.96×/1.61×/2.34×`, `1.02×/1.75×/4.57×`, `0.99×/1.76×/8.01×`, `0.90×/1.68×/10.30×` | `results/bench_position_speedup_summary.csv` | Exact `speedup_mean` |
| HF parity `max_diff = 0.0`; `13/13` CUDA tests; `0` hot-path allocs | `tests/test_parity_hf.py`, `tests/test_kernels_gpu.py`, `README.md` | Verified on RTX 4060 `sm_89` |
| Held-out detector `F1 = 0.9231` w/ Verhoeff (`n=60` synthetic) | `results/pii_detector_heldout.json` (`modes.regex_luhn_verhoeff.micro`) | Exact: `f1 = 0.9231` |
| `Qwen2.5-3B-Instruct` NF4: `0` residual rows, `144.0 MiB` arena, `5,465.90 MiB` peak VRAM | `results/run_summary.json` (`model_3b_nf4_validation`) | Exact values (`qwen-research`) |
| Theoretical warp occupancy `100%` (`ERR_NVGPUCTRPERM`) | `results/kernel_throughput_and_occupancy.txt` | Calculated from launch config; `ncu` blocked |
| QR code (`41×41`, 4-module quiet zone, Level M) | `outputs/assets/repo_qr.svg` (Python `qrcode`) | Encodes `https://github.com/samudragupto/zero-residual-kv` |
