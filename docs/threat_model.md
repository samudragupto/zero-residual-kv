# Threat Model — `zero-residual-kv` (`zrkv`)

## Scope

### In Scope
`zrkv` enforces and empirically verifies software-level erasure of PII-associated state across:
1. **KV-arena rows** (`kv` tensor, shape `[L, 2, S_max, H_kv, D]`, both K and V across all transformer layers).
2. **Eviction scratch buffers** (`scratch` tensor, same shape as `kv`), scrubbed inside the same fused `writeback_and_scrub_kernel` launch that compacts surviving rows back to the arena.
3. **Host copies created by `zrkv` code** (token logs store redacted previews and SHA-256 hashes only; raw PII is never logged at INFO level).

### Out of Scope (Declared Limitations)
The following surfaces are explicitly **outside** the guarantee boundary of `zrkv`:
1. **Activation workspaces and intermediate buffers** produced during forward passes (e.g., cuBLAS/SDPA workspaces, hidden states, MLP intermediates).
2. **Model weights** (static parameters, which are assumed free of tenant-specific runtime PII).
3. **OS swap / page files / hibernation images** on the host operating system.
4. **Driver-level or allocator-internal memory remanence** outside tensors managed by `zrkv` (e.g., CUDA driver staging pools, freed third-party allocator pages).
5. **Physical attacks on hardware** (cold-boot attacks, DRAM probing, side-channel power/EM analysis).

> **Mandatory Disclaimer:** Software overwrite is **not** a guaranteed forensic erasure against physical attacks.

## Adversary Capabilities

We consider a **post-eviction tenant or co-located memory reader** who can:
- Inspect raw device memory addresses within the KV arena, the eviction scratch buffer, and previously allocated caching-allocator blocks freed without overwriting (modeled by `forensic_dump_kernel` under P1 `naive_delete`).
- Submit follow-up benign or adversarial extraction probes to the post-eviction KV cache (modeled by the 200 KL probes and 50 greedy canary extraction probes in RQ2).

The adversary **cannot** observe tenant prompts live prior to eviction, tamper with the CUDA kernel binaries, or mount physical hardware attacks.

## Residual Surfaces by Policy

| Policy | Arena PII Rows | Scratch Buffer | Freed Allocator Blocks | Indirect Suffix Influence |
|--------|---------------|----------------|------------------------|---------------------------|
| **P0** `naive_mask` | Retained (masked only) | Unused | N/A | Present |
| **P1** `naive_delete` | Overwritten only where live prefix lands; tail unzeroed | Unused | Retained (no overwrite) | Present |
| **P2** `zrkv_scrub` | **Scrubbed (0 residual)** | **Scrubbed (0 residual)** | None allocated | Present (RQ2 gap!) |
| **P3** `zrkv_scrub_repair` | **Scrubbed (0 residual)** | **Scrubbed (0 residual)** | None allocated | **Closed** (causal suffix recomputed) |
| **P4** `oracle` | **Scrubbed (0 residual)** | **Scrubbed (0 residual)** | None allocated | **None** (gold standard) |

## Alignment with DPDP Principles

Under India's Digital Personal Data Protection (DPDP) Act principles of data minimization and erasure upon withdrawal of consent, `zrkv` addresses two distinct gaps left by standard masking/deletion pipelines:
1. **Storage residue:** physically overwriting evicted KV rows and compaction scratch space so freed VRAM does not retain PII representations.
2. **Causal influence residue:** recomputing non-PII suffix tokens whose K/V vectors attended to PII before eviction, closing the indirect leakage gap quantified by RQ2.
