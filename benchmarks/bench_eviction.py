"""RQ1 & RQ3 eviction latency benchmark across sequence lengths 512..4096.

Compares:
- P0: naive_mask (attention mask flip only)
- P1: naive_delete (index_select compaction, no overwrite)
- PyTorch-native erase (index_select + copy + fill_ + new allocations) — RQ3 baseline
- P2: zrkv_scrub 1-pass (fused CUDA scrub-and-compact, zero alloc/sync)
- P2: zrkv_scrub 3-pass (0x00, 0xFF, 0x00)
- P3: zrkv_scrub_repair (total scrub + causal suffix recomputation)
Also reports TTFT and decode tokens/sec plus peak VRAM.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from zrkv import _ops
from zrkv.cache.kv_arena import KVArena
from zrkv.engine.session import SecureKVEngine
from zrkv.metrics.latency import benchmark_cuda_fn, measure_ttft_and_decode
from zrkv.metrics.stats import bootstrap_ci, collect_run_metadata, set_all_seeds
from zrkv.policies import Policy


def _pytorch_native_erase(
    arena: KVArena,
    keep_mask: torch.Tensor,
    old_len: int,
    new_len: int,
) -> None:
    """RQ3 baseline: PyTorch-native erase with index_select, copy, fill_, and new allocations."""
    keep_idx = torch.nonzero(keep_mask != 0, as_tuple=False).squeeze(-1)
    compacted = torch.index_select(arena.kv[:, :, :old_len], 2, keep_idx)
    arena.kv[:, :, :new_len].copy_(compacted)
    if new_len < old_len:
        arena.kv[:, :, new_len:old_len].fill_(0)
    arena.scratch[:, :, :old_len].fill_(0)
    del compacted
    del keep_idx


def _measure_kernel_bandwidth(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    pii_fraction: float,
    warmup: int,
    iters: int,
    device: str,
) -> dict[str, float]:
    """Measure effective memory traffic & bandwidth (GB/s) for `scrub_and_compact`."""
    arena = KVArena(num_layers, num_kv_heads, head_dim, seq_len, device=device, dtype=torch.float16)
    arena.kv.normal_()
    arena.scratch.normal_()
    n_pii = max(1, int(seq_len * pii_fraction))
    new_len = seq_len - n_pii
    keep_mask = torch.ones(seq_len, dtype=torch.uint8, device=device)
    keep_mask[seq_len // 2 : seq_len // 2 + n_pii] = 0

    def _run(a: KVArena = arena, km: torch.Tensor = keep_mask, nl: int = new_len) -> None:
        _ops.scrub_and_compact(a.kv, a.scratch, km, nl, 1)

    stats = benchmark_cuda_fn(_run, warmup=warmup, iters=iters, device=device)
    # Approximate bytes moved by gather (read new_len, write new_len) +
    # writeback (read new_len, write new_len) + scrub tail + scrub scratch (write old_len).
    plane_bytes = num_layers * 2 * num_kv_heads * head_dim * 2
    total_bytes = plane_bytes * (4 * new_len + (seq_len - new_len) + seq_len)
    sec = stats["median_ms"] / 1000.0
    bw_gbs = (total_bytes / 1e9) / sec if sec > 0 else 0.0
    # RTX 4060 Laptop GDDR6 theoretical peak ~256 GB/s.
    peak_gbs = 256.0
    del arena
    return {
        "seq_len": float(seq_len),
        "new_len": float(new_len),
        "median_ms": stats["median_ms"],
        "iqr_ms": stats["iqr_ms"],
        "total_mb": total_bytes / 1e6,
        "effective_bw_gbs": bw_gbs,
        "pct_of_peak_256gbs": 100.0 * bw_gbs / peak_gbs,
        "arithmetic_intensity_flops_per_byte": 0.0,  # Pure memory-bound kernel
    }


def run_eviction_benchmark(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds: list[int] = list(config["seeds"])
    seq_lengths: list[int] = list(config["seq_lengths"])
    pii_fraction = float(config.get("pii_fraction", 0.05))
    warmup = int(config.get("warmup_runs", 20))
    iters = int(config.get("measure_runs", 100))

    model_id = str(config["model_id"])
    load_in_4bit = bool(config.get("load_in_4bit", False))
    max_tokens = max(seq_lengths) + 128

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    engine = SecureKVEngine.from_pretrained(
        model_id,
        max_tokens=max_tokens,
        device=device,
        dtype=torch.float16,
        load_in_4bit=load_in_4bit,
    )
    cfg = engine.model.config
    num_layers = cfg.num_hidden_layers
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads)

    raw_records: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"[bench_eviction] Seed {seed}...", flush=True)
        set_all_seeds(seed)
        for seq_len in seq_lengths:
            n_pii = max(1, int(seq_len * pii_fraction))
            pii_start = seq_len // 2
            pii_end = pii_start + n_pii
            new_len = seq_len - n_pii

            # Prepare realistic KV contents once per (seed, seq_len).
            arena = engine.arena
            arena.reset(scrub=True)
            arena.kv[:, :, :seq_len].normal_(mean=0.0, std=0.1)
            arena.scratch[:, :, :seq_len].normal_(mean=0.0, std=0.1)
            arena.seq_len = seq_len
            arena.next_abs_pos = seq_len
            flags = torch.zeros(seq_len, dtype=torch.uint8, device=device)
            flags[pii_start:pii_end] = 1
            pos = torch.arange(seq_len, dtype=torch.int32, device=device)
            arena.metadata.write_range(0, seq_len, 1, 1, pos, flags)
            keep_mask = arena.metadata.keep_mask_buf[:seq_len]
            torch.eq(flags, 0, out=keep_mask)

            # 1. P0: naive_mask
            def _p0() -> None:
                arena.metadata.live[:seq_len].copy_((flags == 0).to(arena.metadata.live.dtype))

            s_p0 = benchmark_cuda_fn(_p0, warmup=warmup, iters=iters, device=device)
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "naive_mask",
                    "median_ms": s_p0["median_ms"],
                    "p95_ms": s_p0["p95_ms"],
                    "iqr_ms": s_p0["iqr_ms"],
                    "peak_vram_mb": s_p0["peak_vram_mb"],
                }
            )

            # 2. P1: naive_delete (no overwrite, index_select + copy)
            def _p1() -> None:
                k_idx = torch.nonzero(flags == 0, as_tuple=False).squeeze(-1)
                comp = torch.index_select(arena.kv[:, :, :seq_len], 2, k_idx)
                arena.kv[:, :, :new_len].copy_(comp)
                del comp

            s_p1 = benchmark_cuda_fn(_p1, warmup=warmup, iters=iters, device=device)
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "naive_delete",
                    "median_ms": s_p1["median_ms"],
                    "p95_ms": s_p1["p95_ms"],
                    "iqr_ms": s_p1["iqr_ms"],
                    "peak_vram_mb": s_p1["peak_vram_mb"],
                }
            )

            # 3. RQ3 baseline: PyTorch-native erase (index_select + copy + fill_ + allocs)
            def _pt_erase() -> None:
                _pytorch_native_erase(arena, keep_mask, seq_len, new_len)

            s_pt = benchmark_cuda_fn(_pt_erase, warmup=warmup, iters=iters, device=device)
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "pytorch_native_erase",
                    "median_ms": s_pt["median_ms"],
                    "p95_ms": s_pt["p95_ms"],
                    "iqr_ms": s_pt["iqr_ms"],
                    "peak_vram_mb": s_pt["peak_vram_mb"],
                }
            )

            # 4. P2: zrkv_scrub (1-pass fused CUDA kernel, zero alloc/sync)
            def _p2_1p() -> None:
                _ops.scrub_and_compact(arena.kv, arena.scratch, keep_mask, new_len, 1)

            s_p2 = benchmark_cuda_fn(_p2_1p, warmup=warmup, iters=iters, device=device)
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "zrkv_scrub_1pass",
                    "median_ms": s_p2["median_ms"],
                    "p95_ms": s_p2["p95_ms"],
                    "iqr_ms": s_p2["iqr_ms"],
                    "peak_vram_mb": s_p2["peak_vram_mb"],
                }
            )

            # 5. P2: zrkv_scrub (3-pass: 0x00, 0xFF, 0x00)
            def _p2_3p() -> None:
                _ops.scrub_and_compact(arena.kv, arena.scratch, keep_mask, new_len, 3)

            s_p2_3 = benchmark_cuda_fn(_p2_3p, warmup=warmup, iters=iters, device=device)
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "zrkv_scrub_3pass",
                    "median_ms": s_p2_3["median_ms"],
                    "p95_ms": s_p2_3["p95_ms"],
                    "iqr_ms": s_p2_3["iqr_ms"],
                    "peak_vram_mb": s_p2_3["peak_vram_mb"],
                }
            )

            # 6. P3: zrkv_scrub_repair (scrub [p, old_len) + causal suffix recomputation)
            # Recompute suffix tokens starting at pii_start (with PII removed).
            suffix_len = seq_len - pii_end
            suffix_ids = torch.randint(10, 1000, (1, suffix_len), device=device, dtype=torch.long)
            suffix_pos = torch.arange(pii_end, seq_len, device=device, dtype=torch.long).unsqueeze(
                0
            )
            keep_mask_p3 = torch.zeros(seq_len, dtype=torch.uint8, device=device)
            keep_mask_p3[:pii_start] = 1

            def _p3() -> None:
                _ops.scrub_and_compact(arena.kv, arena.scratch, keep_mask_p3, pii_start, 1)
                with torch.no_grad():
                    _ = engine.model(
                        suffix_ids,
                        position_ids=suffix_pos,
                        kv_arena=arena,
                        start_slot=pii_start,
                    )

            s_p3 = benchmark_cuda_fn(
                _p3, warmup=min(5, warmup), iters=min(20, iters), device=device
            )
            raw_records.append(
                {
                    "seed": seed,
                    "seq_len": seq_len,
                    "method": "zrkv_scrub_repair",
                    "median_ms": s_p3["median_ms"],
                    "p95_ms": s_p3["p95_ms"],
                    "iqr_ms": s_p3["iqr_ms"],
                    "peak_vram_mb": s_p3["peak_vram_mb"],
                    "repair_tokens": suffix_len,
                }
            )

    # Measure TTFT and decode tok/s on representative prompt after eviction.
    sess = engine.new_session(tenant_id=7)
    sess.append_text(
        "Multi-tenant cloud support ticket. SYNTHETIC card: 4111 1111 1111 1111. "
        "Customer asked about refund eligibility for delayed shipping.",
        pii_detect=True,
    )
    sess.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR, scan_residual=False)
    probe_ids = engine.tokenizer.encode(" Summary:", add_special_tokens=False)
    ttft_decode = measure_ttft_and_decode(sess, probe_ids, decode_tokens=32)

    # Aggregate 5-seed mean and 95% bootstrap CI.
    methods = sorted({r["method"] for r in raw_records})
    summary: list[dict[str, Any]] = []
    for method in methods:
        for seq_len in seq_lengths:
            vals = [
                float(r["median_ms"])
                for r in raw_records
                if r["method"] == method and r["seq_len"] == seq_len
            ]
            ci = bootstrap_ci(
                vals,
                n_resamples=int(config.get("bootstrap_resamples", 2000)),
                seed=seeds[0],
            )
            summary.append(
                {
                    "method": method,
                    "seq_len": seq_len,
                    "mean_ms": ci["mean"],
                    "ci_low_ms": ci["ci_low"],
                    "ci_high_ms": ci["ci_high"],
                    "std_ms": ci["std"],
                    "n_seeds": ci["n"],
                }
            )

    # Also collect kernel bandwidth + occupancy stats for Figure 4.
    bw_stats = [
        _measure_kernel_bandwidth(
            num_layers,
            num_kv_heads,
            head_dim,
            sl,
            pii_fraction,
            min(10, warmup),
            min(50, iters),
            device,
        )
        for sl in seq_lengths
    ]
    occupancy = _ops.query_occupancy()

    # Optional Qwen2.5-3B-Instruct NF4 4-bit VRAM & latency check (NEVER FP16!).
    model_3b_validation: dict[str, Any] = {}
    final_model_id = config.get("final_model_id")
    if device == "cuda" and final_model_id and config.get("validate_3b_nf4", False):
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            eng3 = SecureKVEngine.from_pretrained(
                str(final_model_id),
                max_tokens=4096,
                device="cuda",
                dtype=torch.float16,
                load_in_4bit=True,
            )
            cfg3 = eng3.model.config
            kv_bytes_per_tok = (
                cfg3.num_hidden_layers * cfg3.num_key_value_heads * (cfg3.head_dim or 128) * 2 * 2
            )
            s3 = eng3.new_session(tenant_id=1)
            s3.append_text("SYNTHETIC card: 4111 1111 1111 1111. Summarize.", pii_detect=True)
            rep3 = s3.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR, scan_residual=True)
            model_3b_validation = {
                "model_id": final_model_id,
                "load_in_4bit": True,
                "kv_bytes_per_token": kv_bytes_per_tok,
                "kv_4096_mb": round(kv_bytes_per_tok * 4096 / (1024 * 1024), 2),
                "residual_rows": rep3.residual_rows,
                "freed_nonzero_bytes": rep3.freed_nonzero_bytes,
                "evict_ms": rep3.latency_ms,
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            }
            del eng3
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            model_3b_validation = {"error": str(exc)}

    result = {
        "metadata": collect_run_metadata(seed=seeds[0], seeds=seeds),
        "config": {
            "model_id": model_id,
            "load_in_4bit": load_in_4bit,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "kv_bytes_per_token": num_layers * num_kv_heads * head_dim * 2 * 2,
            "seq_lengths": seq_lengths,
            "pii_fraction": pii_fraction,
            "warmup_runs": warmup,
            "measure_runs": iters,
            "has_cuda_ext": _ops.HAS_CUDA_EXT,
        },
        "summary": summary,
        "raw": raw_records,
        "ttft_and_decode": ttft_decode,
        "kernel_bandwidth": bw_stats,
        "occupancy": occupancy,
        "model_3b_nf4_validation": model_3b_validation,
    }

    json_path = out_dir / "bench_eviction.json"
    csv_path = out_dir / "bench_eviction_summary.csv"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "seq_len",
                "mean_ms",
                "ci_low_ms",
                "ci_high_ms",
                "std_ms",
                "n_seeds",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    print(f"[bench_eviction] Wrote {json_path} and {csv_path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ1 & RQ3 eviction latency benchmark.")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--validate-3b-nf4", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.validate_3b_nf4:
        cfg["validate_3b_nf4"] = True
    run_eviction_benchmark(cfg, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
