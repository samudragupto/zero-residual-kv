"""Item 2: P3 (zrkv_scrub_repair) vs P4 (oracle) latency & speedup across PII positions.

Measures P3 and P4 across sequence lengths L in {512, 1024, 2048, 4096} and PII start
positions at 10%, 50%, and 90% of context across 5 seeds.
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
from zrkv.engine.session import SecureKVEngine
from zrkv.metrics.latency import benchmark_cuda_fn
from zrkv.metrics.stats import bootstrap_ci, collect_run_metadata, set_all_seeds


def run_position_speedup_benchmark(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds: list[int] = list(config["seeds"])
    seq_lengths: list[int] = list(config["seq_lengths"])
    pii_positions: list[float] = list(config.get("pii_positions", [0.10, 0.50, 0.90]))
    pii_fraction = float(config.get("pii_fraction", 0.05))
    warmup = int(config.get("position_warmup_runs", 5))
    iters = int(config.get("position_measure_runs", 20))
    model_id = str(config["model_id"])
    load_in_4bit = bool(config.get("load_in_4bit", False))
    n_boot = int(config.get("bootstrap_resamples", 2000))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    engine = SecureKVEngine.from_pretrained(
        model_id,
        max_tokens=max(seq_lengths) + 128,
        device=device,
        dtype=torch.float16,
        load_in_4bit=load_in_4bit,
    )
    arena = engine.arena
    raw_records: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"[bench_position_speedup] Seed {seed}...", flush=True)
        set_all_seeds(seed)
        for seq_len in seq_lengths:
            n_pii = max(1, int(seq_len * pii_fraction))
            full_ids = torch.randint(10, 5000, (1, seq_len), device=device, dtype=torch.long)

            for pos_frac in pii_positions:
                pii_start = max(1, min(seq_len - n_pii - 1, int(seq_len * pos_frac)))
                pii_end = pii_start + n_pii

                # Keep masks for P3 (keep [0, pii_start)) and P4 (keep none).
                km_p3 = torch.zeros(seq_len, dtype=torch.uint8, device=device)
                km_p3[:pii_start] = 1
                km_p4 = torch.zeros(seq_len, dtype=torch.uint8, device=device)

                # Surviving token IDs and gap-preserving absolute positions.
                suffix_ids = full_ids[:, pii_end:]
                suffix_pos = torch.arange(
                    pii_end, seq_len, device=device, dtype=torch.long
                ).unsqueeze(0)
                clean_ids = torch.cat([full_ids[:, :pii_start], suffix_ids], dim=1)
                clean_pos = torch.cat(
                    [
                        torch.arange(0, pii_start, device=device, dtype=torch.long),
                        torch.arange(pii_end, seq_len, device=device, dtype=torch.long),
                    ]
                ).unsqueeze(0)

                # Populate realistic arena state once for each (seed, L, pos).
                arena.reset(scrub=True)
                arena.kv[:, :, :seq_len].normal_(mean=0.0, std=0.1)
                arena.scratch[:, :, :seq_len].normal_(mean=0.0, std=0.1)

                def _run_p3(
                    km: torch.Tensor = km_p3,
                    p: int = pii_start,
                    sids: torch.Tensor = suffix_ids,
                    spos: torch.Tensor = suffix_pos,
                    eng: SecureKVEngine = engine,
                ) -> None:
                    _ops.scrub_and_compact(eng.arena.kv, eng.arena.scratch, km, p, 1)
                    if sids.shape[1] > 0:
                        with torch.no_grad():
                            _ = eng.model(sids, position_ids=spos, kv_arena=eng.arena, start_slot=p)

                def _run_p4(
                    km: torch.Tensor = km_p4,
                    cids: torch.Tensor = clean_ids,
                    cpos: torch.Tensor = clean_pos,
                    eng: SecureKVEngine = engine,
                ) -> None:
                    _ops.scrub_and_compact(eng.arena.kv, eng.arena.scratch, km, 0, 1)
                    with torch.no_grad():
                        _ = eng.model(cids, position_ids=cpos, kv_arena=eng.arena, start_slot=0)

                s_p3 = benchmark_cuda_fn(_run_p3, warmup=warmup, iters=iters, device=device)
                s_p4 = benchmark_cuda_fn(_run_p4, warmup=warmup, iters=iters, device=device)
                speedup = s_p4["median_ms"] / s_p3["median_ms"] if s_p3["median_ms"] > 0 else 0.0

                raw_records.append(
                    {
                        "seed": seed,
                        "seq_len": seq_len,
                        "pii_pos_frac": pos_frac,
                        "pii_start": pii_start,
                        "pii_end": pii_end,
                        "p3_repair_tokens": int(suffix_ids.shape[1]),
                        "p4_repair_tokens": int(clean_ids.shape[1]),
                        "p3_median_ms": s_p3["median_ms"],
                        "p4_median_ms": s_p4["median_ms"],
                        "speedup_p4_over_p3": float(speedup),
                        "peak_vram_mb": max(s_p3["peak_vram_mb"], s_p4["peak_vram_mb"]),
                    }
                )

    summary: list[dict[str, Any]] = []
    for seq_len in seq_lengths:
        for pos_frac in pii_positions:
            rows = [
                r for r in raw_records if r["seq_len"] == seq_len and r["pii_pos_frac"] == pos_frac
            ]
            ci_p3 = bootstrap_ci(
                [r["p3_median_ms"] for r in rows], n_resamples=n_boot, seed=seeds[0]
            )
            ci_p4 = bootstrap_ci(
                [r["p4_median_ms"] for r in rows], n_resamples=n_boot, seed=seeds[0]
            )
            ci_sp = bootstrap_ci(
                [r["speedup_p4_over_p3"] for r in rows], n_resamples=n_boot, seed=seeds[0]
            )
            summary.append(
                {
                    "seq_len": seq_len,
                    "pii_pos_frac": pos_frac,
                    "p3_repair_tokens": rows[0]["p3_repair_tokens"],
                    "p4_repair_tokens": rows[0]["p4_repair_tokens"],
                    "p3_mean_ms": ci_p3["mean"],
                    "p3_ci_low_ms": ci_p3["ci_low"],
                    "p3_ci_high_ms": ci_p3["ci_high"],
                    "p4_mean_ms": ci_p4["mean"],
                    "p4_ci_low_ms": ci_p4["ci_low"],
                    "p4_ci_high_ms": ci_p4["ci_high"],
                    "speedup_mean": ci_sp["mean"],
                    "speedup_ci_low": ci_sp["ci_low"],
                    "speedup_ci_high": ci_sp["ci_high"],
                    "n_seeds": len(rows),
                }
            )

    result = {
        "metadata": collect_run_metadata(seed=seeds[0], seeds=seeds),
        "config": {
            "model_id": model_id,
            "load_in_4bit": load_in_4bit,
            "seq_lengths": seq_lengths,
            "pii_positions": pii_positions,
            "pii_fraction": pii_fraction,
            "warmup_runs": warmup,
            "measure_runs": iters,
        },
        "summary": summary,
        "raw": raw_records,
    }

    json_path = out_dir / "bench_position_speedup.json"
    csv_path = out_dir / "bench_position_speedup_summary.csv"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    del engine
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"[bench_position_speedup] Wrote {json_path} and {csv_path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark P3 vs P4 across PII positions.")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_position_speedup_benchmark(cfg, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
