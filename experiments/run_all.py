"""Full reproducible experiment runner (`make bench`): RQ1-RQ3, position sweep, throughput profile."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from benchmarks.bench_end_to_end import run_end_to_end_benchmark
from benchmarks.bench_eviction import run_eviction_benchmark
from benchmarks.bench_position_speedup import run_position_speedup_benchmark

from zrkv import _ops


def _run_throughput_occupancy_report(eviction_json: dict[str, object], out_dir: Path) -> Path:
    """Save kernel throughput, theoretical occupancy, and Nsight Compute CLI status."""
    report_path = out_dir / "kernel_throughput_and_occupancy.txt"
    occ = _ops.query_occupancy()
    lines = [
        "=" * 72,
        "zero-residual-kv (zrkv) — Kernel Throughput and Theoretical Occupancy",
        "Model: Qwen/Qwen2.5-1.5B-Instruct (FP16) | L=512..4096 | RTX 4060 sm_89",
        "=" * 72,
        f"CUDA extension loaded: {_ops.HAS_CUDA_EXT}",
        "",
        "[Theoretical Occupancy via cudaOccupancyMaxActiveBlocksPerMultiprocessor]",
    ]
    for k, v in sorted(occ.items()):
        lines.append(f"  {k}: {v:.2f}")

    lines.append("")
    lines.append("[Measured Effective Memory Bandwidth (vs RTX 4060 Laptop 256 GB/s GDDR6 Peak)]")
    bw_list = eviction_json.get("kernel_bandwidth", [])
    if isinstance(bw_list, list):
        for row in bw_list:
            if isinstance(row, dict):
                lines.append(
                    f"  seq_len={int(row['seq_len']):4d}  "
                    f"median={row['median_ms']:.4f} ms  "
                    f"traffic={row['total_mb']:.2f} MB  "
                    f"bw={row['effective_bw_gbs']:.2f} GB/s "
                    f"({row['pct_of_peak_256gbs']:.1f}% of peak)"
                )

    ncu_bin = shutil.which("ncu")
    lines.append("")
    lines.append("[Nsight Compute (ncu) Hardware Counter Status]")
    if ncu_bin and _ops.HAS_CUDA_EXT:
        probe_py = (
            "import torch; from zrkv import _ops; "
            "a=torch.randn(28,2,2048,2,128,device='cuda',dtype=torch.float16); "
            "s=torch.zeros_like(a); "
            "m=torch.ones(2048,device='cuda',dtype=torch.uint8); m[1000:1100]=0; "
            "_ops._C.scrub_and_compact(a,s,m,1948,1); torch.cuda.synchronize()"
        )
        cmd = [
            ncu_bin,
            "--target-processes",
            "all",
            "--kernel-name-base",
            "demangled",
            "--metrics",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
            "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            sys.executable,
            "-c",
            probe_py,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
                check=False,
            )
            lines.append(f"Command exit code: {proc.returncode}")
            lines.append(proc.stdout.strip())
        except Exception as exc:
            lines.append(f"ncu invocation failed: {exc}")
    else:
        lines.append(f"ncu unavailable on PATH (ncu={ncu_bin}, has_cuda_ext={_ops.HAS_CUDA_EXT})")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[run_all] Wrote {report_path}")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full reproducible experiment suite.")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--skip-3b", action="store_true")
    parser.add_argument("--skip-eviction", action="store_true")
    parser.add_argument("--skip-position", action="store_true")
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not args.skip_3b:
        cfg["validate_3b_nf4"] = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_eviction and (out_dir / "bench_eviction.json").is_file():
        ev_res = json.loads((out_dir / "bench_eviction.json").read_text(encoding="utf-8"))
    else:
        print("[run_all] Starting RQ1 & RQ3 eviction benchmark...")
        ev_res = run_eviction_benchmark(cfg, out_dir)

    if not args.skip_position:
        print("[run_all] Starting P3 vs P4 position-sweep benchmark...")
        run_position_speedup_benchmark(cfg, out_dir)

    if not args.skip_e2e:
        print("[run_all] Starting RQ2 end-to-end influence & residual benchmark...")
        e2e_res = run_end_to_end_benchmark(cfg, out_dir)
    else:
        e2e_res = {"metadata": ev_res["metadata"]}

    print("[run_all] Capturing kernel throughput & theoretical occupancy report...")
    _run_throughput_occupancy_report(ev_res, out_dir)

    summary = {
        "metadata": ev_res["metadata"],
        "eviction_peak_vram_mb": ev_res["metadata"]["peak_vram_mb"],
        "e2e_peak_vram_mb": e2e_res["metadata"]["peak_vram_mb"],
        "model_3b_nf4_validation": ev_res.get("model_3b_nf4_validation", {}),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[run_all] COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
