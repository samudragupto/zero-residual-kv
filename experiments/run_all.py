"""Full reproducible experiment runner (`make bench`): RQ1, RQ2, RQ3, and Nsight profile."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml
from benchmarks.bench_end_to_end import run_end_to_end_benchmark
from benchmarks.bench_eviction import run_eviction_benchmark

from zrkv import _ops


def _run_ncu_profile(eviction_json: dict[str, object], out_dir: Path) -> Path:
    """Capture Nsight Compute kernel profile + occupancy & bandwidth report."""
    report_path = out_dir / "ncu_kernel_profile.txt"
    occ = _ops.query_occupancy()
    lines = [
        "=" * 72,
        "zero-residual-kv (zrkv) — Kernel Profile & Occupancy Summary (sm_89)",
        "=" * 72,
        f"CUDA extension loaded: {_ops.HAS_CUDA_EXT}",
        "",
        "[Theoretical Occupancy via cudaOccupancyMaxActiveBlocksPerMultiprocessor]",
    ]
    for k, v in sorted(occ.items()):
        lines.append(f"  {k}: {v:.2f}")

    lines.append("")
    lines.append("[Measured Effective Memory Bandwidth (vs RTX 4060 Laptop 256 GB/s Peak)]")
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
    lines.append("[Nsight Compute (ncu) CLI Output]")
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
            "python",
            "-c",
            probe_py,
        ]
        try:
            # Prefer current venv interpreter (index -3: [..., python, "-c", probe_py]).
            import sys

            cmd[-3] = sys.executable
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
    parser = argparse.ArgumentParser(description="Run full RQ1-RQ3 reproducible experiment suite.")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--skip-3b", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not args.skip_3b:
        cfg["validate_3b_nf4"] = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[run_all] Starting RQ1 & RQ3 eviction benchmark...")
    ev_res = run_eviction_benchmark(cfg, out_dir)
    print("[run_all] Starting RQ2 end-to-end influence & residual benchmark...")
    e2e_res = run_end_to_end_benchmark(cfg, out_dir)
    print("[run_all] Capturing Nsight Compute / occupancy profile...")
    _run_ncu_profile(ev_res, out_dir)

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
