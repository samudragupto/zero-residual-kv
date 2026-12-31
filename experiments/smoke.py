"""Fast smoke experiment runner using `configs/experiment_smoke.yaml`."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from benchmarks.bench_end_to_end import run_end_to_end_benchmark
from benchmarks.bench_eviction import run_eviction_benchmark

from zrkv import _ops
from zrkv.policies import Policy


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fast smoke benchmark suite.")
    parser.add_argument("--config", default="configs/experiment_smoke.yaml")
    parser.add_argument("--out-dir", default="results/smoke")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[smoke] CUDA ext built: {_ops.HAS_CUDA_EXT}")
    ev_res = run_eviction_benchmark(cfg, out_dir)
    e2e_res = run_end_to_end_benchmark(cfg, out_dir)

    # Assert hard residual gates in smoke run too.
    by_pol = {r["policy"]: r for r in e2e_res["policy_summary"]}
    assert by_pol[Policy.NAIVE_MASK.value]["residual_rows_mean"] > 0
    assert by_pol[Policy.NAIVE_DELETE.value]["residual_rows_mean"] > 0
    for clean_pol in (Policy.ZRKV_SCRUB, Policy.ZRKV_SCRUB_REPAIR, Policy.ORACLE):
        assert by_pol[clean_pol.value]["residual_rows_mean"] == 0
        assert by_pol[clean_pol.value]["freed_nonzero_bytes_mean"] == 0

    print(f"[smoke] PASSED — peak VRAM={ev_res['metadata']['peak_vram_mb']:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
