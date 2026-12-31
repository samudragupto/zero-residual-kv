"""Determinism seeding, bootstrap confidence intervals, and run metadata."""

from __future__ import annotations

import platform
import random
import subprocess
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    """Seed Python `random`, NumPy, PyTorch CPU, and CUDA RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bootstrap_ci(
    values: list[float],
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute sample mean and non-parametric bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0, "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "std": std, "n": int(arr.size)}


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _get_driver_version() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip().splitlines()[0]
    except Exception:
        return "unavailable"


def collect_run_metadata(seed: int | None = None, seeds: list[int] | None = None) -> dict[str, Any]:
    """Record git SHA, seeds, GPU, driver, torch/CUDA versions, and peak VRAM."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "platform": platform.platform(),
        "seed": seed,
        "seeds": seeds,
        "gpu_name": "cpu",
        "compute_capability": None,
        "total_vram_mb": 0.0,
        "peak_vram_mb": 0.0,
        "driver_version": _get_driver_version(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta["gpu_name"] = props.name
        meta["compute_capability"] = f"{props.major}.{props.minor}"
        meta["total_vram_mb"] = round(props.total_memory / (1024 * 1024), 2)
        meta["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2)
    return meta
