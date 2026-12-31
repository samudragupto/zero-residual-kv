#!/usr/bin/env python3
"""Environment health check (`make doctor`) for zero-residual-kv (zrkv)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _run_cmd(cmd: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0, proc.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def _check(label: str, ok: bool, detail: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {label}: {detail}")
    return ok


def main() -> int:
    print("=" * 72)
    print("zero-residual-kv (zrkv) environment doctor")
    print("=" * 72)

    all_ok = True

    # OS / WSL info
    uname = platform.uname()
    is_wsl = "microsoft" in uname.release.lower() or "wsl" in uname.release.lower()
    _check(
        "OS / Kernel",
        True,
        f"{uname.system} {uname.release} ({uname.machine}) | WSL={is_wsl}",
    )

    # Python 3.10
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info.major == 3 and sys.version_info.minor == 10
    all_ok &= _check("Python version (expect 3.10.x)", py_ok, f"{py_ver} ({sys.executable})")

    # PyTorch + CUDA
    torch_ok = False
    cuda_ok = False
    cc_ok = False
    try:
        import torch  # type: ignore

        torch_ver = torch.__version__
        torch_ok = torch_ver.startswith("2.5.1") and "cu124" in (
            torch_ver + str(torch.version.cuda or "")
        )
        if not torch_ok and torch_ver == "2.5.1" and (torch.version.cuda or "").startswith("12.4"):
            torch_ok = True
        all_ok &= _check(
            "PyTorch (expect 2.5.1+cu124)",
            torch_ok,
            f"torch={torch_ver}, torch.version.cuda={torch.version.cuda}",
        )

        cuda_ok = bool(torch.cuda.is_available())
        all_ok &= _check("torch.cuda.is_available()", cuda_ok, str(cuda_ok))

        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            cc = (props.major, props.minor)
            vram_mib = props.total_memory / (1024 * 1024)
            cc_ok = cc == (8, 9)
            all_ok &= _check(
                "GPU & compute capability (expect 8.9)",
                cc_ok,
                f"{props.name}, sm_{props.major}{props.minor} ({props.major}.{props.minor}), "
                f"{vram_mib:.0f} MiB VRAM",
            )
        else:
            all_ok &= _check("GPU & compute capability (expect 8.9)", False, "CUDA unavailable")
    except Exception as exc:  # pragma: no cover
        all_ok &= _check("PyTorch import", False, str(exc))

    # nvidia-smi driver info
    smi_ok, smi_out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    all_ok &= _check("nvidia-smi", smi_ok, smi_out.replace("\n", " | "))

    # nvcc 12.4
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        nvcc_ok, nvcc_out = _run_cmd([nvcc_bin, "--version"])
        nvcc_line = nvcc_out.splitlines()[-1] if nvcc_out else ""
        has_124 = "12.4" in nvcc_out
        all_ok &= _check(
            "nvcc (expect 12.4)",
            nvcc_ok and has_124,
            f"{nvcc_bin} -> {nvcc_line}",
        )
    else:
        all_ok &= _check("nvcc (expect 12.4)", False, "nvcc not found on PATH")

    # ncu (Nsight Compute)
    ncu_bin = shutil.which("ncu")
    if ncu_bin:
        ncu_ok, ncu_out = _run_cmd([ncu_bin, "--version"])
        first_line = " | ".join(line.strip() for line in ncu_out.splitlines() if line.strip())[:120]
        all_ok &= _check("Nsight Compute (ncu)", ncu_ok, f"{ncu_bin} -> {first_line}")
    else:
        all_ok &= _check("Nsight Compute (ncu)", False, "ncu not found on PATH")

    # nsys (Nsight Systems)
    nsys_bin = shutil.which("nsys")
    if nsys_bin:
        nsys_ok, nsys_out = _run_cmd([nsys_bin, "--version"])
        first_line = " | ".join(line.strip() for line in nsys_out.splitlines() if line.strip())[
            :120
        ]
        all_ok &= _check("Nsight Systems (nsys)", nsys_ok, f"{nsys_bin} -> {first_line}")
    else:
        all_ok &= _check("Nsight Systems (nsys)", False, "nsys not found on PATH")

    # HF_HOME check
    hf_home = os.environ.get("HF_HOME", "")
    hf_ok = False
    hf_detail = "HF_HOME not set"
    if hf_home:
        hf_path = Path(hf_home)
        if hf_path.exists() and hf_path.is_dir():
            try:
                with tempfile.NamedTemporaryFile(dir=hf_path, prefix=".zrkv_probe_", delete=True):
                    pass
                hf_ok = True
                hf_detail = f"{hf_path} (exists, writable)"
            except OSError as exc:
                hf_detail = f"{hf_path} (not writable: {exc})"
        else:
            hf_detail = f"{hf_path} (does not exist)"
    all_ok &= _check("HF_HOME", hf_ok, hf_detail)

    print("=" * 72)
    print(f"RESULT: {'ALL CHECKS PASSED' if all_ok else 'ONE OR MORE CHECKS FAILED'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
