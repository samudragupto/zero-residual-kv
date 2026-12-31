"""Setup script for zrkv.

Builds the CUDA extension only when ZRKV_BUILD_CUDA=1 so CPU-only CI works cleanly.
"""

from __future__ import annotations

import os

from setuptools import find_packages, setup

BUILD_CUDA = os.environ.get("ZRKV_BUILD_CUDA", "0") == "1"

ext_modules = []
cmdclass = {}

if BUILD_CUDA:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    extra_nvcc_args = [
        "-O3",
        "-gencode",
        "arch=compute_89,code=sm_89",
    ]
    if os.environ.get("ZRKV_ALLOW_UNSUPPORTED_COMPILER", "0") == "1":
        extra_nvcc_args.append("-allow-unsupported-compiler")

    ext_modules.append(
        CUDAExtension(
            name="zrkv._C",
            sources=[
                "src/zrkv/csrc/bindings.cpp",
                "src/zrkv/csrc/scrub_kernels.cu",
            ],
            include_dirs=["src/zrkv/csrc"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": extra_nvcc_args,
            },
        )
    )
    cmdclass["build_ext"] = BuildExtension

setup(
    name="zrkv",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.10,<3.11",
)
