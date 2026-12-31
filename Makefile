SHELL := /bin/bash

HF_HOME ?= /mnt/d/hf_cache
UV_CACHE_DIR ?= /mnt/d/uv_cache
PIP_CACHE_DIR ?= /mnt/d/pip_cache
TMPDIR ?= /tmp
CUDA_HOME ?= $(HOME)/.local/cuda-12.4
TORCH_CUDA_ARCH_LIST := 8.9
VENV ?= $(HOME)/.venvs/zero-residual-kv

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo $(VENV)/bin/python; fi)
NSIGHT_COMPUTE_DIR := $(shell ls -d $(CUDA_HOME)/nsight-compute* 2>/dev/null | head -n 1)
NSIGHT_SYSTEMS_DIR := $(shell ls -d $(CUDA_HOME)/nsight-systems*/bin 2>/dev/null | head -n 1)

export HF_HOME
export UV_CACHE_DIR
export PIP_CACHE_DIR
export TMPDIR
export CUDA_HOME
export TORCH_CUDA_ARCH_LIST
export PATH := $(CUDA_HOME)/bin:$(NSIGHT_COMPUTE_DIR):$(NSIGHT_SYSTEMS_DIR):$(HOME)/.local/bin:$(PATH)
export LD_LIBRARY_PATH := $(CUDA_HOME)/lib64:$(LD_LIBRARY_PATH)

.PHONY: doctor install build-cuda lock lint test test-gpu bench figures reproduce

doctor:
	$(PYTHON) scripts/doctor.py

install:
	@if command -v uv >/dev/null 2>&1; then \
		if [ ! -x "$(PYTHON)" ]; then uv venv --python 3.10 "$(VENV)"; fi; \
		uv pip install --python "$(PYTHON)" --index-strategy unsafe-best-match -r requirements.txt; \
		uv pip install --python "$(PYTHON)" --no-build-isolation --no-deps -e .; \
	else \
		if [ ! -x "$(PYTHON)" ]; then python3.10 -m venv "$(VENV)"; fi; \
		"$(PYTHON)" -m pip install -r requirements.txt; \
		"$(PYTHON)" -m pip install --no-build-isolation --no-deps -e .; \
	fi

build-cuda:
	@if command -v uv >/dev/null 2>&1; then \
		ZRKV_BUILD_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 uv pip install --python "$(PYTHON)" --no-build-isolation --no-deps -e .; \
	else \
		ZRKV_BUILD_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 $(PYTHON) -m pip install --no-build-isolation --no-deps -e .; \
	fi

lock:
	@if command -v uv >/dev/null 2>&1; then \
		uv pip freeze --python "$(PYTHON)" > requirements.lock; \
	else \
		"$(PYTHON)" -m pip freeze > requirements.lock; \
	fi

lint:
	$(PYTHON) -m ruff check src tests benchmarks experiments scripts
	$(PYTHON) -m black --check src tests benchmarks experiments scripts
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest -m "not gpu" --cov=src/zrkv --cov-report=term-missing

test-gpu:
	$(PYTHON) -m pytest -m gpu

bench:
	$(PYTHON) experiments/run_all.py

figures:
	$(PYTHON) experiments/make_figures.py

reproduce: doctor test test-gpu bench figures
