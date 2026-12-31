"""Safetensors weight loader for Qwen2Model (FP16 and optional NF4 4-bit).

Respects `HF_HOME` explicitly and guards against accidentally loading
Qwen2.5-3B in FP16 on 8 GB GPUs.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from zrkv.engine.qwen2_forward import Qwen2Config, Qwen2Model

logger = logging.getLogger(__name__)

_LINEAR_4BIT_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _resolve_model_dir(model_id_or_path: str, cache_dir: str | None = None) -> Path:
    """Resolve a local path or download from HuggingFace Hub into `HF_HOME`."""
    local = Path(model_id_or_path)
    if local.is_dir():
        return local

    from huggingface_hub import snapshot_download

    hf_home = os.environ.get("HF_HOME")
    effective_cache = cache_dir or (str(Path(hf_home) / "hub") if hf_home else None)
    downloaded = snapshot_download(
        repo_id=model_id_or_path,
        cache_dir=effective_cache,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
    )
    return Path(downloaded)


def _load_safetensors_state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    """Load all safetensors shards in `model_dir` into a CPU tensor dictionary."""
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"

    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(index_data["weight_map"].values()))
    elif single_path.is_file():
        shard_files = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"No safetensors weights found in {model_dir}")

    state: dict[str, torch.Tensor] = {}
    for shard in shard_files:
        shard_path = model_dir / shard
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    return state


def _map_hf_key(hf_key: str) -> str:
    """Strip HF `model.` prefix so keys match `Qwen2Model`."""
    if hf_key.startswith("model."):
        return hf_key[len("model.") :]
    return hf_key


def _replace_linear_with_nf4(
    module: nn.Module,
    compute_dtype: torch.dtype,
    parent_name: str = "",
) -> None:
    """Recursively replace target `nn.Linear` layers with bitsandbytes NF4 `Linear4bit`."""
    import bitsandbytes as bnb

    for child_name, child in list(module.named_children()):
        full_name = f"{parent_name}.{child_name}" if parent_name else child_name
        if isinstance(child, nn.Linear) and child_name in _LINEAR_4BIT_TARGETS:
            has_bias = child.bias is not None
            lin4 = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=has_bias,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )
            lin4.weight = bnb.nn.Params4bit(
                child.weight.data.to(compute_dtype),
                requires_grad=False,
                quant_type="nf4",
                compress_statistics=True,
            )
            if has_bias and child.bias is not None:
                lin4.bias = nn.Parameter(
                    child.bias.data.to(compute_dtype),
                    requires_grad=False,
                )
            setattr(module, child_name, lin4)
        else:
            _replace_linear_with_nf4(child, compute_dtype=compute_dtype, parent_name=full_name)


def load_qwen2_model(
    model_id_or_path: str,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
    load_in_4bit: bool = False,
    cache_dir: str | None = None,
    allow_unsafe_vram: bool = False,
) -> Qwen2Model:
    """Load a Qwen2/Qwen2.5 model directly from safetensors into `Qwen2Model`.

    Hard memory guard: refuses to load Qwen2.5-3B in FP16 on GPUs <= 8.5 GiB
    unless `allow_unsafe_vram=True`.
    """
    dev = torch.device(device)
    if (
        dev.type == "cuda"
        and not load_in_4bit
        and not allow_unsafe_vram
        and "3b" in model_id_or_path.lower()
        and torch.cuda.is_available()
    ):
        total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        if total_gib <= 8.5:
            raise MemoryError(
                f"Refusing to load {model_id_or_path} in FP16 on {total_gib:.2f} GiB GPU. "
                "Pass load_in_4bit=True (NF4) for 3B models on 8 GB VRAM."
            )

    model_dir = _resolve_model_dir(model_id_or_path, cache_dir=cache_dir)
    config_dict: dict[str, Any] = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8")
    )
    config = Qwen2Config.from_hf_dict(config_dict)

    logger.info(
        "Loading Qwen2Model (%dL, H=%d, H_kv=%d, D=%d, tie=%s, 4bit=%s, device=%s)",
        config.num_hidden_layers,
        config.hidden_size,
        config.num_key_value_heads,
        config.head_dim or 0,
        config.tie_word_embeddings,
        load_in_4bit,
        dev,
    )

    raw_state = _load_safetensors_state_dict(model_dir)
    mapped_state = {_map_hf_key(k): v for k, v in raw_state.items()}
    del raw_state

    # Construct model directly in target dtype on CPU first to avoid double VRAM spikes.
    with torch.device("cpu"):
        model = Qwen2Model(config)
        model = model.to(dtype=dtype)

        missing, unexpected = model.load_state_dict(mapped_state, strict=False)
        del mapped_state

        if config.tie_word_embeddings:
            model.tie_weights()
            missing = [k for k in missing if k != "lm_head.weight"]

        if missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch loading {model_id_or_path}: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

    if load_in_4bit:
        if dev.type != "cuda":
            raise ValueError("NF4 4-bit loading via bitsandbytes requires a CUDA device.")
        _replace_linear_with_nf4(model, compute_dtype=dtype)
        # Moving to CUDA triggers bitsandbytes Params4bit quantization on GPU.
        model = model.to(dev)
    else:
        model = model.to(device=dev, dtype=dtype)

    model.eval()
    return model


def load_tokenizer(model_id_or_path: str, cache_dir: str | None = None) -> Any:
    """Load the HuggingFace tokenizer while honoring `HF_HOME`."""
    from transformers import AutoTokenizer

    model_dir = _resolve_model_dir(model_id_or_path, cache_dir=cache_dir)
    return AutoTokenizer.from_pretrained(str(model_dir))
