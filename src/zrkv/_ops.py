"""Unified dispatcher routing to compiled `zrkv._C` CUDA kernels or `_fallback`."""

from __future__ import annotations

import torch

from zrkv import _fallback

try:
    from zrkv import _C  # type: ignore[attr-defined]

    HAS_CUDA_EXT = True
except ImportError:
    _C = None
    HAS_CUDA_EXT = False


def _use_cuda(tensor: torch.Tensor) -> bool:
    return HAS_CUDA_EXT and tensor.is_cuda


def scrub_and_compact(
    arena: torch.Tensor,
    scratch: torch.Tensor,
    keep_mask: torch.Tensor,
    new_len: int,
    passes: int = 1,
) -> None:
    if _use_cuda(arena):
        _C.scrub_and_compact(arena, scratch, keep_mask, new_len, passes)
    else:
        _fallback.scrub_and_compact(arena, scratch, keep_mask, new_len, passes)


def verify_zero(
    arena: torch.Tensor,
    scratch: torch.Tensor,
    new_len: int,
    old_len: int,
    out_count: torch.Tensor,
) -> None:
    if _use_cuda(arena):
        _C.verify_zero(arena, scratch, new_len, old_len, out_count)
    else:
        _fallback.verify_zero(arena, scratch, new_len, old_len, out_count)


def hash_rows(
    tensor: torch.Tensor,
    start_slot: int,
    end_slot: int,
    out_hashes: torch.Tensor,
) -> None:
    if _use_cuda(tensor):
        _C.hash_rows(tensor, start_slot, end_slot, out_hashes)
    else:
        _fallback.hash_rows(tensor, start_slot, end_slot, out_hashes)


def forensic_dump(dev_ptr: int, out_bytes: torch.Tensor) -> None:
    if _use_cuda(out_bytes):
        _C.forensic_dump(dev_ptr, out_bytes)
    else:
        _fallback.forensic_dump(dev_ptr, out_bytes)


def query_occupancy() -> dict[str, float]:
    if HAS_CUDA_EXT and torch.cuda.is_available():
        return dict(_C.query_occupancy())
    return {}
