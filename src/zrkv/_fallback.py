"""Pure-PyTorch reference implementations of every zrkv CUDA kernel.

Used for CPU tests and byte-for-byte equivalence checks against `zrkv._C`.
"""

from __future__ import annotations

import numpy as np
import torch

FNV_OFFSET_BASIS = np.uint64(14695981039346656037)
FNV_PRIME = np.uint64(1099511628211)


def scrub_and_compact(
    arena: torch.Tensor,
    scratch: torch.Tensor,
    keep_mask: torch.Tensor,
    new_len: int,
    passes: int = 1,
) -> None:
    """Reference implementation matching `zrkv._C.scrub_and_compact` byte-for-byte.

    Args:
        arena: Contiguous 5D tensor `[L, 2, S_max, H_kv, D]`.
        scratch: Contiguous 5D tensor of identical shape and dtype.
        keep_mask: 1D uint8/bool tensor `[old_len]` where non-zero means keep.
        new_len: Number of kept tokens (`sum(keep_mask != 0)`).
        passes: `1` (0x00) or `3` (0x00, 0xFF, 0x00).
    """
    if arena.dim() != 5 or scratch.shape != arena.shape:
        raise ValueError("arena and scratch must be matching 5D [L, 2, S_max, H_kv, D] tensors")
    if passes not in (1, 3):
        raise ValueError(f"passes must be 1 or 3, got {passes}")

    old_len = int(keep_mask.shape[0])
    if old_len == 0:
        return

    s_max = int(arena.shape[2])
    if not (0 <= new_len <= old_len <= s_max):
        raise ValueError(f"Invalid bounds: new_len={new_len}, old_len={old_len}, s_max={s_max}")

    # Operate on raw uint8 byte views so FP16/BF16/NaN/-0.0 bit patterns match identically.
    arena_bytes = arena.view(torch.uint8).view(arena.shape[0], arena.shape[1], s_max, -1)
    scratch_bytes = scratch.view(torch.uint8).view(scratch.shape[0], scratch.shape[1], s_max, -1)

    mask_bool = keep_mask != 0
    if new_len > 0:
        keep_idx = torch.nonzero(mask_bool, as_tuple=False).squeeze(-1)
        gathered = torch.index_select(arena_bytes[:, :, :old_len, :], 2, keep_idx)
        scratch_bytes[:, :, :new_len, :].copy_(gathered)
        arena_bytes[:, :, :new_len, :].copy_(scratch_bytes[:, :, :new_len, :])

    patterns = (0x00, 0xFF, 0x00) if passes == 3 else (0x00,)
    for pat in patterns:
        if new_len < old_len:
            arena_bytes[:, :, new_len:old_len, :].fill_(pat)
        scratch_bytes[:, :, :old_len, :].fill_(pat)


def verify_zero(
    arena: torch.Tensor,
    scratch: torch.Tensor,
    new_len: int,
    old_len: int,
    out_count: torch.Tensor,
) -> None:
    """Count non-zero bytes in `arena[:, :, new_len:old_len]` and `scratch[:, :, :old_len]`."""
    out_count.zero_()
    if old_len == 0:
        return
    s_max = int(arena.shape[2])
    arena_bytes = arena.view(torch.uint8).view(arena.shape[0], arena.shape[1], s_max, -1)
    scratch_bytes = scratch.view(torch.uint8).view(scratch.shape[0], scratch.shape[1], s_max, -1)
    nz = int((scratch_bytes[:, :, :old_len, :] != 0).sum().item())
    if new_len < old_len:
        nz += int((arena_bytes[:, :, new_len:old_len, :] != 0).sum().item())
    out_count.fill_(nz)


def hash_rows(
    tensor: torch.Tensor,
    start_slot: int,
    end_slot: int,
    out_hashes: torch.Tensor,
) -> None:
    """Compute 64-bit FNV-1a hash per row matching the CUDA kernel bit-for-bit."""
    num_slots = end_slot - start_slot
    if num_slots <= 0:
        return

    l_dim, kv_dim, s_max = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
    raw = (
        tensor.view(torch.uint8)
        .view(l_dim, kv_dim, s_max, -1)[:, :, start_slot:end_slot, :]
        .contiguous()
        .detach()
        .cpu()
        .numpy()
    )
    row_bytes = raw.shape[-1]
    flat = raw.reshape(-1, row_bytes)

    hashes = np.full(flat.shape[0], FNV_OFFSET_BASIS, dtype=np.uint64)
    # Suppress expected uint64 wraparound warnings in numpy FNV-1a arithmetic.
    with np.errstate(over="ignore"):
        for b in range(row_bytes):
            hashes ^= flat[:, b].astype(np.uint64)
            hashes *= FNV_PRIME

    signed = hashes.view(np.int64).reshape(l_dim, kv_dim, num_slots)
    out_hashes.copy_(torch.from_numpy(signed).to(device=out_hashes.device, dtype=torch.int64))


def forensic_dump(dev_ptr: int, out_bytes: torch.Tensor) -> None:
    """Fallback forensic dump (CPU test stub — copies zeros when raw CUDA ptr unavailable)."""
    raise NotImplementedError("forensic_dump requires the compiled CUDA extension `zrkv._C`.")
