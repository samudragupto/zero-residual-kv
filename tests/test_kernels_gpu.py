"""GPU tests asserting CUDA kernels match pure-PyTorch fallback byte-for-byte."""

from __future__ import annotations

import pytest
import torch

from zrkv import _fallback, _ops


@pytest.mark.gpu
@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("old_len", [1, 17, 128, 300, 600])
def test_scrub_and_compact_matches_fallback_byte_for_byte(passes: int, old_len: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    assert _ops.HAS_CUDA_EXT, "zrkv._C CUDA extension must be built (make build-cuda)"

    torch.manual_seed(1000 + old_len + passes)
    l_dim, s_max, h_kv, d = 4, 640, 2, 128
    arena_cu = torch.randn((l_dim, 2, s_max, h_kv, d), device="cuda", dtype=torch.float16)
    scratch_cu = torch.randn((l_dim, 2, s_max, h_kv, d), device="cuda", dtype=torch.float16)
    keep_mask = torch.randint(0, 2, (old_len,), device="cuda", dtype=torch.uint8)
    # Also exercise edge cases of all-drop / all-keep.
    if old_len == 1:
        keep_mask.zero_()
    new_len = int((keep_mask != 0).sum().item())

    arena_ref = arena_cu.cpu().clone()
    scratch_ref = scratch_cu.cpu().clone()

    # Check zero allocations on the hot path.
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    _ops._C.scrub_and_compact(arena_cu, scratch_cu, keep_mask, new_len, passes)
    alloc_after = torch.cuda.memory_allocated()
    assert (
        alloc_after == alloc_before
    ), f"scrub_and_compact allocated {alloc_after - alloc_before} B"
    torch.cuda.synchronize()

    _fallback.scrub_and_compact(arena_ref, scratch_ref, keep_mask.cpu(), new_len, passes)

    assert torch.equal(arena_cu.cpu().view(torch.uint8), arena_ref.view(torch.uint8))
    assert torch.equal(scratch_cu.cpu().view(torch.uint8), scratch_ref.view(torch.uint8))

    out_cnt = torch.zeros(1, device="cuda", dtype=torch.int64)
    _ops._C.verify_zero(arena_cu, scratch_cu, new_len, old_len, out_cnt)
    assert out_cnt.item() == 0


@pytest.mark.gpu
def test_hash_rows_matches_fallback_bit_for_bit() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    assert _ops.HAS_CUDA_EXT

    torch.manual_seed(77)
    x = torch.randn((3, 2, 32, 2, 128), device="cuda", dtype=torch.float16)
    # Inject special FP16 patterns (-0.0, NaN, Inf) to confirm raw-byte hashing.
    x[0, 0, 1, 0, 0] = -0.0
    x[0, 1, 2, 0, 0] = float("nan")
    x[1, 0, 3, 0, 0] = float("inf")

    h_cu = torch.empty((3, 2, 20), device="cuda", dtype=torch.int64)
    h_ref = torch.empty((3, 2, 20), dtype=torch.int64)

    _ops._C.hash_rows(x, 5, 25, h_cu)
    _fallback.hash_rows(x.cpu(), 5, 25, h_ref)
    assert torch.equal(h_cu.cpu(), h_ref)


@pytest.mark.gpu
def test_forensic_dump_reads_raw_device_memory() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    assert _ops.HAS_CUDA_EXT

    src = torch.randint(0, 256, (1024,), device="cuda", dtype=torch.uint8)
    out = torch.zeros(1024, device="cuda", dtype=torch.uint8)
    _ops._C.forensic_dump(int(src.data_ptr()), out)
    assert torch.equal(src, out)


@pytest.mark.gpu
def test_query_occupancy_returns_sm89_stats() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    assert _ops.HAS_CUDA_EXT

    occ = _ops.query_occupancy()
    assert occ["sm_count"] > 0
    assert occ["gather_occupancy_pct"] > 0
    assert occ["writeback_occupancy_pct"] > 0
