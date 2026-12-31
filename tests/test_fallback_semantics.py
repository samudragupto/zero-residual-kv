"""Property-based tests (Hypothesis) for pure-PyTorch fallback compaction semantics."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from zrkv import _fallback


@given(
    num_layers=st.integers(min_value=1, max_value=4),
    s_max=st.integers(min_value=4, max_value=24),
    old_len=st.integers(min_value=1, max_value=24),
    passes=st.sampled_from([1, 3]),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None)
def test_compaction_preserves_order_and_zeroes_tail_and_scratch(
    num_layers: int,
    s_max: int,
    old_len: int,
    passes: int,
    seed: int,
) -> None:
    if old_len > s_max:
        old_len = s_max

    g = torch.Generator().manual_seed(seed)
    h_kv, d = 2, 8
    arena = torch.randn((num_layers, 2, s_max, h_kv, d), generator=g, dtype=torch.float16)
    scratch = torch.randn((num_layers, 2, s_max, h_kv, d), generator=g, dtype=torch.float16)
    keep_list = torch.randint(0, 2, (old_len,), generator=g, dtype=torch.uint8)
    expected_idx = torch.nonzero(keep_list != 0, as_tuple=False).squeeze(-1)
    new_len = int(expected_idx.numel())

    arena_before = arena.clone()
    tail_after_old = arena[:, :, old_len:, :].clone()

    _fallback.scrub_and_compact(arena, scratch, keep_list, new_len, passes=passes)

    # 1. Survivors keep exact order and exact raw bits.
    if new_len > 0:
        expected_surv = torch.index_select(arena_before[:, :, :old_len, :], 2, expected_idx)
        assert torch.equal(
            arena[:, :, :new_len, :].view(torch.uint8),
            expected_surv.view(torch.uint8),
        )

    # 2. Vacated arena tail [new_len, old_len) is all zero bytes.
    if new_len < old_len:
        assert (arena[:, :, new_len:old_len, :].view(torch.uint8) == 0).all()

    # 3. Used scratch region [0, old_len) is all zero bytes.
    assert (scratch[:, :, :old_len, :].view(torch.uint8) == 0).all()

    # 4. Slots >= old_len untouched.
    if old_len < s_max:
        assert torch.equal(
            arena[:, :, old_len:, :].view(torch.uint8),
            tail_after_old.view(torch.uint8),
        )

    # 5. verify_zero returns 0.
    out_cnt = torch.zeros(1, dtype=torch.int64)
    _fallback.verify_zero(arena, scratch, new_len, old_len, out_cnt)
    assert out_cnt.item() == 0


def test_fallback_validation_and_hash_consistency() -> None:
    arena = torch.randn((2, 2, 8, 2, 8), dtype=torch.float16)
    scratch = torch.zeros_like(arena)
    mask = torch.tensor([1, 0, 1, 1], dtype=torch.uint8)

    with pytest.raises(ValueError, match="passes"):
        _fallback.scrub_and_compact(arena, scratch, mask, 3, passes=2)

    with pytest.raises(ValueError, match="5D"):
        _fallback.scrub_and_compact(arena[0], scratch[0], mask, 3, passes=1)

    with pytest.raises(ValueError, match="Invalid bounds"):
        _fallback.scrub_and_compact(arena, scratch, mask, 5, passes=1)

    h1 = torch.empty((2, 2, 4), dtype=torch.int64)
    h2 = torch.empty((2, 2, 4), dtype=torch.int64)
    _fallback.hash_rows(arena, 0, 4, h1)
    _fallback.hash_rows(arena, 0, 4, h2)
    assert torch.equal(h1, h2)

    # Mutating a single byte must change that row's hash.
    arena_mut = arena.clone()
    arena_mut.view(torch.uint8)[0, 0, 2, 0, 0] ^= 0x01
    _fallback.hash_rows(arena_mut, 0, 4, h2)
    assert h1[0, 0, 2].item() != h2[0, 0, 2].item()
    assert h1[0, 0, 1].item() == h2[0, 0, 1].item()


def test_forensic_dump_cpu_raises() -> None:
    buf = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(NotImplementedError):
        _fallback.forensic_dump(1234, buf)
