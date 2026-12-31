"""P1: naive_delete — index_select compaction; old buffer freed with NO overwrite."""

from __future__ import annotations

from typing import Any

import torch

from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog
from zrkv.policies.base import (
    BasePolicy,
    ForensicProbe,
    Policy,
    PolicyResult,
    current_peak_vram_mb,
    start_timer,
    stop_timer,
)


class NaiveDeletePolicy(BasePolicy):
    """P1: Allocates a compacted KV buffer via `index_select` and frees the old one.

    The old buffer is NOT overwritten before release. On CUDA, we record its raw
    `data_ptr()` prior to freeing so the forensic residual scanner can inspect the
    unscrubbed caching-allocator block (without calling `empty_cache()`).
    """

    policy = Policy.NAIVE_DELETE

    def evict(
        self,
        model: Any,
        arena: KVArena,
        token_log: HostTokenLog,
        tenant_id: int,
        session_id: int,
        passes: int = 1,
        max_repair_tokens: int | None = None,
        record_probe: bool = True,
    ) -> PolicyResult:
        old_len = arena.seq_len
        keep_mask_py = [not bool(f) for f in token_log.pii_flags[:old_len]]
        new_len = sum(keep_mask_py)

        # Standalone un-scrubbed allocation simulating standard PyTorch KV replacement.
        old_copy = arena.kv[:, :, :old_len].clone() if old_len > 0 else None
        probes: list[ForensicProbe] = []

        timer = start_timer(arena.device)
        if old_copy is not None:
            keep_idx = torch.nonzero(
                arena.metadata.pii_flag[:old_len] == 0, as_tuple=False
            ).squeeze(-1)
            # Standard PyTorch-native erase: new allocation via index_select, copy, zero tail omitted.
            compacted = torch.index_select(old_copy, 2, keep_idx)
            if record_probe:
                probes.append(
                    ForensicProbe(
                        dev_ptr=int(old_copy.data_ptr()),
                        shape=tuple(old_copy.shape),
                        dtype=old_copy.dtype,
                        nbytes=int(old_copy.numel() * old_copy.element_size()),
                        is_cuda=bool(old_copy.is_cuda),
                        cpu_snapshot=(old_copy.detach().clone() if not old_copy.is_cuda else None),
                        label="p1_freed_old_kv",
                    )
                )
            # Overwrite only live prefix inside arena; vacated tail NOT scrubbed!
            if new_len > 0:
                arena.kv[:, :, :new_len].copy_(compacted)
                arena.idx_buf[:new_len].copy_(keep_idx)
            # Deliberately release `old_copy` and `compacted` without zeroing them.
            del compacted
            del old_copy

        latency_ms = stop_timer(arena.device, timer, sync=True)

        # Compact metadata (only live prefix indices).
        if new_len > 0:
            idx = arena.idx_buf[:new_len]
            for arr in (
                arena.metadata.tenant_id,
                arena.metadata.session_id,
                arena.metadata.abs_pos,
            ):
                tmp = torch.index_select(arr[:old_len], 0, idx)
                arr[:new_len].copy_(tmp)
            for arr in (arena.metadata.pii_flag, arena.metadata.live):
                tmp = torch.index_select(arr[:old_len], 0, idx)
                arr[:new_len].copy_(tmp)
        arena.metadata.clear_range(new_len, old_len)
        arena.seq_len = new_len
        token_log.compact_by_mask(keep_mask_py)

        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=new_len,
            latency_ms=latency_ms,
            rows_scrubbed=0,
            forensic_probes=probes,
            use_key_mask=False,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
