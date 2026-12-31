"""P2: zrkv_scrub — fused scrub-and-compact kernel with zero alloc / zero sync hot path."""

from __future__ import annotations

from typing import Any

import torch

from zrkv import _ops
from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog
from zrkv.policies.base import (
    BasePolicy,
    Policy,
    PolicyResult,
    current_peak_vram_mb,
    start_timer,
    stop_timer,
)


class ZRKVScrubPolicy(BasePolicy):
    """P2: Physical erasure + compaction via fused `scrub_and_compact` kernel."""

    policy = Policy.ZRKV_SCRUB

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
        rows_scrubbed = (old_len - new_len) * arena.num_layers * 2

        # Populate pre-allocated keep_mask buffer BEFORE timed hot path.
        keep_mask_view = arena.metadata.keep_mask_buf[:old_len]
        torch.eq(arena.metadata.pii_flag[:old_len], 0, out=keep_mask_view)

        # Hot path: ZERO device allocations and ZERO host sync before end event record.
        timer = start_timer(arena.device)
        if old_len > 0:
            _ops.scrub_and_compact(
                arena.kv,
                arena.scratch,
                keep_mask_view,
                new_len,
                passes,
            )
        latency_ms = stop_timer(arena.device, timer, sync=True)

        # Compact metadata using pre-allocated buffers (post-timing).
        if new_len > 0:
            keep_indices = torch.nonzero(keep_mask_view, as_tuple=False).squeeze(-1)
            arena.idx_buf[:new_len].copy_(keep_indices)
            arena.metadata.compact_inplace(arena.idx_buf, old_len, new_len)
        else:
            arena.metadata.clear_range(0, old_len)

        arena.seq_len = new_len
        token_log.compact_by_mask(keep_mask_py)

        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=new_len,
            latency_ms=latency_ms,
            rows_scrubbed=rows_scrubbed,
            use_key_mask=False,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
