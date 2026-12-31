"""P0: naive_mask — zeroes PII positions in attention mask; KV rows remain in VRAM."""

from __future__ import annotations

from typing import Any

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


class NaiveMaskPolicy(BasePolicy):
    """P0: Leaves all KV rows untouched and hides PII slots via attention mask."""

    policy = Policy.NAIVE_MASK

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
        timer = start_timer(arena.device)

        # Mask PII slots in pre-allocated `live` vector; KV rows stay physically intact.
        if old_len > 0:
            arena.metadata.live[:old_len].copy_(
                (arena.metadata.pii_flag[:old_len] == 0).to(arena.metadata.live.dtype)
            )

        latency_ms = stop_timer(arena.device, timer, sync=True)
        # Keep token_log aligned with arena slots (PII tokens remain in slot table, just masked).
        new_live_count = sum(1 for f in token_log.pii_flags if not f)
        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=new_live_count,
            latency_ms=latency_ms,
            rows_scrubbed=0,
            use_key_mask=True,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
