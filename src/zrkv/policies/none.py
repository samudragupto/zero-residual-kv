"""P_none: no eviction baseline — PII remains unmasked, uncompacted, and unscrubbed."""

from __future__ import annotations

from typing import Any

from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog
from zrkv.policies.base import BasePolicy, Policy, PolicyResult, current_peak_vram_mb


class NonePolicy(BasePolicy):
    """P_none: Control baseline with zero eviction (full PII context retained)."""

    policy = Policy.NONE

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
        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=old_len,
            latency_ms=0.0,
            rows_scrubbed=0,
            repair_tokens=0,
            repair_latency_ms=0.0,
            use_key_mask=False,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
