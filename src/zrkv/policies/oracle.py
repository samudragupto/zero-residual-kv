"""P4: oracle — full scrub + fresh recomputation on PII-free sequence with gap positions."""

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


class OraclePolicy(BasePolicy):
    """P4: Gold-standard full recomputation from scratch on the PII-free tokens.

    Uses the exact same gap-preserving absolute `position_ids` as P3 so logit/KL
    comparisons isolate residual influence rather than RoPE shift artifacts.
    """

    policy = Policy.ORACLE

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
        clean_tokens = [
            t for t, f in zip(token_log.token_ids[:old_len], token_log.pii_flags[:old_len]) if not f
        ]
        clean_pos = [
            p
            for p, f in zip(token_log.abs_positions[:old_len], token_log.pii_flags[:old_len])
            if not f
        ]

        rows_scrubbed = old_len * arena.num_layers * 2
        timer = start_timer(arena.device)

        if old_len > 0:
            keep_mask_view = arena.metadata.keep_mask_buf[:old_len]
            keep_mask_view.zero_()
            _ops.scrub_and_compact(arena.kv, arena.scratch, keep_mask_view, 0, passes)

        arena.metadata.clear_range(0, old_len)
        arena.seq_len = 0
        token_log.clear()

        repair_tokens = len(clean_tokens)
        if repair_tokens > 0:
            ids_t = torch.tensor([clean_tokens], dtype=torch.long, device=arena.device)
            pos_t = torch.tensor([clean_pos], dtype=torch.long, device=arena.device)
            with torch.no_grad():
                _ = model(ids_t, position_ids=pos_t, kv_arena=arena, start_slot=0)
            arena.commit_tokens(
                num_tokens=repair_tokens,
                tenant_id=tenant_id,
                session_id=session_id,
                pii_flags=[0] * repair_tokens,
                abs_positions=clean_pos,
            )
            token_log.append(
                new_token_ids=clean_tokens,
                new_abs_positions=clean_pos,
                new_pii_flags=[0] * repair_tokens,
            )

        total_ms = stop_timer(arena.device, timer, sync=True)
        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=arena.seq_len,
            latency_ms=total_ms,
            rows_scrubbed=rows_scrubbed,
            repair_tokens=repair_tokens,
            repair_latency_ms=total_ms,
            use_key_mask=False,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
