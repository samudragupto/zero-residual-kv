"""P3: zrkv_scrub_repair — P2 plus causal suffix recomputation with gap-preserving RoPE."""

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


class ZRKVRepairPolicy(BasePolicy):
    """P3: Fused scrub of suffix `[p, old_len)` followed by causal recomputation.

    Let `p` be the first PII token index.
    - Prefix `[0, p)` is causally independent of PII and kept intact.
    - All suffix rows `[p, old_len)` are physically scrubbed FIRST (arena tail + scratch).
    - Surviving non-PII suffix tokens (`>= p`) are then recomputed attending only to
      the clean prefix `[0, p)` and earlier clean suffix tokens, retaining their
      original gap-preserving absolute `position_ids`.
    """

    policy = Policy.ZRKV_SCRUB_REPAIR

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
        first_pii = token_log.first_pii_index()

        if first_pii is None or old_len == 0:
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

        p = first_pii
        # Surviving non-PII suffix tokens (preserving their original absolute positions).
        suffix_tokens: list[int] = []
        suffix_pos: list[int] = []
        for i in range(p, old_len):
            if not token_log.pii_flags[i]:
                suffix_tokens.append(token_log.token_ids[i])
                suffix_pos.append(token_log.abs_positions[i])

        if max_repair_tokens is not None:
            suffix_tokens = suffix_tokens[: max(0, max_repair_tokens)]
            suffix_pos = suffix_pos[: max(0, max_repair_tokens)]

        # Step 1: Scrub ENTIRE old suffix `[p, old_len)` BEFORE any recomputation.
        keep_mask_view = arena.metadata.keep_mask_buf[:old_len]
        if p > 0:
            keep_mask_view[:p].fill_(1)
        keep_mask_view[p:old_len].fill_(0)
        rows_scrubbed = (old_len - p) * arena.num_layers * 2

        scrub_timer = start_timer(arena.device)
        _ops.scrub_and_compact(arena.kv, arena.scratch, keep_mask_view, p, passes)
        scrub_ms = stop_timer(arena.device, scrub_timer, sync=True)

        arena.metadata.clear_range(p, old_len)
        arena.seq_len = p
        token_log.clear_suffix(p)

        # Step 2: Recompute clean suffix tokens attending to clean prefix `[0, p)`.
        repair_tokens = len(suffix_tokens)
        repair_ms = 0.0
        if repair_tokens > 0:
            repair_timer = start_timer(arena.device)
            ids_t = torch.tensor([suffix_tokens], dtype=torch.long, device=arena.device)
            pos_t = torch.tensor([suffix_pos], dtype=torch.long, device=arena.device)
            with torch.no_grad():
                _ = model(ids_t, position_ids=pos_t, kv_arena=arena, start_slot=p)
            repair_ms = stop_timer(arena.device, repair_timer, sync=True)

            arena.commit_tokens(
                num_tokens=repair_tokens,
                tenant_id=tenant_id,
                session_id=session_id,
                pii_flags=[0] * repair_tokens,
                abs_positions=suffix_pos,
            )
            token_log.append(
                new_token_ids=suffix_tokens,
                new_abs_positions=suffix_pos,
                new_pii_flags=[0] * repair_tokens,
            )

        return PolicyResult(
            policy=self.policy,
            old_len=old_len,
            new_len=arena.seq_len,
            latency_ms=scrub_ms + repair_ms,
            rows_scrubbed=rows_scrubbed,
            repair_tokens=repair_tokens,
            repair_latency_ms=repair_ms,
            use_key_mask=False,
            peak_vram_mb=current_peak_vram_mb(arena.device),
        )
