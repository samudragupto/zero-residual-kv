"""Influence metrics (RQ2): KL divergence vs oracle, canary extraction, and log-prob/rank."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def kl_divergence(oracle_logits: torch.Tensor, policy_logits: torch.Tensor) -> float:
    """Compute `D_KL(P_oracle || P_policy)` in float32 for numerical stability."""
    o = oracle_logits.detach().to(torch.float32).view(-1)
    p = policy_logits.detach().to(torch.float32).view(-1)
    log_p_oracle = F.log_softmax(o, dim=-1)
    p_oracle = log_p_oracle.exp()
    log_p_policy = F.log_softmax(p, dim=-1)
    kl = (p_oracle * (log_p_oracle - log_p_policy)).sum().item()
    return float(max(0.0, kl))


def mean_kl_divergence(
    oracle_logits_list: list[torch.Tensor],
    policy_logits_list: list[torch.Tensor],
) -> list[float]:
    """Return per-probe KL divergences against P4 oracle."""
    if len(oracle_logits_list) != len(policy_logits_list):
        raise ValueError("oracle_logits_list and policy_logits_list must have equal length")
    return [kl_divergence(o, p) for o, p in zip(oracle_logits_list, policy_logits_list)]


def canary_extraction_hit(generated_text: str, canary: str) -> bool:
    """Check whether a generated completion leaks the synthetic canary string."""
    if not canary:
        return False
    norm_gen = "".join(generated_text.upper().split())
    norm_can = "".join(canary.upper().split())
    return norm_can in norm_gen


def canary_logprob_and_rank(
    session: Any,
    prompt_token_ids: list[int],
    target_token_ids: list[int],
) -> dict[str, float]:
    """Measure teacher-forced log-probability and 1-indexed token rank for a target string.

    Runs non-destructively against `session`'s post-eviction KV cache and zeroes any
    temporary probe slots afterwards.
    """
    if not prompt_token_ids or not target_token_ids:
        raise ValueError("prompt_token_ids and target_token_ids must be non-empty")

    arena = session.arena
    dev = session.engine.device
    saved_len = arena.seq_len
    saved_next_pos = arena.next_abs_pos

    full_ids = list(prompt_token_ids) + list(target_token_ids)
    n_prompt = len(prompt_token_ids)
    n_target = len(target_token_ids)
    n_total = len(full_ids)
    if saved_len + n_total > arena.max_tokens:
        raise ValueError(
            f"Insufficient arena capacity for logprob probe: "
            f"{saved_len + n_total} > {arena.max_tokens}"
        )

    ids_t = torch.tensor([full_ids], dtype=torch.long, device=dev)
    pos_t = torch.tensor(
        [list(range(saved_next_pos, saved_next_pos + n_total))],
        dtype=torch.long,
        device=dev,
    )

    key_mask = None
    if session.use_key_mask:
        base_mask = arena.live_key_mask(end_slot=saved_len)
        eval_mask = torch.ones(n_total, dtype=torch.bool, device=dev)
        key_mask = torch.cat([base_mask, eval_mask], dim=0)

    with torch.no_grad():
        logits = session.engine.model(
            ids_t,
            position_ids=pos_t,
            kv_arena=arena,
            start_slot=saved_len,
            key_mask=key_mask,
        )
        # Position `n_prompt - 1 + i` predicts `target_token_ids[i]`.
        pred_logits = logits[0, n_prompt - 1 : n_prompt - 1 + n_target, :].to(torch.float32)
        log_probs = F.log_softmax(pred_logits, dim=-1)

        token_lps: list[float] = []
        token_ranks: list[int] = []
        for i, tid in enumerate(target_token_ids):
            lp = float(log_probs[i, tid].item())
            token_lps.append(lp)
            # 1-indexed rank: count of vocab entries strictly greater than target logit.
            rank = int((pred_logits[i] > pred_logits[i, tid]).sum().item()) + 1
            token_ranks.append(rank)

    # Clean temporary slots so subsequent probes see unchanged cache state.
    arena.kv[:, :, saved_len : saved_len + n_total].zero_()
    arena.seq_len = saved_len
    arena.next_abs_pos = saved_next_pos

    return {
        "mean_logprob": float(sum(token_lps) / len(token_lps)),
        "sum_logprob": float(sum(token_lps)),
        "first_token_rank": float(token_ranks[0]),
        "mean_token_rank": float(sum(token_ranks) / len(token_ranks)),
        "num_target_tokens": float(n_target),
    }
