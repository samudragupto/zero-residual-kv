"""Influence metrics (RQ2): KL divergence vs oracle and canary extraction rate."""

from __future__ import annotations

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
