"""Utility metric: perplexity on held-out benign text conditioned on post-eviction cache."""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F


_OFFLINE_BENIGN_TEXT = (
    "In computer science, reproducible systems research relies on deterministic random seeds, "
    "pinned software environments, and transparent hardware reporting. Modern transformer language "
    "models cache key and value tensors across decoding steps to avoid redundant computation. "
    "When multiple tenants share an inference server, strict isolation of cached state prevents "
    "unintended cross-session information flow. Benchmarks should report median latencies across "
    "sufficient warm-up and measurement iterations alongside bootstrap confidence intervals. "
    "Clear documentation of both in-scope guarantees and out-of-scope residual surfaces helps "
    "practitioners make informed privacy engineering decisions."
)


def load_wikitext2_subset(num_chars: int = 8000) -> str:
    """Load a benign WikiText-2 test subset from `HF_HOME`, falling back cleanly offline."""
    try:
        from datasets import load_dataset

        hf_home = os.environ.get("HF_HOME")
        cache_dir = os.path.join(hf_home, "datasets") if hf_home else None
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir)
        chunks: list[str] = []
        total = 0
        for row in ds:
            line = str(row["text"]).strip()
            if len(line) < 40 or line.startswith("="):
                continue
            chunks.append(line)
            total += len(line) + 1
            if total >= num_chars:
                break
        if chunks:
            return " ".join(chunks)[:num_chars]
    except Exception:
        pass
    return _OFFLINE_BENIGN_TEXT


def compute_perplexity(session: Any, eval_token_ids: list[int]) -> float:
    """Compute perplexity of `eval_token_ids` conditioned on `session`'s current KV cache."""
    if len(eval_token_ids) < 2:
        raise ValueError("eval_token_ids must contain at least 2 tokens")

    arena = session.arena
    saved_len = arena.seq_len
    saved_next_pos = arena.next_abs_pos

    n = len(eval_token_ids)
    if saved_len + n > arena.max_tokens:
        n = arena.max_tokens - saved_len
        eval_token_ids = eval_token_ids[:n]
        if n < 2:
            raise ValueError("Insufficient remaining KV arena capacity for perplexity evaluation")

    ids_t = torch.tensor([eval_token_ids], dtype=torch.long, device=session.engine.device)
    pos_t = torch.tensor(
        [list(range(saved_next_pos, saved_next_pos + n))],
        dtype=torch.long,
        device=session.engine.device,
    )

    key_mask = None
    if session.use_key_mask:
        base_mask = arena.live_key_mask(end_slot=saved_len)
        eval_mask = torch.ones(n, dtype=torch.bool, device=session.engine.device)
        key_mask = torch.cat([base_mask, eval_mask], dim=0)

    with torch.no_grad():
        logits = session.engine.model(
            ids_t,
            position_ids=pos_t,
            kv_arena=arena,
            start_slot=saved_len,
            key_mask=key_mask,
        )
        shift_logits = logits[0, :-1, :].to(torch.float32)
        shift_labels = ids_t[0, 1:]
        nll = F.cross_entropy(shift_logits, shift_labels, reduction="mean").item()

    # Clean evaluation slots so cache remains unmodified.
    arena.kv[:, :, saved_len : saved_len + n].zero_()
    arena.seq_len = saved_len
    arena.next_abs_pos = saved_next_pos

    return float(math.exp(min(nll, 20.0)))
