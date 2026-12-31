"""CUDA-event latency benchmarking, TTFT, and decode throughput measurement."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import torch


def benchmark_cuda_fn(
    fn: Callable[[], Any],
    warmup: int = 20,
    iters: int = 100,
    device: str | torch.device = "cuda",
) -> dict[str, float]:
    """Time `fn` using CUDA events (20 warmup, median of 100 runs by default)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()

    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize(dev)

    samples_ms: list[float] = []
    if is_cuda:
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            ev_start.record()
            fn()
            ev_end.record()
            ev_end.synchronize()
            samples_ms.append(float(ev_start.elapsed_time(ev_end)))
        peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_vram_mb = 0.0

    samples_sorted = sorted(samples_ms)
    n = len(samples_sorted)
    p25 = samples_sorted[int(0.25 * (n - 1))]
    p75 = samples_sorted[int(0.75 * (n - 1))]
    p95 = samples_sorted[int(0.95 * (n - 1))]

    return {
        "median_ms": float(statistics.median(samples_sorted)),
        "mean_ms": float(statistics.fmean(samples_sorted)),
        "std_ms": float(statistics.stdev(samples_sorted)) if n > 1 else 0.0,
        "iqr_ms": float(p75 - p25),
        "p95_ms": float(p95),
        "min_ms": float(samples_sorted[0]),
        "max_ms": float(samples_sorted[-1]),
        "peak_vram_mb": peak_vram_mb,
        "iters": float(iters),
        "warmup": float(warmup),
    }


def measure_ttft_and_decode(
    session: Any,
    prompt_token_ids: list[int],
    decode_tokens: int = 32,
) -> dict[str, float]:
    """Measure time-to-first-token (ms) and steady-state decode throughput (tokens/s)."""
    dev = session.engine.device
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()

    saved_len = session.arena.seq_len
    saved_next_pos = session.arena.next_abs_pos
    base_mask = (
        session.arena.live_key_mask(end_slot=saved_len).clone() if session.use_key_mask else None
    )

    n_prompt = len(prompt_token_ids)
    ids_p = torch.tensor([prompt_token_ids], dtype=torch.long, device=dev)
    pos_p = torch.tensor(
        [list(range(saved_next_pos, saved_next_pos + n_prompt))], dtype=torch.long, device=dev
    )

    km_p = (
        torch.cat([base_mask, torch.ones(n_prompt, dtype=torch.bool, device=dev)])
        if base_mask is not None
        else None
    )

    if is_cuda:
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev0.record()
    else:
        t0 = time.perf_counter()

    with torch.no_grad():
        logits = session.engine.model(
            ids_p,
            position_ids=pos_p,
            kv_arena=session.arena,
            start_slot=saved_len,
            key_mask=km_p,
        )
        next_tok = int(logits[0, -1].argmax().item())

    if is_cuda:
        ev1.record()
    else:
        t1 = time.perf_counter()

    cur_slot = saved_len + n_prompt
    cur_pos = saved_next_pos + n_prompt
    extra = n_prompt
    with torch.no_grad():
        for _ in range(decode_tokens):
            extra += 1
            km = (
                torch.cat([base_mask, torch.ones(extra, dtype=torch.bool, device=dev)])
                if base_mask is not None
                else None
            )
            ids_d = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
            pos_d = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
            logits = session.engine.model(
                ids_d, position_ids=pos_d, kv_arena=session.arena, start_slot=cur_slot, key_mask=km
            )
            next_tok = int(logits[0, -1].argmax().item())
            cur_slot += 1
            cur_pos += 1

    if is_cuda:
        ev2.record()
        ev2.synchronize()
        ttft_ms = float(ev0.elapsed_time(ev1))
        decode_ms = float(ev1.elapsed_time(ev2))
    else:
        t2 = time.perf_counter()
        ttft_ms = (t1 - t0) * 1000.0
        decode_ms = (t2 - t1) * 1000.0

    # Clean up temporary probe tokens.
    session.arena.kv[:, :, saved_len:cur_slot].zero_()
    session.arena.seq_len = saved_len
    session.arena.next_abs_pos = saved_next_pos

    tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "decode_tok_per_s": float(tps),
    }
