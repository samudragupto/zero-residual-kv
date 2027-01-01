"""Base classes, Policy enum, ForensicProbe, and EvictionReport."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog


class Policy(str, Enum):
    """The evaluated KV-cache eviction policies (including no-eviction control P_none)."""

    NONE = "none"  # P_none (no eviction control)
    NAIVE_MASK = "naive_mask"  # P0
    NAIVE_DELETE = "naive_delete"  # P1
    ZRKV_SCRUB = "zrkv_scrub"  # P2
    ZRKV_SCRUB_REPAIR = "zrkv_scrub_repair"  # P3
    ORACLE = "oracle"  # P4


@dataclass
class ForensicProbe:
    """Recorded freed device/host buffer pointer retained BEFORE dropping reference (P1).

    Never call `torch.cuda.empty_cache()` while probes are active so caching-allocator
    segments remain mapped for forensic scanning.
    """

    dev_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    is_cuda: bool
    cpu_snapshot: torch.Tensor | None = None
    # Keep allocator segment mapped in Python tests ONLY if explicitly requested.
    label: str = "freed_kv_block"


@dataclass
class PolicyResult:
    """Internal result returned by a policy before residual scanning completes."""

    policy: Policy
    old_len: int
    new_len: int
    latency_ms: float
    rows_scrubbed: int
    repair_tokens: int = 0
    repair_latency_ms: float = 0.0
    forensic_probes: list[ForensicProbe] = field(default_factory=list)
    use_key_mask: bool = False
    peak_vram_mb: float = 0.0


@dataclass
class EvictionReport:
    """Public report returned by `Session.evict_pii(...)`."""

    policy: Policy
    latency_ms: float
    rows_scrubbed: int
    residual_rows: int
    freed_nonzero_bytes: int
    repair_tokens: int = 0
    repair_latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    old_len: int = 0
    new_len: int = 0
    scratch_residual_rows: int = 0
    probe_residual_rows: int = 0
    arena_tail_nonzero_bytes: int = 0
    scratch_nonzero_bytes: int = 0
    probe_nonzero_bytes: int = 0
    pii_slots_nonzero_bytes: int = 0
    passes: int = 1


class BasePolicy(ABC):
    """Interface implemented by all five eviction policies."""

    policy: Policy

    @abstractmethod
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
    ) -> PolicyResult: ...


def start_timer(device: torch.device) -> tuple[Any, float]:
    """Start a CUDA event timer (or perf_counter on CPU)."""
    import time

    if device.type == "cuda":
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        return ev_start, 0.0
    return None, time.perf_counter()


def stop_timer(device: torch.device, state: tuple[Any, float], sync: bool = True) -> float:
    """Stop timer and return elapsed ms. Sync happens ONLY during reporting."""
    import time

    ev_start, t0 = state
    if device.type == "cuda":
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_end.record()
        if sync:
            ev_end.synchronize()
        return float(ev_start.elapsed_time(ev_end))
    return (time.perf_counter() - t0) * 1000.0


def current_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    return 0.0
