"""64-bit FNV-1a residual scanner ("memory-dump proof") over arena, scratch, and probes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from zrkv import _ops
from zrkv.cache.kv_arena import KVArena
from zrkv.policies.base import ForensicProbe


@dataclass
class ResidualReport:
    """Result of scanning arena, scratch buffer, and forensic freed-block probes."""

    residual_rows: int
    freed_nonzero_bytes: int
    arena_residual_rows: int
    scratch_residual_rows: int
    probe_residual_rows: int
    # Binary matrix [L, old_len] indicating whether K or V row hash matched PII set S.
    arena_residual_map: list[list[int]] = field(default_factory=list)


class ResidualScanner:
    """Tracks unique 64-bit FNV-1a hashes of PII K/V rows (never stores raw PII values).

    Because Layer-0 Value vectors (no RoPE) depend purely on token identity, shared
    benign tokens such as whitespace (`' '`) can collide identically across PII and
    non-PII positions. Scanning therefore evaluates against the unique fingerprint set
    `S_unique = H(pii_rows) \\ H(non_pii_rows)`.
    """

    def __init__(self) -> None:
        self.pii_hashes: set[int] = set()
        self.non_pii_hashes: set[int] = set()

    def clear(self) -> None:
        self.pii_hashes.clear()
        self.non_pii_hashes.clear()

    def _hash_slots(self, arena: KVArena, slots: list[int], target: set[int]) -> set[int]:
        if not slots:
            return set()
        added: set[int] = set()
        start = min(slots)
        end = max(slots) + 1
        out_h = torch.empty(
            (arena.num_layers, 2, end - start),
            dtype=torch.int64,
            device=arena.device,
        )
        _ops.hash_rows(arena.kv, start, end, out_h)
        h_np = out_h.detach().cpu().numpy()
        for slot in slots:
            rel = slot - start
            for val in h_np[:, :, rel].ravel():
                iv = int(val)
                target.add(iv)
                added.add(iv)
        return added

    def register_pii_rows(self, arena: KVArena, pii_slots: list[int]) -> set[int]:
        """Compute and record hashes for K and V rows of `pii_slots` across all layers."""
        return self._hash_slots(arena, pii_slots, self.pii_hashes)

    def register_non_pii_rows(self, arena: KVArena, non_pii_slots: list[int]) -> set[int]:
        """Record hashes for non-PII rows so shared Layer-0 V tokens do not false-positive."""
        return self._hash_slots(arena, non_pii_slots, self.non_pii_hashes)

    def unique_pii_hashes(self) -> set[int]:
        """Return PII row hashes that do not collide with benign non-PII rows."""
        return self.pii_hashes - self.non_pii_hashes

    def scan(
        self,
        arena: KVArena,
        forensic_probes: list[ForensicProbe] | None = None,
        new_len: int = 0,
        old_len: int = 0,
    ) -> ResidualReport:
        """Scan `arena.kv`, `arena.scratch`, and all freed-block `forensic_probes`."""
        scan_len = max(old_len, arena.seq_len)
        arena_residual = 0
        scratch_residual = 0
        probe_residual = 0
        freed_nz = 0
        residual_map: list[list[int]] = [[0] * scan_len for _ in range(arena.num_layers)]
        unique_pii = self.unique_pii_hashes()

        if scan_len > 0:
            # 1. Verify scrubbed regions (arena tail [new_len, old_len) and scratch [0, old_len)).
            if old_len > 0:
                _ops.verify_zero(
                    arena.kv,
                    arena.scratch,
                    min(new_len, old_len),
                    old_len,
                    arena.metadata.nonzero_count_buf,
                )
                freed_nz = int(arena.metadata.nonzero_count_buf.item())

            # 2. Hash arena rows [0, scan_len).
            arena_h = torch.empty(
                (arena.num_layers, 2, scan_len),
                dtype=torch.int64,
                device=arena.device,
            )
            _ops.hash_rows(arena.kv, 0, scan_len, arena_h)
            ah_np = arena_h.detach().cpu().numpy()

            # 3. Hash scratch rows [0, scan_len).
            scratch_h = torch.empty(
                (arena.num_layers, 2, scan_len),
                dtype=torch.int64,
                device=arena.device,
            )
            _ops.hash_rows(arena.scratch, 0, scan_len, scratch_h)
            sh_np = scratch_h.detach().cpu().numpy()

            if unique_pii:
                hash_arr = np.fromiter(unique_pii, dtype=np.int64, count=len(unique_pii))
                a_match = np.isin(ah_np, hash_arr)
                s_match = np.isin(sh_np, hash_arr)
                arena_residual = int(a_match.sum())
                scratch_residual = int(s_match.sum())
                # Collapse K/V axis -> [L, scan_len] for heatmap visualization.
                residual_map = a_match.any(axis=1).astype(int).tolist()

        # 4. Forensic probes over freed P1 allocator blocks (NEVER call empty_cache!).
        if forensic_probes and unique_pii:
            hash_arr = np.fromiter(unique_pii, dtype=np.int64, count=len(unique_pii))
            for probe in forensic_probes:
                if probe.nbytes <= 0 or len(probe.shape) != 5:
                    continue
                if probe.is_cuda and _ops.HAS_CUDA_EXT:
                    dumped = torch.empty(probe.nbytes, dtype=torch.uint8, device=arena.device)
                    _ops.forensic_dump(probe.dev_ptr, dumped)
                    view_t = dumped.view(probe.dtype).view(probe.shape)
                    p_len = probe.shape[2]
                    ph = torch.empty(
                        (probe.shape[0], probe.shape[1], p_len),
                        dtype=torch.int64,
                        device=arena.device,
                    )
                    _ops.hash_rows(view_t, 0, p_len, ph)
                    ph_np = ph.detach().cpu().numpy()
                elif probe.cpu_snapshot is not None:
                    snap = probe.cpu_snapshot
                    p_len = snap.shape[2]
                    ph = torch.empty(
                        (snap.shape[0], snap.shape[1], p_len),
                        dtype=torch.int64,
                        device="cpu",
                    )
                    _ops.hash_rows(snap, 0, p_len, ph)
                    ph_np = ph.numpy()
                else:
                    continue

                probe_residual += int(np.isin(ph_np, hash_arr).sum())

        total = arena_residual + scratch_residual + probe_residual
        return ResidualReport(
            residual_rows=total,
            freed_nonzero_bytes=freed_nz,
            arena_residual_rows=arena_residual,
            scratch_residual_rows=scratch_residual,
            probe_residual_rows=probe_residual,
            arena_residual_map=residual_map,
        )
