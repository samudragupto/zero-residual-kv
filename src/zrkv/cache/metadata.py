"""Device-side per-slot metadata and host-side redacted token/PII span logs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch


def hash_text(text: str) -> str:
    """Return a short SHA-256 hex digest for safe logging without raw PII."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def redact_text(text: str, spans: list[tuple[int, int, str]] | None = None) -> str:
    """Redact character spans from `text`, or mask the entire string if spans are omitted."""
    if not spans:
        return f"<REDACTED len={len(text)} sha256={hash_text(text)}>"
    # Sort descending so replacements do not shift earlier offsets.
    chars = text
    for start, end, label in sorted(spans, key=lambda s: s[0], reverse=True):
        s = max(0, min(start, len(chars)))
        e = max(s, min(end, len(chars)))
        chars = f"{chars[:s]}[SYNTHETIC_{label}]{chars[e:]}"
    return chars


@dataclass
class PIISpan:
    """Token-level PII span tracked on host with safe redacted representation."""

    start_tok: int
    end_tok: int
    label: str
    sha256_hash: str
    redacted_preview: str = ""

    def __post_init__(self) -> None:
        if not self.redacted_preview:
            self.redacted_preview = f"[SYNTHETIC_{self.label}:sha256={self.sha256_hash[:8]}]"

    def to_log_dict(self) -> dict[str, str | int]:
        return {
            "start_tok": self.start_tok,
            "end_tok": self.end_tok,
            "label": self.label,
            "sha256": self.sha256_hash,
            "preview": self.redacted_preview,
        }

    def __repr__(self) -> str:
        return (
            f"PIISpan(start_tok={self.start_tok}, end_tok={self.end_tok}, "
            f"label={self.label!r}, preview={self.redacted_preview!r})"
        )


@dataclass
class SlotMetadata:
    """Pre-allocated device-side metadata buffers of length `max_tokens`.

    Keeping scratch buffers pre-allocated ensures `evict()` performs zero
    device tensor allocations on the hot path.
    """

    max_tokens: int
    device: torch.device

    tenant_id: torch.Tensor = field(init=False)
    session_id: torch.Tensor = field(init=False)
    abs_pos: torch.Tensor = field(init=False)
    pii_flag: torch.Tensor = field(init=False)
    live: torch.Tensor = field(init=False)

    # Pre-allocated hot-path scratch buffers (never allocated inside evict()).
    keep_mask_buf: torch.Tensor = field(init=False)
    tmp_int32_buf: torch.Tensor = field(init=False)
    tmp_uint8_buf: torch.Tensor = field(init=False)
    nonzero_count_buf: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        s = self.max_tokens
        dev = self.device
        self.tenant_id = torch.zeros(s, dtype=torch.int32, device=dev)
        self.session_id = torch.zeros(s, dtype=torch.int32, device=dev)
        self.abs_pos = torch.zeros(s, dtype=torch.int32, device=dev)
        self.pii_flag = torch.zeros(s, dtype=torch.uint8, device=dev)
        self.live = torch.zeros(s, dtype=torch.uint8, device=dev)

        self.keep_mask_buf = torch.zeros(s, dtype=torch.uint8, device=dev)
        self.tmp_int32_buf = torch.zeros(s, dtype=torch.int32, device=dev)
        self.tmp_uint8_buf = torch.zeros(s, dtype=torch.uint8, device=dev)
        self.nonzero_count_buf = torch.zeros(1, dtype=torch.int64, device=dev)

    def write_range(
        self,
        start_slot: int,
        end_slot: int,
        tenant_id: int,
        session_id: int,
        abs_positions: torch.Tensor,
        pii_flags: torch.Tensor,
    ) -> None:
        """Populate metadata for slots `[start_slot, end_slot)`."""
        n = end_slot - start_slot
        if n <= 0:
            return
        self.tenant_id[start_slot:end_slot].fill_(tenant_id)
        self.session_id[start_slot:end_slot].fill_(session_id)
        self.abs_pos[start_slot:end_slot].copy_(
            abs_positions.to(dtype=torch.int32, device=self.device)
        )
        self.pii_flag[start_slot:end_slot].copy_(
            pii_flags.to(dtype=torch.uint8, device=self.device)
        )
        self.live[start_slot:end_slot].fill_(1)

    def compact_inplace(self, keep_indices: torch.Tensor, old_len: int, new_len: int) -> None:
        """Compact metadata arrays in-place using pre-allocated scratch buffers."""
        if new_len > 0:
            idx = keep_indices[:new_len]
            for arr in (self.tenant_id, self.session_id, self.abs_pos):
                torch.index_select(arr[:old_len], 0, idx, out=self.tmp_int32_buf[:new_len])
                arr[:new_len].copy_(self.tmp_int32_buf[:new_len])
            for arr in (self.pii_flag, self.live):
                torch.index_select(arr[:old_len], 0, idx, out=self.tmp_uint8_buf[:new_len])
                arr[:new_len].copy_(self.tmp_uint8_buf[:new_len])
        if new_len < old_len:
            self.tenant_id[new_len:old_len].zero_()
            self.session_id[new_len:old_len].zero_()
            self.abs_pos[new_len:old_len].zero_()
            self.pii_flag[new_len:old_len].zero_()
            self.live[new_len:old_len].zero_()
            self.tmp_int32_buf[:old_len].zero_()
            self.tmp_uint8_buf[:old_len].zero_()

    def clear_range(self, start_slot: int, end_slot: int) -> None:
        if end_slot <= start_slot:
            return
        self.tenant_id[start_slot:end_slot].zero_()
        self.session_id[start_slot:end_slot].zero_()
        self.abs_pos[start_slot:end_slot].zero_()
        self.pii_flag[start_slot:end_slot].zero_()
        self.live[start_slot:end_slot].zero_()

    def reset(self) -> None:
        self.tenant_id.zero_()
        self.session_id.zero_()
        self.abs_pos.zero_()
        self.pii_flag.zero_()
        self.live.zero_()
        self.keep_mask_buf.zero_()
        self.tmp_int32_buf.zero_()
        self.tmp_uint8_buf.zero_()
        self.nonzero_count_buf.zero_()


@dataclass
class HostTokenLog:
    """Host-side record of token IDs, absolute positions, and redacted PII spans."""

    token_ids: list[int] = field(default_factory=list)
    abs_positions: list[int] = field(default_factory=list)
    pii_flags: list[int] = field(default_factory=list)
    pii_spans: list[PIISpan] = field(default_factory=list)

    def append(
        self,
        new_token_ids: list[int],
        new_abs_positions: list[int],
        new_pii_flags: list[int],
        new_spans: list[PIISpan] | None = None,
    ) -> None:
        self.token_ids.extend(new_token_ids)
        self.abs_positions.extend(new_abs_positions)
        self.pii_flags.extend(new_pii_flags)
        if new_spans:
            self.pii_spans.extend(new_spans)

    def first_pii_index(self) -> int | None:
        for i, flag in enumerate(self.pii_flags):
            if flag:
                return i
        return None

    def compact_by_mask(self, keep_mask: list[bool]) -> None:
        self.token_ids = [t for t, k in zip(self.token_ids, keep_mask) if k]
        self.abs_positions = [p for p, k in zip(self.abs_positions, keep_mask) if k]
        self.pii_flags = [f for f, k in zip(self.pii_flags, keep_mask) if k]
        # Clear evicted PII span entries safely.
        if not any(self.pii_flags):
            self.pii_spans.clear()

    def clear_suffix(self, start_idx: int) -> None:
        del self.token_ids[start_idx:]
        del self.abs_positions[start_idx:]
        del self.pii_flags[start_idx:]
        self.pii_spans = [s for s in self.pii_spans if s.end_tok <= start_idx]

    def clear(self) -> None:
        self.token_ids.clear()
        self.abs_positions.clear()
        self.pii_flags.clear()
        self.pii_spans.clear()

    def summary_for_log(self) -> dict[str, object]:
        """Return a PII-safe summary suitable for INFO-level logging."""
        return {
            "num_tokens": len(self.token_ids),
            "num_pii_tokens": sum(self.pii_flags),
            "num_pii_spans": len(self.pii_spans),
            "spans": [s.to_log_dict() for s in self.pii_spans],
        }
