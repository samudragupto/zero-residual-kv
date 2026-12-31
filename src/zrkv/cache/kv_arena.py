"""Single contiguous FP16 KV-cache arena with post-RoPE storage and metadata."""

from __future__ import annotations

import torch

from zrkv.cache.metadata import SlotMetadata


class KVArena:
    """Contiguous KV cache buffer of shape `[L, 2, S_max, H_kv, D]`.

    Index 1 selects K (`0`) or V (`1`).
    A row is one token's K or V vector for one layer (`H_kv * D * dtype.itemsize` bytes).
    Keys are stored POST-RoPE at their absolute `position_ids`, so compaction
    never requires re-rotation.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_tokens: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (num_layers, 2, max_tokens, num_kv_heads, head_dim)
        self.kv = torch.zeros(shape, dtype=dtype, device=self.device)
        # Scratch buffer for fused scrub-and-compact; scrubbed in the same fused launch.
        self.scratch = torch.zeros(shape, dtype=dtype, device=self.device)

        # Pre-allocated index buffer for zero-alloc metadata compaction.
        self.idx_buf = torch.zeros(max_tokens, dtype=torch.int64, device=self.device)
        self.metadata = SlotMetadata(max_tokens=max_tokens, device=self.device)

        self.seq_len: int = 0
        self.next_abs_pos: int = 0

    @property
    def row_bytes(self) -> int:
        """Bytes in a single K or V row for one layer and one token."""
        return self.num_kv_heads * self.head_dim * self.kv.element_size()

    @property
    def nbytes(self) -> int:
        """Total byte footprint of the KV arena (excluding scratch)."""
        return int(self.kv.numel() * self.kv.element_size())

    @property
    def total_nbytes(self) -> int:
        """Total byte footprint including both arena and scratch buffer."""
        return self.nbytes * 2

    def write_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_slot: int,
    ) -> None:
        """Write `[T, H_kv, D]` post-RoPE K and V vectors into `kv[layer_idx]`."""
        t_len = k.shape[0]
        end_slot = start_slot + t_len
        if end_slot > self.max_tokens:
            raise ValueError(
                f"KVArena overflow: end_slot={end_slot} > max_tokens={self.max_tokens}"
            )
        self.kv[layer_idx, 0, start_slot:end_slot].copy_(k.to(self.dtype))
        self.kv[layer_idx, 1, start_slot:end_slot].copy_(v.to(self.dtype))

    def live_kv_view(
        self,
        layer_idx: int,
        end_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy views `(k, v)` of shape `[1, H_kv, end_slot, D]`."""
        stop = self.seq_len if end_slot is None else end_slot
        k_view = self.kv[layer_idx, 0, :stop].transpose(0, 1).unsqueeze(0)
        v_view = self.kv[layer_idx, 1, :stop].transpose(0, 1).unsqueeze(0)
        return k_view, v_view

    def commit_tokens(
        self,
        num_tokens: int,
        tenant_id: int,
        session_id: int,
        pii_flags: list[int] | torch.Tensor,
        abs_positions: list[int] | torch.Tensor | None = None,
    ) -> int:
        """Commit metadata for newly written tokens starting at `self.seq_len`."""
        start_slot = self.seq_len
        end_slot = start_slot + num_tokens
        if end_slot > self.max_tokens:
            raise ValueError(
                f"KVArena overflow committing {num_tokens} tokens "
                f"(seq_len={self.seq_len}, max_tokens={self.max_tokens})"
            )

        if abs_positions is None:
            pos_t = torch.arange(
                self.next_abs_pos,
                self.next_abs_pos + num_tokens,
                dtype=torch.int32,
                device=self.device,
            )
            self.next_abs_pos += num_tokens
        else:
            pos_t = torch.as_tensor(abs_positions, dtype=torch.int32, device=self.device)
            if pos_t.numel() > 0:
                self.next_abs_pos = max(self.next_abs_pos, int(pos_t.max().item()) + 1)

        flags_t = torch.as_tensor(pii_flags, dtype=torch.uint8, device=self.device)
        self.metadata.write_range(
            start_slot=start_slot,
            end_slot=end_slot,
            tenant_id=tenant_id,
            session_id=session_id,
            abs_positions=pos_t,
            pii_flags=flags_t,
        )
        self.seq_len = end_slot
        return start_slot

    def live_key_mask(self, end_slot: int | None = None) -> torch.Tensor:
        """Return boolean view of `metadata.live[:stop]` for masked attention (P0)."""
        stop = self.seq_len if end_slot is None else end_slot
        return self.metadata.live[:stop] != 0

    def reset(self, scrub: bool = True) -> None:
        """Reset arena pointers and optionally zero both `kv` and `scratch`."""
        if scrub:
            self.kv.zero_()
            self.scratch.zero_()
        self.metadata.reset()
        self.idx_buf.zero_()
        self.seq_len = 0
        self.next_abs_pos = 0
