"""Minimal Qwen2 forward pass with explicit absolute RoPE positions and GQA.

Designed for zero-residual KV-cache experiments:
- RMSNorm (eps 1e-6), RoPE (theta 1e6), GQA attention via SDPA, SwiGLU MLP.
- Biases on Q, K, V projections; no bias on O or MLP projections.
- Supports tied or untied input/output embeddings.
- Keys are stored POST-RoPE at their absolute `position_ids` so removing rows
  never requires re-rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVCacheLike(Protocol):
    """Protocol implemented by KVArena for zero-copy KV storage."""

    def write_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_slot: int,
    ) -> None: ...

    def live_kv_view(
        self,
        layer_idx: int,
        end_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class Qwen2Config:
    """Configuration subset needed for Qwen2 / Qwen2.5 causal LM inference."""

    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    head_dim: int | None = None

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) not divisible by "
                    f"num_attention_heads ({self.num_attention_heads})"
                )
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) not divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_hf_dict(cls, data: dict[str, Any]) -> Qwen2Config:
        """Build a Qwen2Config from a HuggingFace `config.json` dictionary."""
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            head_dim=(int(data["head_dim"]) if data.get("head_dim") is not None else None),
        )


class Qwen2RMSNorm(nn.Module):
    """RMSNorm computed in float32 for numerical parity with HuggingFace."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_norm.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input for NeoX-style RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: `[B, H_q, T, D]`
        k: `[B, H_kv, T, D]`
        cos: `[B, 1, T, D]`
        sin: `[B, 1, T, D]`
    """
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen2RotaryEmbedding(nn.Module):
    """Precomputed RoPE inverse frequencies supporting arbitrary position_ids.

    `inv_freq` is ALWAYS kept in float32 (even when the model is cast to FP16)
    to preserve parity with HuggingFace across high `rope_theta` frequencies.
    """

    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, theta: float = 1_000_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Qwen2RotaryEmbedding:
        # Discover target device without casting inv_freq through float16.
        target_dev = fn(torch.empty(0, device=self.inv_freq.device)).device
        self.inv_freq = self.inv_freq.to(device=target_dev, dtype=torch.float32)
        return self

    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(cos, sin)` of shape `[B, 1, T, D]` for arbitrary `position_ids [B, T]`."""
        inv_freq_exp = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        pos_exp = position_ids.to(device=self.inv_freq.device)[:, None, :].float()
        device_type = self.inv_freq.device.type if self.inv_freq.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_exp @ pos_exp).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().unsqueeze(1)
            sin = emb.sin().unsqueeze(1)
        return cos.to(dtype), sin.to(dtype)


class Qwen2Attention(nn.Module):
    """Grouped-query attention with QKV biases, post-RoPE KV caching, and SDPA."""

    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        assert config.head_dim is not None
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_arena: KVCacheLike | None = None,
        start_slot: int = 0,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)

        q = q.transpose(1, 2)  # [B, H_q, T, D]
        k = k.transpose(1, 2)  # [B, H_kv, T, D]
        v = v.transpose(1, 2)  # [B, H_kv, T, D]

        # Apply RoPE BEFORE caching K so keys are stored post-RoPE at absolute position.
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_arena is not None:
            if bsz != 1:
                raise ValueError(f"KVArena supports batch size 1, got {bsz}")
            # Write `[T, H_kv, D]` contiguously into arena at `start_slot`.
            kv_arena.write_kv(
                self.layer_idx,
                k[0].transpose(0, 1).contiguous(),
                v[0].transpose(0, 1).contiguous(),
                start_slot=start_slot,
            )
            k_full, v_full = kv_arena.live_kv_view(self.layer_idx, end_slot=start_slot + q_len)
        else:
            k_full, v_full = k, v

        kv_len = k_full.shape[2]
        scale = self.head_dim**-0.5

        attn_mask: torch.Tensor | None = None
        is_causal = False
        use_enable_gqa = False

        if key_mask is not None:
            # key_mask: bool tensor [kv_len] where True = attend, False = mask out (e.g. P0).
            if key_mask.dtype != torch.bool:
                key_mask_bool = key_mask.to(torch.bool)
            else:
                key_mask_bool = key_mask
            key_keep = key_mask_bool[:kv_len].view(1, 1, 1, kv_len)
            if q_len == 1:
                attn_mask = key_keep.expand(bsz, 1, 1, kv_len)
            else:
                q_pos = torch.arange(start_slot, start_slot + q_len, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                causal = k_pos <= q_pos
                attn_mask = causal.view(1, 1, q_len, kv_len) & key_keep
            # Prevent NaN in softmax if a row is fully masked.
            all_masked = ~attn_mask.any(dim=-1, keepdim=True)
            if all_masked.any():
                attn_mask = attn_mask | all_masked
        elif q_len > 1:
            if start_slot == 0 and kv_len == q_len:
                is_causal = True
                use_enable_gqa = self.num_kv_groups > 1 and q.is_cuda
            else:
                q_pos = torch.arange(start_slot, start_slot + q_len, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                attn_mask = (k_pos <= q_pos).view(1, 1, q_len, kv_len)

        if use_enable_gqa:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=None,
                dropout_p=0.0,
                scale=scale,
                is_causal=True,
                enable_gqa=True,
            )
        else:
            # Expand KV heads for GQA.
            if self.num_kv_groups > 1:
                k_attn = k_full.repeat_interleave(self.num_kv_groups, dim=1)
                v_attn = v_full.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_attn = k_full
                v_attn = v_full
            attn_out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=attn_mask,
                dropout_p=0.0,
                scale=scale,
                is_causal=is_causal,
            )
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        )
        out: torch.Tensor = self.o_proj(attn_out)
        return out


class Qwen2MLP(nn.Module):
    """SwiGLU MLP without biases."""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


class Qwen2DecoderLayer(nn.Module):
    """Single pre-norm Qwen2 transformer decoder block."""

    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = Qwen2Attention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_arena: KVCacheLike | None = None,
        start_slot: int = 0,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            cos=cos,
            sin=sin,
            kv_arena=kv_arena,
            start_slot=start_slot,
            key_mask=key_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        out: torch.Tensor = hidden_states
        return out


class Qwen2Model(nn.Module):
    """Minimal standalone Qwen2 causal language model."""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        assert config.head_dim is not None
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config.head_dim, theta=config.rope_theta)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self) -> None:
        """Tie input token embedding and output LM head weights."""
        self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_arena: KVCacheLike | None = None,
        start_slot: int = 0,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run forward pass and return logits `[B, T, vocab_size]`."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            position_ids = (
                torch.arange(start_slot, start_slot + seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
        elif position_ids.shape != (bsz, seq_len):
            raise ValueError(
                f"position_ids shape {tuple(position_ids.shape)} does not match "
                f"input_ids shape {(bsz, seq_len)}"
            )

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, dtype=hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cos=cos,
                sin=sin,
                kv_arena=kv_arena,
                start_slot=start_slot,
                key_mask=key_mask,
            )

        hidden_states = self.norm(hidden_states)
        logits: torch.Tensor = self.lm_head(hidden_states)
        return logits
