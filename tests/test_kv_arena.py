"""Unit tests for KVArena, metadata, redaction, and gap-preserving RoPE positions."""

from __future__ import annotations

import pytest
import torch

from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog, PIISpan, hash_text, redact_text
from zrkv.engine.qwen2_forward import Qwen2Config, Qwen2Model


def _tiny_cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )


def test_arena_layout_and_zero_copy_view() -> None:
    arena = KVArena(
        num_layers=4,
        num_kv_heads=2,
        head_dim=32,
        max_tokens=64,
        device="cpu",
        dtype=torch.float16,
    )
    assert arena.kv.is_contiguous()
    assert arena.scratch.is_contiguous()
    assert arena.kv.shape == (4, 2, 64, 2, 32)
    assert arena.row_bytes == 2 * 32 * 2
    assert arena.nbytes == 4 * 2 * 64 * 2 * 32 * 2
    assert arena.total_nbytes == 2 * arena.nbytes

    k = torch.randn(5, 2, 32, dtype=torch.float16)
    v = torch.randn(5, 2, 32, dtype=torch.float16)
    arena.write_kv(1, k, v, start_slot=0)
    arena.commit_tokens(5, tenant_id=7, session_id=1, pii_flags=[0, 1, 1, 0, 0])

    k_view, v_view = arena.live_kv_view(1)
    assert k_view.shape == (1, 2, 5, 32)
    assert v_view.shape == (1, 2, 5, 32)
    # Zero-copy check: shares storage with arena.kv.
    assert k_view.untyped_storage().data_ptr() == arena.kv.untyped_storage().data_ptr()
    assert torch.equal(k_view[0].transpose(0, 1), k)
    assert torch.equal(v_view[0].transpose(0, 1), v)
    assert arena.seq_len == 5
    assert arena.next_abs_pos == 5


def test_arena_overflow_raises() -> None:
    arena = KVArena(2, 2, 16, max_tokens=8, device="cpu", dtype=torch.float16)
    k = torch.zeros(10, 2, 16, dtype=torch.float16)
    with pytest.raises(ValueError, match="overflow"):
        arena.write_kv(0, k, k, start_slot=0)
    with pytest.raises(ValueError, match="overflow"):
        arena.commit_tokens(10, tenant_id=1, session_id=1, pii_flags=[0] * 10)


def test_host_log_and_redaction_never_expose_raw_pii() -> None:
    secret = "4111 1111 1111 1111"
    full_text = f"Card: {secret} (SYNTHETIC)"
    digest = hash_text(secret)
    assert secret not in digest
    assert secret not in redact_text(full_text)
    redacted = redact_text(full_text, [(6, 6 + len(secret), "CARD")])
    assert secret not in redacted
    assert "[SYNTHETIC_CARD]" in redacted

    span = PIISpan(start_tok=2, end_tok=6, label="CARD", sha256_hash=digest)
    assert secret not in repr(span)
    assert secret not in str(span.to_log_dict())

    log = HostTokenLog()
    log.append([1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 1, 0], [span])
    assert log.first_pii_index() == 1
    summary = log.summary_for_log()
    assert summary["num_tokens"] == 4
    assert summary["num_pii_tokens"] == 2
    assert secret not in str(summary)

    log.compact_by_mask([True, False, False, True])
    assert log.token_ids == [1, 4]
    assert log.abs_positions == [0, 3]
    assert log.pii_spans == []


def test_rope_post_cache_abs_pos_invariance_cpu() -> None:
    """Verify incremental decode with KVArena matches stateless forward on gap positions."""
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Qwen2Model(cfg).eval()

    # Non-contiguous absolute positions (simulating evicted tokens at pos 2,3,4).
    tokens = torch.randint(0, cfg.vocab_size, (1, 9))
    abs_pos = torch.tensor([[0, 1, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)

    arena = KVArena(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim or 16,
        max_tokens=32,
        device="cpu",
        dtype=torch.float32,
    )

    with torch.no_grad():
        stateless_logits = model(tokens, position_ids=abs_pos)

        # Prefill first 4 tokens, then decode remaining 5 one by one with absolute positions.
        p_len = 4
        logits_parts = [
            model(
                tokens[:, :p_len],
                position_ids=abs_pos[:, :p_len],
                kv_arena=arena,
                start_slot=0,
            )
        ]
        arena.commit_tokens(p_len, 1, 1, [0] * p_len, abs_positions=abs_pos[0, :p_len])

        for i in range(p_len, tokens.shape[1]):
            logits_parts.append(
                model(
                    tokens[:, i : i + 1],
                    position_ids=abs_pos[:, i : i + 1],
                    kv_arena=arena,
                    start_slot=i,
                )
            )
            arena.commit_tokens(1, 1, 1, [0], abs_positions=abs_pos[0, i : i + 1])

        cached_logits = torch.cat(logits_parts, dim=1)

    max_diff = (stateless_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"Incremental abs-pos RoPE mismatch: {max_diff}"


@pytest.mark.gpu
def test_rope_post_cache_abs_pos_invariance_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Qwen2Model(cfg).to(device="cuda", dtype=torch.float16).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 10), device="cuda")
    abs_pos = torch.tensor([[0, 1, 2, 7, 8, 9, 10, 11, 12, 13]], device="cuda", dtype=torch.long)

    arena = KVArena(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim or 16,
        max_tokens=32,
        device="cuda",
        dtype=torch.float16,
    )

    with torch.no_grad():
        stateless = model(tokens, position_ids=abs_pos)
        _ = model(tokens[:, :5], position_ids=abs_pos[:, :5], kv_arena=arena, start_slot=0)
        arena.commit_tokens(5, 1, 1, [0] * 5, abs_positions=abs_pos[0, :5])
        last_cached = model(
            tokens[:, 5:], position_ids=abs_pos[:, 5:], kv_arena=arena, start_slot=5
        )
        arena.commit_tokens(5, 1, 1, [0] * 5, abs_positions=abs_pos[0, 5:])

    diff = (stateless[:, 5:] - last_cached).abs().max().item()
    assert diff < 1e-2, f"GPU abs-pos RoPE mismatch: {diff}"
