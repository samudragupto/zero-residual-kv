"""Phase 4 GATE: verify P3 (zrkv_scrub_repair) matches P4 (oracle) logits."""

from __future__ import annotations

import gc

import pytest
import torch

from zrkv import Policy, SecureKVEngine
from zrkv.engine.qwen2_forward import Qwen2Config, Qwen2Model


class _DummyTokenizer:
    is_fast = False

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 200 + 1 for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i % 26) + 65) for i in ids)


def _tiny_model(seed: int = 11) -> Qwen2Model:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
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
    return Qwen2Model(cfg).eval()


def test_p3_repair_matches_p4_oracle_cpu() -> None:
    model = _tiny_model(11)
    engine = SecureKVEngine.from_model(
        model, _DummyTokenizer(), max_tokens=64, device="cpu", dtype=torch.float32
    )

    tokens = [10, 11, 12, 99, 100, 101, 20, 21, 22, 23, 24]
    pii_flags = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    probe = [30, 31, 32]

    s_p3 = engine.new_session(tenant_id=1)
    s_p3.append_token_ids(tokens, pii_flags=pii_flags)
    rep_p3 = s_p3.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR, scan_residual=False)
    logits_p3 = s_p3.next_token_logits(probe).clone()

    s_p4 = engine.new_session(tenant_id=1)
    s_p4.append_token_ids(tokens, pii_flags=pii_flags)
    rep_p4 = s_p4.evict_pii(policy=Policy.ORACLE, scan_residual=False)
    logits_p4 = s_p4.next_token_logits(probe).clone()

    diff = (logits_p3 - logits_p4).abs().max().item()
    assert diff < 1e-4, f"P3 vs P4 CPU max_diff={diff}"
    assert torch.equal(logits_p3.argmax(dim=-1), logits_p4.argmax(dim=-1))
    assert rep_p3.repair_tokens == 5
    assert rep_p4.repair_tokens == 8


def test_all_five_policies_run_cleanly_cpu() -> None:
    model = _tiny_model(23)
    engine = SecureKVEngine.from_model(
        model, _DummyTokenizer(), max_tokens=64, device="cpu", dtype=torch.float32
    )
    tokens = [5, 6, 7, 50, 51, 8, 9, 10]
    pii_flags = [0, 0, 0, 1, 1, 0, 0, 0]

    for pol in Policy:
        sess = engine.new_session(tenant_id=3)
        sess.append_token_ids(tokens, pii_flags=pii_flags)
        rep = sess.evict_pii(policy=pol, scan_residual=False)
        assert rep.policy == pol
        out_logits = sess.next_token_logits([11, 12])
        assert torch.isfinite(out_logits).all()
        gen = sess.generate_greedy(prompt_token_ids=[11], max_new_tokens=4)
        assert len(gen) == 4


@pytest.mark.gpu
def test_p3_repair_matches_p4_oracle_qwen25_1_5b_gpu() -> None:
    """Phase 4 GPU GATE: P3 matches P4 logits on Qwen2.5-1.5B-Instruct FP16."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    engine = SecureKVEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", max_tokens=512)
    prefix = "Ticket opened for billing inquiry. "
    pii = "SYNTHETIC card: 4111 1111 1111 1111. "
    suffix = "Please summarize the customer issue without revealing secrets."
    probe_text = " Summary:"
    probe_ids = engine.tokenizer.encode(probe_text, add_special_tokens=False)

    s_p3 = engine.new_session(tenant_id=7)
    s_p3.append_text(prefix, pii_detect=False)
    s_p3.append_text(pii, pii_detect=True)
    s_p3.append_text(suffix, pii_detect=False)
    rep_p3 = s_p3.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR, scan_residual=False)
    logits_p3 = s_p3.next_token_logits(probe_ids).cpu()

    s_p4 = engine.new_session(tenant_id=7)
    s_p4.append_text(prefix, pii_detect=False)
    s_p4.append_text(pii, pii_detect=True)
    s_p4.append_text(suffix, pii_detect=False)
    rep_p4 = s_p4.evict_pii(policy=Policy.ORACLE, scan_residual=False)
    logits_p4 = s_p4.next_token_logits(probe_ids).cpu()

    diff_tensor = (logits_p3 - logits_p4).abs()
    max_diff = diff_tensor.max().item()
    mean_diff = diff_tensor.mean().item()
    assert torch.equal(logits_p3.argmax(dim=-1), logits_p4.argmax(dim=-1))
    assert mean_diff < 1e-2, f"P3 vs P4 GPU mean_diff={mean_diff:.5f}"
    # Chunked suffix prefill vs full prefill differs slightly in FP16 cuBLAS/SDPA rounding (~2 ULPs).
    assert max_diff < 5e-2, f"P3 vs P4 GPU max_diff={max_diff:.5f}"
    assert rep_p3.repair_tokens < rep_p4.repair_tokens

    del engine
    gc.collect()
    torch.cuda.empty_cache()
