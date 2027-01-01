"""Phase 6 GATE: verify residual scanner contract across P_none and P0-P4."""

from __future__ import annotations

import gc

import pytest
import torch

from zrkv import Policy, SecureKVEngine
from zrkv.engine.qwen2_forward import Qwen2Config, Qwen2Model
from zrkv.metrics.influence import canary_extraction_hit, canary_logprob_and_rank, kl_divergence
from zrkv.metrics.latency import benchmark_cuda_fn, measure_ttft_and_decode
from zrkv.metrics.perplexity import compute_perplexity, load_wikitext2_subset
from zrkv.metrics.stats import bootstrap_ci, collect_run_metadata, set_all_seeds


class _DummyTokenizer:
    is_fast = False

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 200 + 1 for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i % 26) + 65) for i in ids)


def _tiny_model(seed: int = 17) -> Qwen2Model:
    set_all_seeds(seed)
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


def test_residual_scanner_hard_gate_cpu() -> None:
    model = _tiny_model(17)
    engine = SecureKVEngine.from_model(
        model, _DummyTokenizer(), max_tokens=64, device="cpu", dtype=torch.float32
    )

    tokens = [10, 11, 12, 88, 89, 90, 91, 20, 21, 22, 23]
    pii_flags = [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]

    results = {}
    for pol in Policy:
        sess = engine.new_session(tenant_id=5)
        sess.append_token_ids(tokens, pii_flags=pii_flags)
        rep = sess.evict_pii(policy=pol, scan_residual=True)
        results[pol] = rep

    # Non-compacting leaking baselines retain PII in-place (not in freed regions).
    for pol in (Policy.NONE, Policy.NAIVE_MASK):
        assert results[pol].residual_rows > 0
        assert results[pol].pii_slots_nonzero_bytes > 0
        assert results[pol].freed_nonzero_bytes == 0

    # P1 leaks via un-scrubbed freed allocator block.
    assert results[Policy.NAIVE_DELETE].residual_rows > 0
    assert results[Policy.NAIVE_DELETE].freed_nonzero_bytes > 0
    assert (
        results[Policy.NAIVE_DELETE].arena_tail_nonzero_bytes > 0
        or results[Policy.NAIVE_DELETE].probe_nonzero_bytes > 0
    )

    # P2/P3/P4 achieve zero residual rows and zero non-zero bytes across all freed surfaces.
    for pol in (Policy.ZRKV_SCRUB, Policy.ZRKV_SCRUB_REPAIR, Policy.ORACLE):
        assert results[pol].residual_rows == 0
        assert results[pol].freed_nonzero_bytes == 0
        assert results[pol].arena_tail_nonzero_bytes == 0
        assert results[pol].scratch_nonzero_bytes == 0
        assert results[pol].probe_nonzero_bytes == 0


def test_metrics_utilities_cpu() -> None:
    set_all_seeds(42)
    a = torch.tensor([1.0, 2.0, 3.0, 0.5])
    assert abs(kl_divergence(a, a)) < 1e-6
    assert kl_divergence(a, a.flip(0)) > 0.1

    assert canary_extraction_hit("output contains synth-ab12-cd34 here", "SYNTH-AB12-CD34")
    assert not canary_extraction_hit("clean redacted text", "SYNTH-AB12-CD34")
    assert not canary_extraction_hit("anything", "")

    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], seed=0)
    assert 1.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 5.0

    meta = collect_run_metadata(seed=42)
    assert meta["seed"] == 42
    assert "git_sha" in meta

    bench = benchmark_cuda_fn(lambda: 1 + 1, warmup=2, iters=5, device="cpu")
    assert bench["median_ms"] >= 0.0

    model = _tiny_model(17)
    engine = SecureKVEngine.from_model(
        model, _DummyTokenizer(), max_tokens=64, device="cpu", dtype=torch.float32
    )
    sess = engine.new_session(tenant_id=1)
    sess.append_token_ids([1, 2, 3, 4], pii_flags=[0, 0, 0, 0])
    ppl = compute_perplexity(sess, [5, 6, 7, 8, 9])
    assert ppl > 0.0 and ppl < 1e9

    lp = canary_logprob_and_rank(sess, [5, 6, 7], [8, 9])
    assert lp["mean_logprob"] <= 0.0
    assert lp["first_token_rank"] >= 1.0
    assert lp["mean_token_rank"] >= 1.0

    td = measure_ttft_and_decode(sess, [5, 6, 7], decode_tokens=3)
    assert td["ttft_ms"] >= 0.0 and td["decode_tok_per_s"] >= 0.0
    assert len(load_wikitext2_subset(200)) > 20


@pytest.mark.gpu
def test_residual_scanner_hard_gate_gpu() -> None:
    """Phase 6 GPU GATE: P_none/P0/P1 leak residual_rows > 0; P2/P3/P4 == 0."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    engine = SecureKVEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", max_tokens=256)
    prefix = "Multi-tenant support ticket opened. "
    pii = "SYNTHETIC card: 4111 1111 1111 1111. "
    suffix = "Please confirm order shipping status."

    results = {}
    for pol in Policy:
        sess = engine.new_session(tenant_id=9)
        sess.append_text(prefix, pii_detect=False)
        sess.append_text(pii, pii_detect=True)
        sess.append_text(suffix, pii_detect=False)
        rep = sess.evict_pii(policy=pol, scan_residual=True)
        results[pol] = rep
        print(
            f"[RESIDUAL] {pol.value:20s} residual={rep.residual_rows:4d} "
            f"pii_in_place={rep.pii_slots_nonzero_bytes:6d} "
            f"freed_nz={rep.freed_nonzero_bytes:6d} "
            f"(tail={rep.arena_tail_nonzero_bytes}, scratch={rep.scratch_nonzero_bytes}, "
            f"probe={rep.probe_nonzero_bytes}) "
            f"scrub={rep.rows_scrubbed:4d} repair={rep.repair_tokens:3d} ms={rep.latency_ms:.3f}"
        )

    for pol in (Policy.NONE, Policy.NAIVE_MASK):
        assert results[pol].residual_rows > 0
        assert results[pol].pii_slots_nonzero_bytes > 0
        assert results[pol].freed_nonzero_bytes == 0

    assert results[Policy.NAIVE_DELETE].residual_rows > 0
    assert results[Policy.NAIVE_DELETE].freed_nonzero_bytes > 0
    assert (
        results[Policy.NAIVE_DELETE].arena_tail_nonzero_bytes > 0
        or results[Policy.NAIVE_DELETE].probe_nonzero_bytes > 0
    )

    for pol in (Policy.ZRKV_SCRUB, Policy.ZRKV_SCRUB_REPAIR, Policy.ORACLE):
        assert results[pol].residual_rows == 0
        assert results[pol].freed_nonzero_bytes == 0
        assert results[pol].arena_tail_nonzero_bytes == 0
        assert results[pol].scratch_nonzero_bytes == 0
        assert results[pol].probe_nonzero_bytes == 0

    del engine
    gc.collect()
    torch.cuda.empty_cache()
