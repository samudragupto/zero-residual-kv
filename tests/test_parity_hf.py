"""Parity tests comparing custom Qwen2Model against HuggingFace Transformers."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from zrkv.engine.qwen2_forward import Qwen2Config, Qwen2Model
from zrkv.engine.weights import load_qwen2_model, load_tokenizer


def _tiny_config(tie: bool = True) -> Qwen2Config:
    return Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=512,
        tie_word_embeddings=tie,
    )


@pytest.mark.parametrize("tie", [True, False])
def test_tiny_qwen2_forward_shapes_and_tie(tie: bool) -> None:
    torch.manual_seed(42)
    cfg = _tiny_config(tie=tie)
    model = Qwen2Model(cfg).eval()
    if tie:
        assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()
    else:
        assert model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr()

    input_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        logits = model(input_ids)
    assert logits.shape == (1, 12, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_qwen2_position_ids_validation() -> None:
    cfg = _tiny_config()
    model = Qwen2Model(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    bad_pos = torch.arange(5).unsqueeze(0)
    with pytest.raises(ValueError, match="position_ids shape"):
        model(input_ids, position_ids=bad_pos)


def test_qwen2_matches_hf_config_tiny_cpu() -> None:
    """CPU exact parity against HuggingFace Qwen2ForCausalLM on random weights."""
    from transformers import Qwen2Config as HFQwen2Config
    from transformers import Qwen2ForCausalLM

    torch.manual_seed(123)
    hf_cfg = HFQwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    hf_model = Qwen2ForCausalLM(hf_cfg).eval()
    ours = Qwen2Model(Qwen2Config.from_hf_dict(hf_cfg.to_dict())).eval()

    mapped = {
        (k[len("model.") :] if k.startswith("model.") else k): v
        for k, v in hf_model.state_dict().items()
    }
    ours.load_state_dict(mapped, strict=True)
    ours.tie_weights()

    input_ids = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        hf_logits = hf_model(input_ids).logits
        our_logits = ours(input_ids)

    max_diff = (hf_logits - our_logits).abs().max().item()
    assert max_diff < 1e-4, f"CPU tiny parity max_diff={max_diff}"
    assert torch.equal(hf_logits.argmax(dim=-1), our_logits.argmax(dim=-1))


@pytest.mark.gpu
def test_hf_logits_parity_qwen25_1_5b_fp16() -> None:
    """Phase 1 GATE: 100% top-1 agreement and max abs diff < 2e-2 in FP16 on 3 prompts."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from transformers import AutoModelForCausalLM

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    prompts = [
        "Explain why deterministic random seeds matter for reproducible research.",
        "Customer ticket summary: order delayed due to weather. Please respond politely.",
        "In a multi-tenant LLM server, isolate tenant state carefully because",
    ]

    tokenizer = load_tokenizer(model_id)
    encoded = [tokenizer(p, return_tensors="pt")["input_ids"].cuda() for p in prompts]

    hf_home = os.environ.get("HF_HOME")
    cache_dir = os.path.join(hf_home, "hub") if hf_home else None

    # Run HF reference first, capture logits, then release VRAM before loading ours.
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cuda",
        cache_dir=cache_dir,
    )
    hf_model.eval()
    hf_outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for ids in encoded:
            hf_outputs.append(hf_model(ids).logits.detach().cpu())
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    ours = load_qwen2_model(model_id, device="cuda", dtype=torch.float16)
    max_diffs: list[float] = []
    with torch.no_grad():
        for i, ids in enumerate(encoded):
            our_logits = ours(ids).detach().cpu()
            ref_logits = hf_outputs[i]
            diff = (our_logits - ref_logits).abs().max().item()
            max_diffs.append(diff)
            top1_match = torch.equal(our_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
            assert top1_match, f"Prompt {i} top-1 mismatch (max_diff={diff:.5f})"
            assert diff < 2e-2, f"Prompt {i} max_diff={diff:.5f} >= 2e-2"

    del ours
    gc.collect()
    torch.cuda.empty_cache()
    print(f"HF parity PASSED across {len(prompts)} prompts; max_diffs={max_diffs}")
