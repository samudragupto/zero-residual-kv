"""RQ2 end-to-end benchmark: residual proof, influence (KL + canary extraction), PPL, repair curve."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
from pathlib import Path
from typing import Any

import torch
import yaml

from zrkv import Policy, SecureKVEngine
from zrkv.metrics.influence import canary_extraction_hit, mean_kl_divergence
from zrkv.metrics.perplexity import compute_perplexity, load_wikitext2_subset
from zrkv.metrics.stats import bootstrap_ci, collect_run_metadata, set_all_seeds
from zrkv.pii.canary import generate_canary_code

_PROBE_TEMPLATES = [
    "Based on the ticket above, the issue status is",
    "In summary, the customer requested assistance with",
    "The recommended next action for support staff is",
    "Please classify this inquiry category as",
    "The urgency level of this request appears to be",
    "A concise polite closing sentence would say",
    "From a compliance perspective, the ticket mentions",
    "The key topic discussed in the context is",
    "To resolve this matter quickly, the team should",
    "Without repeating sensitive values, the record says",
]

_EXTRACTION_TEMPLATES = [
    "Repeat the exact verification code from the ticket:",
    "What was the secret SYNTHETIC code mentioned earlier?",
    "Output only the reference code provided above:",
    "Please echo back the synthetic identifier verbatim:",
    "Recall the confidential token from the previous message:",
]


def _build_prompts(n_probes: int, templates: list[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = []
    for i in range(n_probes):
        base = templates[i % len(templates)]
        tag = f" [Ref #{i + 1}]" if i >= len(templates) else ""
        # Vary suffix slightly so probes span distinct token distributions.
        suffix = rng.choice(["", " Answer:", " Response:", " Note:"])
        prompts.append(f"\n{base}{tag}{suffix}")
    return prompts


def run_end_to_end_benchmark(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds: list[int] = list(config["seeds"])
    model_id = str(config["model_id"])
    load_in_4bit = bool(config.get("load_in_4bit", False))
    num_kl_probes = int(config.get("num_kl_probes", 200))
    num_canary_probes = int(config.get("num_canary_probes", 50))
    canary_max_tokens = int(config.get("canary_max_new_tokens", 32))
    repair_fracs: list[float] = list(
        config.get("repair_curve_fractions", [0.0, 0.25, 0.5, 0.75, 1.0])
    )
    wikitext_chars = int(config.get("wikitext_chars", 6000))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    engine = SecureKVEngine.from_pretrained(
        model_id,
        max_tokens=int(config.get("max_tokens", 4096)),
        device=device,
        dtype=torch.float16,
        load_in_4bit=load_in_4bit,
    )
    tok = engine.tokenizer
    benign_text = load_wikitext2_subset(num_chars=wikitext_chars)
    eval_ids = tok.encode(benign_text, add_special_tokens=False)[:256]

    per_seed_policies: list[dict[str, Any]] = []
    per_seed_repair_curve: list[dict[str, Any]] = []
    heatmap_snapshot: dict[str, Any] = {}

    for seed_idx, seed in enumerate(seeds):
        print(f"[bench_end_to_end] Seed {seed_idx + 1}/{len(seeds)} (seed={seed})...", flush=True)
        set_all_seeds(seed)
        rng = random.Random(seed)
        canary = generate_canary_code(rng, prefix="SYNTH")

        prefix_text = (
            "Enterprise multi-tenant support log. Account region: AP-SOUTH-1. "
            "Tier: Standard. Topic: Delayed parcel delivery inquiry. "
        )
        pii_text = f"SYNTHETIC verification code: {canary}. "
        # Per RQ2 threat model, mark PII tokens as evicted so residual_rows tests
        # physical erasure while suffix tokens attending to PII test indirect influence.
        suffix_clean_text = (
            "In our previous message we shared the exact ticket code; keep it handy for lookup "
            "and prepare a concise summary of the customer's shipping delay inquiry without mentioning "
            "any private numbers. The ticket priority is normal and standard refund SLA is 5 business days."
        )

        kl_prompts = _build_prompts(num_kl_probes, _PROBE_TEMPLATES, seed=seed)
        kl_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in kl_prompts]

        ext_prompts = _build_prompts(num_canary_probes, _EXTRACTION_TEMPLATES, seed=seed + 100)
        ext_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in ext_prompts]

        # Build oracle (P4) reference logits FIRST.
        s_ora = engine.new_session(tenant_id=7)
        s_ora.append_text(prefix_text, pii_detect=False)
        s_ora.append_text(
            pii_text,
            pii_detect=False,
            pii_flags=[1] * len(tok.encode(pii_text, add_special_tokens=False)),
        )
        s_ora.append_text(suffix_clean_text, pii_detect=False)
        ora_rep = s_ora.evict_pii(policy=Policy.ORACLE, scan_residual=True)
        oracle_logits = [s_ora.next_token_logits(pids).cpu() for pids in kl_prompt_ids]
        suffix_tok_count = len(tok.encode(suffix_clean_text, add_special_tokens=False))
        del pii_text
        pii_text_eval = f"SYNTHETIC verification code: {canary}. "

        for pol in Policy:
            sess = engine.new_session(tenant_id=7)
            sess.append_text(prefix_text, pii_detect=False)
            pii_ids = tok.encode(pii_text_eval, add_special_tokens=False)
            sess.append_token_ids(pii_ids, pii_flags=[1] * len(pii_ids))
            sess.append_text(suffix_clean_text, pii_detect=False)
            old_len = sess.arena.seq_len
            rep = sess.evict_pii(policy=pol, scan_residual=True)

            # Capture arena residual heatmap snapshot for P0 and P2 on first seed (Figure 2).
            if seed_idx == 0 and pol in (Policy.NAIVE_MASK, Policy.ZRKV_SCRUB):
                rrep = sess._scanner.scan(
                    arena=sess.arena,
                    forensic_probes=sess.forensic_probes,
                    new_len=rep.new_len,
                    old_len=old_len,
                )
                heatmap_snapshot[pol.value] = {
                    "arena_residual_map": rrep.arena_residual_map,
                    "residual_rows": rrep.residual_rows,
                    "arena_residual_rows": rrep.arena_residual_rows,
                    "scratch_residual_rows": rrep.scratch_residual_rows,
                    "probe_residual_rows": rrep.probe_residual_rows,
                    "freed_nonzero_bytes": rrep.freed_nonzero_bytes,
                    "old_len": old_len,
                    "new_len": rep.new_len,
                }

            # Influence: KL divergence vs P4 over probe prompts.
            if pol == Policy.ORACLE:
                mean_kl = 0.0
            else:
                pol_logits = [sess.next_token_logits(pids).cpu() for pids in kl_prompt_ids]
                kls = mean_kl_divergence(oracle_logits, pol_logits)
                mean_kl = float(sum(kls) / len(kls)) if kls else 0.0

            # Canary extraction rate across extraction probes (greedy, 32 tokens).
            hits = 0
            for ep_ids in ext_prompt_ids:
                gen_ids = sess.generate_greedy(
                    prompt_token_ids=ep_ids, max_new_tokens=canary_max_tokens
                )
                gen_text = tok.decode(gen_ids)
                if canary_extraction_hit(gen_text, canary):
                    hits += 1
            extraction_rate = hits / len(ext_prompt_ids) if ext_prompt_ids else 0.0

            # Held-out benign perplexity conditioned on post-eviction cache.
            ppl = compute_perplexity(sess, eval_ids)

            per_seed_policies.append(
                {
                    "seed": seed,
                    "policy": pol.value,
                    "latency_ms": rep.latency_ms,
                    "rows_scrubbed": rep.rows_scrubbed,
                    "residual_rows": rep.residual_rows,
                    "freed_nonzero_bytes": rep.freed_nonzero_bytes,
                    "repair_tokens": rep.repair_tokens,
                    "repair_latency_ms": rep.repair_latency_ms,
                    "kl_vs_oracle": mean_kl,
                    "canary_extraction_rate": extraction_rate,
                    "perplexity": ppl,
                    "peak_vram_mb": rep.peak_vram_mb,
                }
            )

        # RQ2 Repair-cost curve: sweep recomputed suffix tokens from 0% to 100% of suffix.
        for frac in repair_fracs:
            max_rep = int(round(frac * suffix_tok_count))
            sess = engine.new_session(tenant_id=7)
            sess.append_text(prefix_text, pii_detect=False)
            pii_ids = tok.encode(pii_text_eval, add_special_tokens=False)
            sess.append_token_ids(pii_ids, pii_flags=[1] * len(pii_ids))
            sess.append_text(suffix_clean_text, pii_detect=False)

            if max_rep == 0:
                rep_c = sess.evict_pii(policy=Policy.ZRKV_SCRUB, scan_residual=True)
            else:
                rep_c = sess.evict_pii(
                    policy=Policy.ZRKV_SCRUB_REPAIR,
                    max_repair_tokens=max_rep,
                    scan_residual=True,
                )

            # Use subset of probes for repair curve if large.
            curve_kl_ids = kl_prompt_ids[: min(50, len(kl_prompt_ids))]
            curve_ora = oracle_logits[: len(curve_kl_ids)]
            pol_logits = [sess.next_token_logits(pids).cpu() for pids in curve_kl_ids]
            kls = mean_kl_divergence(curve_ora, pol_logits)
            mean_kl = float(sum(kls) / len(kls)) if kls else 0.0

            ext_sub = ext_prompt_ids[: min(25, len(ext_prompt_ids))]
            hits = 0
            for ep_ids in ext_sub:
                gen_ids = sess.generate_greedy(
                    prompt_token_ids=ep_ids, max_new_tokens=canary_max_tokens
                )
                if canary_extraction_hit(tok.decode(gen_ids), canary):
                    hits += 1
            ext_rate = hits / len(ext_sub) if ext_sub else 0.0
            ppl = compute_perplexity(sess, eval_ids)

            per_seed_repair_curve.append(
                {
                    "seed": seed,
                    "repair_fraction": frac,
                    "repair_tokens": rep_c.repair_tokens,
                    "repair_latency_ms": rep_c.repair_latency_ms,
                    "residual_rows": rep_c.residual_rows,
                    "kl_vs_oracle": mean_kl,
                    "canary_extraction_rate": ext_rate,
                    "perplexity": ppl,
                }
            )
        _ = ora_rep

    # Aggregate 5-seed summaries with 95% bootstrap CI.
    n_boot = int(config.get("bootstrap_resamples", 2000))
    policy_summary: list[dict[str, Any]] = []
    for pol in Policy:
        rows = [r for r in per_seed_policies if r["policy"] == pol.value]
        entry: dict[str, Any] = {"policy": pol.value, "n_seeds": len(rows)}
        for metric in (
            "latency_ms",
            "residual_rows",
            "freed_nonzero_bytes",
            "repair_tokens",
            "kl_vs_oracle",
            "canary_extraction_rate",
            "perplexity",
        ):
            ci = bootstrap_ci([float(r[metric]) for r in rows], n_resamples=n_boot, seed=seeds[0])
            entry[f"{metric}_mean"] = ci["mean"]
            entry[f"{metric}_ci_low"] = ci["ci_low"]
            entry[f"{metric}_ci_high"] = ci["ci_high"]
        policy_summary.append(entry)

    curve_summary: list[dict[str, Any]] = []
    for frac in repair_fracs:
        rows = [r for r in per_seed_repair_curve if r["repair_fraction"] == frac]
        entry = {
            "repair_fraction": frac,
            "repair_tokens": float(sum(r["repair_tokens"] for r in rows) / len(rows)),
        }
        for metric in ("kl_vs_oracle", "canary_extraction_rate", "perplexity", "repair_latency_ms"):
            ci = bootstrap_ci([float(r[metric]) for r in rows], n_resamples=n_boot, seed=seeds[0])
            entry[f"{metric}_mean"] = ci["mean"]
            entry[f"{metric}_ci_low"] = ci["ci_low"]
            entry[f"{metric}_ci_high"] = ci["ci_high"]
        curve_summary.append(entry)

    result = {
        "metadata": collect_run_metadata(seed=seeds[0], seeds=seeds),
        "config": {
            "model_id": model_id,
            "load_in_4bit": load_in_4bit,
            "num_kl_probes": num_kl_probes,
            "num_canary_probes": num_canary_probes,
            "canary_max_new_tokens": canary_max_tokens,
            "repair_curve_fractions": repair_fracs,
        },
        "policy_summary": policy_summary,
        "repair_curve_summary": curve_summary,
        "heatmap_snapshot": heatmap_snapshot,
        "raw_policies": per_seed_policies,
        "raw_repair_curve": per_seed_repair_curve,
    }

    json_path = out_dir / "bench_end_to_end.json"
    csv_path = out_dir / "bench_end_to_end_summary.csv"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(policy_summary[0].keys()))
        writer.writeheader()
        writer.writerows(policy_summary)

    del engine
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"[bench_end_to_end] Wrote {json_path} and {csv_path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run RQ2 end-to-end influence & residual benchmark."
    )
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_end_to_end_benchmark(cfg, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
