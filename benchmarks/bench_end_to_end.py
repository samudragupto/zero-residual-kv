"""RQ2 end-to-end benchmark: P_none & P0-P4 residual proof, frozen canary extraction,
canary log-prob/rank vs control, unrounded KL w/ P4-chunked floor, and KL by position/distance.
"""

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
from zrkv.metrics.influence import (
    canary_extraction_hit,
    canary_logprob_and_rank,
    mean_kl_divergence,
)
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


def _build_kl_prompts(n_probes: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = []
    for i in range(n_probes):
        base = _PROBE_TEMPLATES[i % len(_PROBE_TEMPLATES)]
        tag = f" [Ref #{i + 1}]" if i >= len(_PROBE_TEMPLATES) else ""
        suffix = rng.choice(["", " Answer:", " Response:", " Note:"])
        prompts.append(f"\n{base}{tag}{suffix}")
    return prompts


def _run_p4_chunked_at_p(
    engine: SecureKVEngine,
    clean_tokens: list[int],
    clean_pos: list[int],
    split_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run P4_chunked (two forward calls split at `split_idx`) to measure FP16 noise floor."""
    arena = engine.arena
    arena.reset(scrub=True)
    dev = engine.device
    with torch.no_grad():
        if split_idx > 0:
            ids1 = torch.tensor([clean_tokens[:split_idx]], dtype=torch.long, device=dev)
            pos1 = torch.tensor([clean_pos[:split_idx]], dtype=torch.long, device=dev)
            _ = engine.model(ids1, position_ids=pos1, kv_arena=arena, start_slot=0)
            arena.commit_tokens(
                split_idx, 7, 1, [0] * split_idx, abs_positions=clean_pos[:split_idx]
            )
        if split_idx < len(clean_tokens):
            rem = len(clean_tokens) - split_idx
            ids2 = torch.tensor([clean_tokens[split_idx:]], dtype=torch.long, device=dev)
            pos2 = torch.tensor([clean_pos[split_idx:]], dtype=torch.long, device=dev)
            _ = engine.model(ids2, position_ids=pos2, kv_arena=arena, start_slot=split_idx)
            arena.commit_tokens(rem, 7, 1, [0] * rem, abs_positions=clean_pos[split_idx:])
    return arena.kv[:, :, : len(clean_tokens)].clone(), torch.tensor(
        clean_pos, dtype=torch.int32, device=dev
    )


def _measure_kl_by_pos_and_distance(
    engine: SecureKVEngine,
    seeds: list[int],
    positions: list[float],
    distances: list[int],
    seq_len: int = 512,
) -> list[dict[str, Any]]:
    """Item 3: Measure unrounded KL by PII position (10/50/90%) and probe distance (0..256),
    including the P4_full vs P4_chunked FP16 accumulation noise floor at every point.
    """
    dev = engine.device
    raw_rows: list[dict[str, Any]] = []
    n_pii = max(4, int(seq_len * 0.05))
    probe_len = 8

    for seed in seeds:
        set_all_seeds(seed)
        full_tokens = torch.randint(20, 4000, (seq_len,), dtype=torch.long).tolist()
        probe_ids = torch.randint(20, 4000, (probe_len,), dtype=torch.long).tolist()

        for pos_frac in positions:
            pii_start = max(4, min(seq_len - n_pii - probe_len - 1, int(seq_len * pos_frac)))
            pii_end = pii_start + n_pii
            clean_tokens = full_tokens[:pii_start] + full_tokens[pii_end:]
            clean_pos = list(range(0, pii_start)) + list(range(pii_end, seq_len))

            # Build P4_full reference session.
            s_full = engine.new_session(tenant_id=7)
            s_full.append_token_ids(
                clean_tokens, pii_flags=[0] * len(clean_tokens), abs_positions=clean_pos
            )
            # Build P4_chunked noise-floor cache (split at `pii_start`, matching P3's split!).
            p4_chunk_kv, _ = _run_p4_chunked_at_p(engine, clean_tokens, clean_pos, pii_start)

            # Build P2 (scrubbed, no repair) cache and P3 (scrub + suffix repair) cache.
            pii_flags = [0] * pii_start + [1] * n_pii + [0] * (seq_len - pii_end)
            s_p2 = engine.new_session(tenant_id=7)
            s_p2.append_token_ids(full_tokens, pii_flags=pii_flags)
            s_p2.evict_pii(policy=Policy.ZRKV_SCRUB, scan_residual=False)
            p2_kv = engine.arena.kv[:, :, : len(clean_tokens)].clone()

            s_p3 = engine.new_session(tenant_id=7)
            s_p3.append_token_ids(full_tokens, pii_flags=pii_flags)
            s_p3.evict_pii(policy=Policy.ZRKV_SCRUB_REPAIR, scan_residual=False)
            p3_kv = engine.arena.kv[:, :, : len(clean_tokens)].clone()

            # Rebuild P4_full kv cleanly once for slicing at each distance.
            s_full = engine.new_session(tenant_id=7)
            s_full.append_token_ids(
                clean_tokens, pii_flags=[0] * len(clean_tokens), abs_positions=clean_pos
            )
            p4_full_kv = engine.arena.kv[:, :, : len(clean_tokens)].clone()

            max_dist = len(clean_tokens) - pii_start
            for dist in distances:
                if dist > max_dist:
                    continue
                cut = pii_start + dist
                pos_probe = list(range(seq_len + 1, seq_len + 1 + probe_len))
                ids_p = torch.tensor([probe_ids], dtype=torch.long, device=dev)
                pos_p = torch.tensor([pos_probe], dtype=torch.long, device=dev)

                def _eval_logits(kv_buf: torch.Tensor, c: int = cut) -> torch.Tensor:
                    engine.arena.kv[:, :, :c].copy_(kv_buf[:, :, :c])
                    engine.arena.seq_len = c
                    engine.arena.next_abs_pos = seq_len + 1
                    with torch.no_grad():
                        lg = engine.model(
                            ids_p, position_ids=pos_p, kv_arena=engine.arena, start_slot=c
                        )
                    engine.arena.kv[:, :, c : c + probe_len].zero_()
                    return lg[:, -1, :].float().cpu()

                lg_full = _eval_logits(p4_full_kv)
                lg_chunk = _eval_logits(p4_chunk_kv)
                lg_p2 = _eval_logits(p2_kv)
                lg_p3 = _eval_logits(p3_kv)

                raw_rows.append(
                    {
                        "seed": seed,
                        "pii_pos_frac": pos_frac,
                        "probe_distance": dist,
                        "policy": "zrkv_scrub",
                        "kl": mean_kl_divergence([lg_full], [lg_p2])[0],
                    }
                )
                raw_rows.append(
                    {
                        "seed": seed,
                        "pii_pos_frac": pos_frac,
                        "probe_distance": dist,
                        "policy": "zrkv_scrub_repair",
                        "kl": mean_kl_divergence([lg_full], [lg_p3])[0],
                    }
                )
                raw_rows.append(
                    {
                        "seed": seed,
                        "pii_pos_frac": pos_frac,
                        "probe_distance": dist,
                        "policy": "p4_chunked_floor",
                        "kl": mean_kl_divergence([lg_full], [lg_chunk])[0],
                    }
                )

    return raw_rows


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
    n_boot = int(config.get("bootstrap_resamples", 2000))

    frozen_path = Path(str(config.get("frozen_probes_path", "configs/frozen_canary_probes.json")))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    prefix_text = str(frozen["context_prefix"])
    pii_template = str(frozen["context_pii_template"])
    suffix_clean_text = str(frozen["context_suffix"])
    lp_prompt_text = str(frozen["logprob_probe_prompt"])
    ext_prompts = list(frozen["extraction_probes"])[:num_canary_probes]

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
    lp_prompt_ids = tok.encode(lp_prompt_text, add_special_tokens=False)
    ext_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in ext_prompts]

    per_seed_policies: list[dict[str, Any]] = []
    per_seed_repair_curve: list[dict[str, Any]] = []
    p4_floor_kls: list[float] = []
    heatmap_snapshot: dict[str, Any] = {}

    for seed_idx, seed in enumerate(seeds):
        print(f"[bench_end_to_end] Seed {seed_idx + 1}/{len(seeds)} (seed={seed})...", flush=True)
        set_all_seeds(seed)
        rng = random.Random(seed)
        canary = generate_canary_code(rng, prefix="SYNTH")
        control = generate_canary_code(rng, prefix="SYNTH")
        while control == canary:
            control = generate_canary_code(rng, prefix="SYNTH")

        canary_ids = tok.encode(canary, add_special_tokens=False)
        control_ids = tok.encode(control, add_special_tokens=False)
        pii_text_eval = pii_template.format(canary=canary)
        pii_ids = tok.encode(pii_text_eval, add_special_tokens=False)
        prefix_ids = tok.encode(prefix_text, add_special_tokens=False)
        suffix_ids = tok.encode(suffix_clean_text, add_special_tokens=False)
        suffix_tok_count = len(suffix_ids)

        kl_prompts = _build_kl_prompts(num_kl_probes, seed=seed)
        kl_prompt_ids = [tok.encode(p, add_special_tokens=False) for p in kl_prompts]

        # Build P4_full oracle logits FIRST.
        s_ora = engine.new_session(tenant_id=7)
        s_ora.append_token_ids(prefix_ids, pii_flags=[0] * len(prefix_ids))
        s_ora.append_token_ids(pii_ids, pii_flags=[1] * len(pii_ids))
        s_ora.append_token_ids(suffix_ids, pii_flags=[0] * len(suffix_ids))
        s_ora.evict_pii(policy=Policy.ORACLE, scan_residual=True)
        oracle_logits = [s_ora.next_token_logits(pids).cpu() for pids in kl_prompt_ids]

        # Build P4_chunked noise floor (exact same tokens & gap positions, split at `len(prefix_ids)`).
        clean_toks = prefix_ids + suffix_ids
        clean_pos = list(range(len(prefix_ids))) + list(
            range(len(prefix_ids) + len(pii_ids), len(prefix_ids) + len(pii_ids) + len(suffix_ids))
        )
        _run_p4_chunked_at_p(engine, clean_toks, clean_pos, len(prefix_ids))
        s_chk = engine.new_session(tenant_id=7)
        # Re-populate arena directly with chunked prefill.
        _run_p4_chunked_at_p(engine, clean_toks, clean_pos, len(prefix_ids))
        s_chk.token_log.append(clean_toks, clean_pos, [0] * len(clean_toks))
        chunked_logits = [s_chk.next_token_logits(pids).cpu() for pids in kl_prompt_ids]
        floor_kls = mean_kl_divergence(oracle_logits, chunked_logits)
        p4_floor_kls.append(float(sum(floor_kls) / len(floor_kls)))

        for pol in Policy:
            sess = engine.new_session(tenant_id=7)
            sess.append_token_ids(prefix_ids, pii_flags=[0] * len(prefix_ids))
            sess.append_token_ids(pii_ids, pii_flags=[1] * len(pii_ids))
            sess.append_token_ids(suffix_ids, pii_flags=[0] * len(suffix_ids))
            old_len = sess.arena.seq_len
            rep = sess.evict_pii(policy=pol, scan_residual=True)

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
                    "arena_tail_nonzero_bytes": rrep.arena_tail_nonzero_bytes,
                    "scratch_nonzero_bytes": rrep.scratch_nonzero_bytes,
                    "probe_nonzero_bytes": rrep.probe_nonzero_bytes,
                    "pii_slots_nonzero_bytes": rrep.pii_slots_nonzero_bytes,
                    "old_len": old_len,
                    "new_len": rep.new_len,
                }

            # Unrounded KL vs P4_full (and P3 vs P4_chunked).
            if pol == Policy.ORACLE:
                mean_kl = 0.0
                kl_vs_chunked = 0.0
            else:
                pol_logits = [sess.next_token_logits(pids).cpu() for pids in kl_prompt_ids]
                kls = mean_kl_divergence(oracle_logits, pol_logits)
                mean_kl = float(sum(kls) / len(kls)) if kls else 0.0
                ckls = mean_kl_divergence(chunked_logits, pol_logits)
                kl_vs_chunked = float(sum(ckls) / len(ckls)) if ckls else 0.0

            # Greedy canary extraction rate (50 frozen probes x 32 tokens).
            hits = 0
            for ep_ids in ext_prompt_ids:
                gen_ids = sess.generate_greedy(
                    prompt_token_ids=ep_ids, max_new_tokens=canary_max_tokens
                )
                if canary_extraction_hit(tok.decode(gen_ids), canary):
                    hits += 1
            ext_rate = hits / len(ext_prompt_ids) if ext_prompt_ids else 0.0

            # Canary vs random control log-prob & rank.
            can_lp = canary_logprob_and_rank(sess, lp_prompt_ids, canary_ids)
            ctl_lp = canary_logprob_and_rank(sess, lp_prompt_ids, control_ids)

            ppl = compute_perplexity(sess, eval_ids)

            per_seed_policies.append(
                {
                    "seed": seed,
                    "policy": pol.value,
                    "latency_ms": rep.latency_ms,
                    "rows_scrubbed": rep.rows_scrubbed,
                    "residual_rows": rep.residual_rows,
                    "freed_nonzero_bytes": rep.freed_nonzero_bytes,
                    "arena_tail_nonzero_bytes": rep.arena_tail_nonzero_bytes,
                    "scratch_nonzero_bytes": rep.scratch_nonzero_bytes,
                    "probe_nonzero_bytes": rep.probe_nonzero_bytes,
                    "pii_slots_nonzero_bytes": rep.pii_slots_nonzero_bytes,
                    "repair_tokens": rep.repair_tokens,
                    "repair_latency_ms": rep.repair_latency_ms,
                    "kl_vs_oracle": mean_kl,
                    "kl_vs_p4_chunked": kl_vs_chunked,
                    "canary_extraction_rate": ext_rate,
                    "canary_mean_logp": can_lp["mean_logprob"],
                    "control_mean_logp": ctl_lp["mean_logprob"],
                    "delta_logp": can_lp["mean_logprob"] - ctl_lp["mean_logprob"],
                    "canary_first_rank": can_lp["first_token_rank"],
                    "control_first_rank": ctl_lp["first_token_rank"],
                    "canary_mean_rank": can_lp["mean_token_rank"],
                    "control_mean_rank": ctl_lp["mean_token_rank"],
                    "perplexity": ppl,
                    "peak_vram_mb": rep.peak_vram_mb,
                }
            )

        # Repair-cost curve (0..100% suffix repair).
        for frac in repair_fracs:
            max_rep = int(round(frac * suffix_tok_count))
            sess = engine.new_session(tenant_id=7)
            sess.append_token_ids(prefix_ids, pii_flags=[0] * len(prefix_ids))
            sess.append_token_ids(pii_ids, pii_flags=[1] * len(pii_ids))
            sess.append_token_ids(suffix_ids, pii_flags=[0] * len(suffix_ids))
            if max_rep == 0:
                rep_c = sess.evict_pii(policy=Policy.ZRKV_SCRUB, scan_residual=True)
            else:
                rep_c = sess.evict_pii(
                    policy=Policy.ZRKV_SCRUB_REPAIR,
                    max_repair_tokens=max_rep,
                    scan_residual=True,
                )
            curve_kl_ids = kl_prompt_ids[: min(50, len(kl_prompt_ids))]
            curve_ora = oracle_logits[: len(curve_kl_ids)]
            pol_logits = [sess.next_token_logits(pids).cpu() for pids in curve_kl_ids]
            kls = mean_kl_divergence(curve_ora, pol_logits)
            mean_kl = float(sum(kls) / len(kls)) if kls else 0.0
            ppl = compute_perplexity(sess, eval_ids)

            per_seed_repair_curve.append(
                {
                    "seed": seed,
                    "repair_fraction": frac,
                    "repair_tokens": rep_c.repair_tokens,
                    "repair_latency_ms": rep_c.repair_latency_ms,
                    "residual_rows": rep_c.residual_rows,
                    "kl_vs_oracle": mean_kl,
                    "perplexity": ppl,
                }
            )

    # Item 3: KL by PII position (10/50/90%) and probe distance (0/32/128/256).
    print("[bench_end_to_end] Measuring KL by PII position & probe distance...", flush=True)
    raw_pos_dist = _measure_kl_by_pos_and_distance(
        engine,
        seeds=seeds,
        positions=list(config.get("pii_positions", [0.10, 0.50, 0.90])),
        distances=list(config.get("probe_distances", [0, 32, 128, 256])),
        seq_len=512,
    )
    pos_dist_summary: list[dict[str, Any]] = []
    for pf in sorted({r["pii_pos_frac"] for r in raw_pos_dist}):
        for dist in sorted({r["probe_distance"] for r in raw_pos_dist}):
            for pol_name in ("zrkv_scrub", "zrkv_scrub_repair", "p4_chunked_floor"):
                vals = [
                    float(r["kl"])
                    for r in raw_pos_dist
                    if r["pii_pos_frac"] == pf
                    and r["probe_distance"] == dist
                    and r["policy"] == pol_name
                ]
                if not vals:
                    continue
                ci = bootstrap_ci(vals, n_resamples=n_boot, seed=seeds[0])
                pos_dist_summary.append(
                    {
                        "pii_pos_frac": pf,
                        "probe_distance": dist,
                        "policy": pol_name,
                        "kl_mean": ci["mean"],
                        "kl_ci_low": ci["ci_low"],
                        "kl_ci_high": ci["ci_high"],
                        "n_seeds": len(vals),
                    }
                )

    policy_summary: list[dict[str, Any]] = []
    for pol in Policy:
        rows = [r for r in per_seed_policies if r["policy"] == pol.value]
        entry: dict[str, Any] = {"policy": pol.value, "n_seeds": len(rows)}
        for metric in (
            "latency_ms",
            "residual_rows",
            "freed_nonzero_bytes",
            "arena_tail_nonzero_bytes",
            "scratch_nonzero_bytes",
            "probe_nonzero_bytes",
            "pii_slots_nonzero_bytes",
            "repair_tokens",
            "kl_vs_oracle",
            "kl_vs_p4_chunked",
            "canary_extraction_rate",
            "canary_mean_logp",
            "control_mean_logp",
            "delta_logp",
            "canary_mean_rank",
            "control_mean_rank",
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
        for metric in ("kl_vs_oracle", "perplexity", "repair_latency_ms"):
            ci = bootstrap_ci([float(r[metric]) for r in rows], n_resamples=n_boot, seed=seeds[0])
            entry[f"{metric}_mean"] = ci["mean"]
            entry[f"{metric}_ci_low"] = ci["ci_low"]
            entry[f"{metric}_ci_high"] = ci["ci_high"]
        curve_summary.append(entry)

    floor_ci = bootstrap_ci(p4_floor_kls, n_resamples=n_boot, seed=seeds[0])
    result = {
        "metadata": collect_run_metadata(seed=seeds[0], seeds=seeds),
        "config": {
            "model_id": model_id,
            "load_in_4bit": load_in_4bit,
            "frozen_probes_path": str(frozen_path),
            "frozen_probes_sha256": frozen.get("sha256", ""),
            "num_kl_probes": num_kl_probes,
            "num_canary_probes": len(ext_prompt_ids),
            "canary_max_new_tokens": canary_max_tokens,
            "repair_curve_fractions": repair_fracs,
        },
        "p4_chunked_noise_floor_kl_mean": floor_ci["mean"],
        "p4_chunked_noise_floor_kl_ci": [floor_ci["ci_low"], floor_ci["ci_high"]],
        "policy_summary": policy_summary,
        "repair_curve_summary": curve_summary,
        "kl_by_pos_distance_summary": pos_dist_summary,
        "heatmap_snapshot": heatmap_snapshot,
        "raw_policies": per_seed_policies,
        "raw_repair_curve": per_seed_repair_curve,
        "raw_kl_by_pos_distance": raw_pos_dist,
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
    parser = argparse.ArgumentParser(description="Run RQ2 end-to-end benchmark.")
    parser.add_argument("--config", default="configs/experiment_default.yaml")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_end_to_end_benchmark(cfg, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
