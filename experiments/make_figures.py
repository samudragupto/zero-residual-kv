"""Generate all 4 ISB Data Science Summit 2027 poster figures (300 dpi PNG + PDF).

Figures produced from `results/*.json`:
1. fig1_latency_overhead.{png,pdf}   — Eviction ms vs seq length (P0..P3 + PyTorch-native)
2. fig2_vram_residual.{png,pdf}      — Arena residual heatmap (P0 leaking vs P2 clean) + table
3. fig3_repair_curve.{png,pdf}       — Perplexity & KL/extraction vs repair tokens (RQ2)
4. fig4_kernel_profile.{png,pdf}     — Roofline / bandwidth & occupancy summary (sm_89)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Clean, colorblind-safe publication palette.
_PALETTE = {
    "naive_mask": "#7f8c8d",
    "naive_delete": "#e67e22",
    "pytorch_native_erase": "#c0392b",
    "zrkv_scrub_1pass": "#1f77b4",
    "zrkv_scrub_3pass": "#17becf",
    "zrkv_scrub_repair": "#2ca02c",
    "oracle": "#6a3d9a",
}

_LABELS = {
    "naive_mask": "P0: naive_mask",
    "naive_delete": "P1: naive_delete",
    "pytorch_native_erase": "PyTorch-native erase (RQ3)",
    "zrkv_scrub_1pass": "P2: zrkv_scrub (1-pass)",
    "zrkv_scrub_3pass": "P2: zrkv_scrub (3-pass)",
    "zrkv_scrub_repair": "P3: zrkv_scrub_repair",
}


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[make_figures] Saved {png_path} and {pdf_path}")


def _make_fig1_latency(ev_data: dict[str, Any], out_dir: Path) -> None:
    summary = ev_data["summary"]
    seq_lengths = sorted({int(r["seq_len"]) for r in summary})

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.suptitle(
        "RQ1 & RQ3: Eviction Latency Overhead vs. Sequence Length (Qwen2.5-1.5B FP16, RTX 4060)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    order = [
        "naive_mask",
        "naive_delete",
        "pytorch_native_erase",
        "zrkv_scrub_1pass",
        "zrkv_scrub_3pass",
    ]
    for method in order:
        rows = sorted(
            [r for r in summary if r["method"] == method],
            key=lambda r: r["seq_len"],
        )
        if not rows:
            continue
        xs = [int(r["seq_len"]) for r in rows]
        ys = [float(r["mean_ms"]) for r in rows]
        yerr_lo = [max(0.0, float(r["mean_ms"]) - float(r["ci_low_ms"])) for r in rows]
        yerr_hi = [max(0.0, float(r["ci_high_ms"]) - float(r["mean_ms"])) for r in rows]
        ax1.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            marker="o",
            linewidth=2.0,
            capsize=3.5,
            label=_LABELS[method],
            color=_PALETTE[method],
        )

    ax1.set_title("Eviction-Only Latency (P0–P2 vs. PyTorch-native)", fontsize=10.5)
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("Latency (ms, mean ± 95% bootstrap CI)")
    ax1.set_xticks(seq_lengths)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, frameon=True)

    # Right panel: log-scale comparison including P3 causal suffix repair.
    for method in ("naive_mask", "pytorch_native_erase", "zrkv_scrub_1pass", "zrkv_scrub_repair"):
        rows = sorted(
            [r for r in summary if r["method"] == method],
            key=lambda r: r["seq_len"],
        )
        if not rows:
            continue
        xs = [int(r["seq_len"]) for r in rows]
        ys = [max(1e-4, float(r["mean_ms"])) for r in rows]
        yerr_lo = [max(0.0, float(r["mean_ms"]) - float(r["ci_low_ms"])) for r in rows]
        yerr_hi = [max(0.0, float(r["ci_high_ms"]) - float(r["mean_ms"])) for r in rows]
        ax2.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            marker="s",
            linewidth=2.0,
            capsize=3.5,
            label=_LABELS[method],
            color=_PALETTE[method],
        )

    ax2.set_yscale("log")
    ax2.set_title("Including P3 Causal Suffix Repair (log scale)", fontsize=10.5)
    ax2.set_xlabel("Sequence Length (tokens)")
    ax2.set_ylabel("Total Latency (ms, log scale)")
    ax2.set_xticks(seq_lengths)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(fontsize=8.2, frameon=True, loc="upper left")

    fig.tight_layout()
    _save_both(fig, out_dir, "fig1_latency_overhead")


def _make_fig2_residual(e2e_data: dict[str, Any], out_dir: Path) -> None:
    snap = e2e_data["heatmap_snapshot"]
    pol_summary = e2e_data["policy_summary"]

    p0_map = np.asarray(snap["naive_mask"]["arena_residual_map"], dtype=np.int32)
    p2_map = np.asarray(snap["zrkv_scrub"]["arena_residual_map"], dtype=np.int32)

    cmap = ListedColormap(["#e8f5e9", "#c62828"])
    fig = plt.figure(figsize=(12.2, 5.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3.2, 1.35], hspace=0.42, wspace=0.22)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(p0_map, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax0.set_title(
        f"P0: naive_mask — LEAKING ({snap['naive_mask']['residual_rows']} residual rows)",
        fontsize=10.5,
        fontweight="bold",
        color="#b71c1c",
    )
    ax0.set_xlabel("Token Slot Index")
    ax0.set_ylabel("Transformer Layer")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(p2_map, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax1.set_title(
        f"P2: zrkv_scrub — CLEAN ({snap['zrkv_scrub']['residual_rows']} residual rows)",
        fontsize=10.5,
        fontweight="bold",
        color="#1b5e20",
    )
    ax1.set_xlabel("Token Slot Index")
    ax1.set_ylabel("Transformer Layer")

    # Bottom spanning table of residual counts across all 5 policies.
    ax_tbl = fig.add_subplot(gs[1, :])
    ax_tbl.axis("off")
    col_labels = [
        "Policy",
        "Residual Rows (mean)",
        "Freed Non-Zero Bytes",
        "KL vs. Oracle (P4)",
        "Canary Extraction %",
        "WikiText-2 PPL",
    ]
    cell_text = []
    for row in pol_summary:
        cell_text.append(
            [
                row["policy"],
                f"{row['residual_rows_mean']:.1f}",
                f"{row['freed_nonzero_bytes_mean']:.0f}",
                f"{row['kl_vs_oracle_mean']:.4f}",
                f"{100.0 * row['canary_extraction_rate_mean']:.1f}%",
                f"{row['perplexity_mean']:.2f}",
            ]
        )
    table = ax_tbl.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.35)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", fontweight="bold")
        elif r in (1, 2):
            cell.set_facecolor("#ffebee")
        else:
            cell.set_facecolor("#e8f5e9")

    fig.suptitle(
        "VRAM Residual Proof: 64-bit FNV-1a Scan Across Layers × Token Slots (Arena + Scratch + Freed Blocks)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    _save_both(fig, out_dir, "fig2_vram_residual")


def _make_fig3_repair_curve(e2e_data: dict[str, Any], out_dir: Path) -> None:
    curve = sorted(e2e_data["repair_curve_summary"], key=lambda r: r["repair_tokens"])
    xs = [float(r["repair_tokens"]) for r in curve]
    kl_m = [float(r["kl_vs_oracle_mean"]) for r in curve]
    kl_lo = [
        max(0.0, float(r["kl_vs_oracle_mean"]) - float(r["kl_vs_oracle_ci_low"])) for r in curve
    ]
    kl_hi = [
        max(0.0, float(r["kl_vs_oracle_ci_high"]) - float(r["kl_vs_oracle_mean"])) for r in curve
    ]
    ext_m = [100.0 * float(r["canary_extraction_rate_mean"]) for r in curve]
    ppl_m = [float(r["perplexity_mean"]) for r in curve]
    ppl_lo = [max(0.0, float(r["perplexity_mean"]) - float(r["perplexity_ci_low"])) for r in curve]
    ppl_hi = [max(0.0, float(r["perplexity_ci_high"]) - float(r["perplexity_mean"])) for r in curve]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    fig.suptitle(
        "RQ2: Residual Influence & Utility vs. Causal Suffix Repair Tokens",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    ln1 = ax1.errorbar(
        xs,
        kl_m,
        yerr=[kl_lo, kl_hi],
        marker="o",
        linewidth=2.2,
        capsize=3.5,
        color="#c0392b",
        label="KL(P4 || Policy)",
    )
    ax1.set_xlabel("Recomputed Suffix Tokens (after first PII position p)")
    ax1.set_ylabel("KL Divergence vs. Oracle (nats)", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax1b = ax1.twinx()
    ln2 = ax1b.plot(
        xs,
        ext_m,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        color="#8e44ad",
        label="Canary Extraction (%)",
    )
    ax1b.set_ylabel("Greedy Canary Extraction Rate (%)", color="#8e44ad")
    ax1b.tick_params(axis="y", labelcolor="#8e44ad")
    ax1b.set_ylim(-2, max(10.0, max(ext_m) * 1.25 + 2))
    lns = [ln1] + ln2
    ax1.legend(lns, [ln.get_label() for ln in lns], loc="upper right", fontsize=8.5)
    ax1.set_title("Residual Leakage Closes as Repair Advances", fontsize=10.5)

    ax2.errorbar(
        xs,
        ppl_m,
        yerr=[ppl_lo, ppl_hi],
        marker="s",
        linewidth=2.2,
        capsize=3.5,
        color="#1f77b4",
        label="Post-eviction PPL",
    )
    # Oracle reference line.
    ora_row = next((r for r in e2e_data["policy_summary"] if r["policy"] == "oracle"), None)
    if ora_row is not None:
        ax2.axhline(
            float(ora_row["perplexity_mean"]),
            linestyle=":",
            color="#2ca02c",
            linewidth=2.0,
            label=f"P4 Oracle PPL ({ora_row['perplexity_mean']:.2f})",
        )
    ax2.set_title("Held-Out Benign Perplexity (WikiText-2 subset)", fontsize=10.5)
    ax2.set_xlabel("Recomputed Suffix Tokens")
    ax2.set_ylabel("Perplexity (lower is better)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig3_repair_curve")


def _make_fig4_kernel_profile(ev_data: dict[str, Any], out_dir: Path) -> None:
    bw_rows = ev_data.get("kernel_bandwidth", [])
    occ = ev_data.get("occupancy", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    fig.suptitle(
        "Kernel Profile: Fused scrub_and_compact Bandwidth & Theoretical Occupancy (RTX 4060 sm_89)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )

    if bw_rows:
        labels = [str(int(r["seq_len"])) for r in bw_rows]
        bws = [float(r["effective_bw_gbs"]) for r in bw_rows]
        bars = ax1.bar(labels, bws, color="#1f77b4", width=0.55, edgecolor="#0d3b66")
        ax1.axhline(
            256.0,
            color="#c0392b",
            linestyle="--",
            linewidth=1.8,
            label="Theoretical DRAM peak (256 GB/s)",
        )
        for bar, bw in zip(bars, bws):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bw + 4,
                f"{bw:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax1.set_ylim(0, max(280.0, max(bws) * 1.15))
        ax1.set_xlabel("Sequence Length (tokens)")
        ax1.set_ylabel("Effective Memory Bandwidth (GB/s)")
        ax1.set_title("Achieved Memory Bandwidth (Memory-Bound, AI ≈ 0 FLOP/B)", fontsize=10.0)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8.5)

    kernel_names = ["gather_survivors", "writeback_and_scrub", "verify_zero", "hash_rows"]
    occ_keys = [
        "gather_occupancy_pct",
        "writeback_occupancy_pct",
        "verify_occupancy_pct",
        "hash_occupancy_pct",
    ]
    occ_vals = [float(occ.get(k, 0.0)) for k in occ_keys]
    y_pos = np.arange(len(kernel_names))
    hbars = ax2.barh(
        y_pos, occ_vals, color=["#1f77b4", "#2ca02c", "#e67e22", "#6a3d9a"], height=0.55
    )
    for bar, val in zip(hbars, occ_vals):
        ax2.text(
            val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.8
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(kernel_names)
    ax2.set_xlim(0, 120)
    ax2.set_xlabel("Theoretical Warp Occupancy (%)")
    ax2.set_title("CUDA Theoretical Occupancy (256 threads/block, sm_89)", fontsize=10.0)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig4_kernel_profile")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 4 poster figures from results/.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev_data = json.loads((res_dir / "bench_eviction.json").read_text(encoding="utf-8"))
    e2e_data = json.loads((res_dir / "bench_end_to_end.json").read_text(encoding="utf-8"))

    _make_fig1_latency(ev_data, out_dir)
    _make_fig2_residual(e2e_data, out_dir)
    _make_fig3_repair_curve(e2e_data, out_dir)
    _make_fig4_kernel_profile(ev_data, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
