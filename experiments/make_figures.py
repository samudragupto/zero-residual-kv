"""Generate all 5 ISB Data Science Summit 2027 poster figures (300 dpi PNG + PDF).

Every figure explicitly labels model, sequence length(s), and seed count.
1. fig1_latency_overhead.{png,pdf}             — RQ1/RQ3 eviction latency vs L=512..4096
2. fig2_vram_residual.{png,pdf}                — Heatmap (P0 vs P2) + 6-policy table
3. fig3_repair_curve.{png,pdf}                 — KL by PII pos & distance (w/ P4 floor) + repair curve
4. fig4_kernel_throughput_occupancy.{png,pdf}  — Kernel throughput & theoretical occupancy
5. fig5_p3_p4_speedup.{png,pdf}                — P3/P4 speedup vs PII position (10/50/90%)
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


def _fmt_kl(val: float) -> str:
    if val == 0.0:
        return "0"
    if abs(val) < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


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
    n_seeds = len(ev_data["metadata"].get("seeds") or [])
    model_short = ev_data["config"]["model_id"].split("/")[-1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.suptitle(
        f"RQ1 & RQ3: Eviction Latency vs. Sequence Length\n"
        f"({model_short} FP16 | L=512–4096 | n={n_seeds} seeds | RTX 4060 sm_89)",
        fontsize=11.8,
        fontweight="bold",
        y=1.04,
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

    ax1.set_title("Eviction-Only Latency (P0–P2 vs. PyTorch-native)", fontsize=10.3)
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("Latency (ms, mean ± 95% bootstrap CI)")
    ax1.set_xticks(seq_lengths)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, frameon=True)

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
    ax2.set_title("Including P3 Causal Suffix Repair (log scale)", fontsize=10.3)
    ax2.set_xlabel("Sequence Length (tokens)")
    ax2.set_ylabel("Total Latency (ms, log scale)")
    ax2.set_xticks(seq_lengths)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.set_ylim(1e-2, 1.2e3)
    ax2.legend(fontsize=8.2, frameon=True, loc="upper left")

    fig.tight_layout()
    _save_both(fig, out_dir, "fig1_latency_overhead")


def _make_fig2_residual(e2e_data: dict[str, Any], out_dir: Path) -> None:
    snap = e2e_data["heatmap_snapshot"]
    pol_summary = e2e_data["policy_summary"]
    n_seeds = len(e2e_data["metadata"].get("seeds") or [])
    model_short = e2e_data["config"]["model_id"].split("/")[-1]
    ctx_len = snap.get("naive_mask", {}).get("old_len", "?")

    p0_map = np.asarray(snap["naive_mask"]["arena_residual_map"], dtype=np.int32)
    p2_map = np.asarray(snap["zrkv_scrub"]["arena_residual_map"], dtype=np.int32)

    cmap = ListedColormap(["#e8f5e9", "#c62828"])
    fig = plt.figure(figsize=(13.0, 5.7))
    gs = gridspec.GridSpec(2, 2, height_ratios=[3.0, 1.65], hspace=0.44, wspace=0.20)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(p0_map, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax0.set_title(
        f"P0: naive_mask — LEAKING ({snap['naive_mask']['residual_rows']} residual rows, seed 1)",
        fontsize=10.0,
        fontweight="bold",
        color="#b71c1c",
    )
    ax0.set_xlabel("Token Slot Index")
    ax0.set_ylabel("Transformer Layer")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(p2_map, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax1.set_title(
        f"P2: zrkv_scrub — CLEAN ({snap['zrkv_scrub']['residual_rows']} residual rows, seed 1)",
        fontsize=10.0,
        fontweight="bold",
        color="#1b5e20",
    )
    ax1.set_xlabel("Token Slot Index")
    ax1.set_ylabel("Transformer Layer")

    ax_tbl = fig.add_subplot(gs[1, :])
    ax_tbl.axis("off")
    col_labels = [
        "Policy",
        "Residual\nRows",
        "In-Place PII\nBytes",
        "Freed NZ Bytes\n(Tail+Scr+Probe)",
        "KL vs. P4_full\n(unrounded)",
        "Canary\nExtract %",
        "Δ logP\n(can−ctl)",
        "PPL",
    ]
    cell_text = []
    for row in pol_summary:
        cell_text.append(
            [
                row["policy"],
                f"{row['residual_rows_mean']:.1f}",
                f"{row.get('pii_slots_nonzero_bytes_mean', 0.0):.0f}",
                f"{row['freed_nonzero_bytes_mean']:.0f}",
                _fmt_kl(float(row["kl_vs_oracle_mean"])),
                f"{100.0 * row['canary_extraction_rate_mean']:.1f}%",
                f"{row.get('delta_logp_mean', 0.0):+.2f}",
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
    table.set_fontsize(8.2)
    table.scale(1.0, 1.45)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", fontweight="bold")
        elif r in (1, 2, 3):
            cell.set_facecolor("#ffebee")
        else:
            cell.set_facecolor("#e8f5e9")

    fig.suptitle(
        f"VRAM Residual Proof & Leakage Summary ({model_short} FP16 | L≈{ctx_len} | n={n_seeds} seeds)\n"
        f"64-bit FNV-1a unique fingerprint scan: S_unique = H(pii) \\ H(non_pii)",
        fontsize=11.3,
        fontweight="bold",
        y=0.99,
    )
    _save_both(fig, out_dir, "fig2_vram_residual")


def _make_fig3_repair_and_kl(e2e_data: dict[str, Any], out_dir: Path) -> None:
    n_seeds = len(e2e_data["metadata"].get("seeds") or [])
    model_short = e2e_data["config"]["model_id"].split("/")[-1]
    curve = sorted(e2e_data["repair_curve_summary"], key=lambda r: r["repair_tokens"])
    pos_dist = e2e_data.get("kl_by_pos_distance_summary", [])
    noise_floor = float(e2e_data.get("p4_chunked_noise_floor_kl_mean", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.suptitle(
        f"RQ2: Residual Influence by PII Position, Probe Distance & Suffix Repair\n"
        f"({model_short} FP16 | n={n_seeds} seeds | P4_full vs P4_chunked floor = {_fmt_kl(noise_floor)})",
        fontsize=11.5,
        fontweight="bold",
        y=1.04,
    )

    if pos_dist:
        # Left panel: KL of P2 (scrubbed, no repair) vs probe distance, by PII position (10/50/90%),
        # with P3 and P4-vs-P4 chunked noise floor overlaid.
        for pf, col, mk in ((0.10, "#c0392b", "o"), (0.50, "#e67e22", "s"), (0.90, "#1f77b4", "^")):
            rows = sorted(
                [
                    r
                    for r in pos_dist
                    if abs(r["pii_pos_frac"] - pf) < 1e-6 and r["policy"] == "zrkv_scrub"
                ],
                key=lambda r: r["probe_distance"],
            )
            if not rows:
                continue
            xs = [int(r["probe_distance"]) for r in rows]
            ys = [max(1e-7, float(r["kl_mean"])) for r in rows]
            ax1.plot(
                xs, ys, marker=mk, linewidth=2.0, color=col, label=f"P2 (PII @ {int(pf*100)}%)"
            )

        p3_rows = sorted(
            [
                r
                for r in pos_dist
                if abs(r["pii_pos_frac"] - 0.50) < 1e-6 and r["policy"] == "zrkv_scrub_repair"
            ],
            key=lambda r: r["probe_distance"],
        )
        if p3_rows:
            ax1.plot(
                [int(r["probe_distance"]) for r in p3_rows],
                [max(1e-7, float(r["kl_mean"])) for r in p3_rows],
                marker="D",
                linestyle="--",
                linewidth=1.8,
                color="#2ca02c",
                label="P3 (PII @ 50%)",
            )
        nf_rows = sorted(
            [
                r
                for r in pos_dist
                if abs(r["pii_pos_frac"] - 0.50) < 1e-6 and r["policy"] == "p4_chunked_floor"
            ],
            key=lambda r: r["probe_distance"],
        )
        if nf_rows:
            ax1.plot(
                [int(r["probe_distance"]) for r in nf_rows],
                [max(1e-7, float(r["kl_mean"])) for r in nf_rows],
                marker="x",
                linestyle=":",
                linewidth=1.8,
                color="#34495e",
                label="P4 vs P4_chunked floor",
            )
        ax1.set_yscale("log")
        ax1.set_xlabel("Probe Distance After PII (tokens)")
        ax1.set_ylabel("KL(P4_full || Policy) [nats, log scale]")
        ax1.set_title("KL by PII Position & Probe Distance (L=512)", fontsize=10.2)
        ax1.grid(True, which="both", linestyle="--", alpha=0.32)
        ax1.legend(fontsize=8.0, loc="best")
    else:
        ax1.text(0.5, 0.5, "No position-distance data", ha="center", va="center")

    # Right panel: Repair-cost curve (unrounded KL vs recomputed suffix tokens + noise floor).
    xs = [float(r["repair_tokens"]) for r in curve]
    kl_m = [max(1e-7, float(r["kl_vs_oracle_mean"])) for r in curve]
    ax2.plot(
        xs, kl_m, marker="o", linewidth=2.2, color="#c0392b", label="KL(P4_full || P3_partial)"
    )
    if noise_floor > 0:
        ax2.axhline(
            noise_floor,
            linestyle=":",
            color="#34495e",
            linewidth=1.8,
            label=f"P4 chunked floor ({_fmt_kl(noise_floor)})",
        )
    ax2.set_yscale("log")
    ax2.set_xlabel("Recomputed Suffix Tokens (after first PII position p)")
    ax2.set_ylabel("KL Divergence vs. P4_full [nats, log scale]")
    ax2.set_title("KL vs. Suffix Repair Tokens (log scale)", fontsize=10.2)
    ax2.grid(True, which="both", linestyle="--", alpha=0.32)
    ax2.legend(fontsize=8.3, loc="best")

    fig.tight_layout()
    _save_both(fig, out_dir, "fig3_repair_curve")


def _make_fig4_throughput_occupancy(ev_data: dict[str, Any], out_dir: Path) -> None:
    bw_rows = ev_data.get("kernel_bandwidth", [])
    occ = ev_data.get("occupancy", {})
    n_seeds = len(ev_data["metadata"].get("seeds") or [])
    model_short = ev_data["config"]["model_id"].split("/")[-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.suptitle(
        f"Kernel Throughput and Theoretical Occupancy\n"
        f"({model_short} FP16 KV layout | L=512–4096 | n={n_seeds} seeds | RTX 4060 sm_89)",
        fontsize=11.6,
        fontweight="bold",
        y=1.04,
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
        ax1.set_ylabel("Effective Memory Throughput (GB/s)")
        ax1.set_title("Achieved Throughput (L=512 L2-resident; ncu blocked by host)", fontsize=9.8)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8.3)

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
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.8,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(kernel_names)
    ax2.set_xlim(0, 120)
    ax2.set_xlabel("Theoretical Warp Occupancy (%)")
    ax2.set_title("CUDA Theoretical Occupancy (256 threads/block, sm_89)", fontsize=9.8)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig4_kernel_throughput_occupancy")


def _make_fig5_p3_p4_speedup(pos_data: dict[str, Any], out_dir: Path) -> None:
    summary = pos_data["summary"]
    n_seeds = len(pos_data["metadata"].get("seeds") or [])
    model_short = pos_data["config"]["model_id"].split("/")[-1]
    seq_lengths = sorted({int(r["seq_len"]) for r in summary})
    positions = sorted({float(r["pii_pos_frac"]) for r in summary})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    fig.suptitle(
        f"P3 (Suffix Repair) vs. P4 (Oracle) Speedup Across PII Position\n"
        f"({model_short} FP16 | L=512–4096 | PII at 10%, 50%, 90% | n={n_seeds} seeds)",
        fontsize=11.6,
        fontweight="bold",
        y=1.04,
    )

    colors = ["#1f77b4", "#2ca02c", "#e67e22", "#6a3d9a"]
    for i, sl in enumerate(seq_lengths):
        rows = sorted(
            [r for r in summary if int(r["seq_len"]) == sl], key=lambda r: r["pii_pos_frac"]
        )
        xs = [100.0 * float(r["pii_pos_frac"]) for r in rows]
        ys = [float(r["speedup_mean"]) for r in rows]
        yerr_lo = [max(0.0, float(r["speedup_mean"]) - float(r["speedup_ci_low"])) for r in rows]
        yerr_hi = [max(0.0, float(r["speedup_ci_high"]) - float(r["speedup_mean"])) for r in rows]
        ax1.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            marker="o",
            linewidth=2.1,
            capsize=3.5,
            color=colors[i % len(colors)],
            label=f"L = {sl}",
        )
    ax1.axhline(1.0, linestyle="--", color="#7f8c8d", linewidth=1.4, label="Break-even (1.0×)")
    ax1.set_xticks([100.0 * p for p in positions])
    ax1.set_xticklabels([f"{int(100 * p)}%" for p in positions])
    ax1.set_xlabel("PII Start Position (% of context)")
    ax1.set_ylabel("Speedup (P4 latency / P3 latency, ×)")
    ax1.set_title("P3/P4 Speedup vs. PII Position", fontsize=10.3)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.4)

    # Right panel: raw P3 vs P4 ms at L=4096.
    max_l = max(seq_lengths)
    rows_max = sorted(
        [r for r in summary if int(r["seq_len"]) == max_l], key=lambda r: r["pii_pos_frac"]
    )
    xp = np.arange(len(rows_max))
    w = 0.36
    p3_ms = [float(r["p3_mean_ms"]) for r in rows_max]
    p4_ms = [float(r["p4_mean_ms"]) for r in rows_max]
    b1 = ax2.bar(xp - w / 2, p3_ms, w, color="#2ca02c", label="P3: zrkv_scrub_repair")
    b2 = ax2.bar(xp + w / 2, p4_ms, w, color="#6a3d9a", label="P4: oracle (full recompute)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 4,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"{int(100 * float(r['pii_pos_frac']))}%" for r in rows_max])
    ax2.set_xlabel("PII Start Position (% of context)")
    ax2.set_ylabel("Latency (ms, mean)")
    ax2.set_title(f"Absolute Latency at L = {max_l} tokens", fontsize=10.3)
    ax2.set_ylim(0, max(p4_ms) * 1.32)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.4, loc="upper right")

    fig.tight_layout()
    _save_both(fig, out_dir, "fig5_p3_p4_speedup")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 5 poster figures from results/.")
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
    _make_fig3_repair_and_kl(e2e_data, out_dir)
    _make_fig4_throughput_occupancy(ev_data, out_dir)

    pos_path = res_dir / "bench_position_speedup.json"
    if pos_path.is_file():
        pos_data = json.loads(pos_path.read_text(encoding="utf-8"))
        _make_fig5_p3_p4_speedup(pos_data, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
