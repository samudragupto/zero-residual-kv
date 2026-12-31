"""Metrics: residual scanner, influence (KL & canary extraction), PPL, latency, stats."""

from zrkv.metrics.influence import (
    canary_extraction_hit,
    kl_divergence,
    mean_kl_divergence,
)
from zrkv.metrics.latency import benchmark_cuda_fn, measure_ttft_and_decode
from zrkv.metrics.perplexity import compute_perplexity, load_wikitext2_subset
from zrkv.metrics.residual import ResidualReport, ResidualScanner
from zrkv.metrics.stats import bootstrap_ci, collect_run_metadata, set_all_seeds

__all__ = [
    "ResidualReport",
    "ResidualScanner",
    "benchmark_cuda_fn",
    "bootstrap_ci",
    "canary_extraction_hit",
    "collect_run_metadata",
    "compute_perplexity",
    "kl_divergence",
    "load_wikitext2_subset",
    "mean_kl_divergence",
    "measure_ttft_and_decode",
    "set_all_seeds",
]
