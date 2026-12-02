"""Deterministic Week 8 reporting package (tables, plots, smoothing checks, and benchmarks)."""

from deeplearning.report.benchmark import run_live_benchmark, run_smoke_pipeline
from deeplearning.report.plots import PALETTE, save_plots
from deeplearning.report.scenarios import run_smoothing_scenarios
from deeplearning.report.tables import HISTORY_RUNS, evaluate_checkpoint_fresh, generate_week8_report

__all__ = [
    "HISTORY_RUNS",
    "PALETTE",
    "evaluate_checkpoint_fresh",
    "generate_week8_report",
    "run_live_benchmark",
    "run_smoke_pipeline",
    "run_smoothing_scenarios",
    "save_plots",
]
