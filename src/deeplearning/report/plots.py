"""Matplotlib plots for Week 8 report in a calm, muted academic palette."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from deeplearning.config import EXTENDED_GESTURE_CLASSES

# Calm, muted academic color palette (no bright default AI-style blues/neons).
PALETTE = {
    "slate": "#334155",
    "steel": "#475569",
    "teal": "#0F766E",
    "amber": "#B45309",
    "muted": "#94A3B8",
    "grid": "#CBD5E1",
}


def save_plots(
    out_dir: Path,
    model_rows: list[dict[str, Any]],
    mn15: dict[str, Any],
    final_fusion: dict[str, Any],
    experiments: dict[str, Any],
    final_history_path: Path,
) -> None:
    """Render and save the 5 Week 8 matplotlib figures into out_dir/plots/."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison (15 classes, 225 test images)
    fig = Figure(figsize=(8.2, 4.4), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    names = [r["label"] for r in model_rows]
    accs = [r["accuracy"] * 100 for r in model_rows]
    f1s = [r["macro_f1"] * 100 for r in model_rows]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color=PALETTE["steel"])
    ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color=PALETTE["teal"])
    for idx, (a, f) in enumerate(zip(accs, f1s)):
        ax.text(idx - w / 2, a + 1.0, f"{a:.1f}", ha="center", va="bottom", fontsize=8, color=PALETTE["slate"])
        ax.text(idx + w / 2, f + 1.0, f"{f:.1f}", ha="center", va="bottom", fontsize=8, color=PALETTE["slate"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Проценты (%)")
    ax.set_title("Сравнение моделей на 15 классах (test = 225 снимков)", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png", dpi=150)

    # 2. Per-class F1: mobilenet_15 vs fusion_final
    classes = list(EXTENDED_GESTURE_CLASSES)
    fig = Figure(figsize=(9.2, 4.6), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    f1_base = [mn15["per_class"][c]["f1"] for c in classes]
    f1_fin = [final_fusion["per_class"][c]["f1"] for c in classes]
    x = np.arange(len(classes))
    w = 0.38
    ax.bar(x - w / 2, f1_base, w, label="mobilenet_15 (image-only)", color=PALETTE["muted"])
    ax.bar(x + w / 2, f1_fin, w, label="fusion_final (v2)", color=PALETTE["teal"])
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("F1-мера")
    ax.set_title("F1 по каждому из 15 классов (test = 225 снимков)", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color=PALETTE["grid"])
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "per_class_f1.png", dpi=150)

    # 3. Confusion matrix of final model
    cm = np.asarray(final_fusion["confusion_matrix"], dtype=int)
    fig = Figure(figsize=(7.6, 6.8), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок fusion_final (217/225 = 96.44%)", fontsize=10.5)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=8,
                        color="white" if val > thresh else "#0F172A")
    fig.tight_layout()
    fig.savefig(plots_dir / "confusion_matrix_final.png", dpi=150)

    # 4. Learning curves of final model
    if final_history_path.exists():
        history = json.loads(final_history_path.read_text(encoding="utf-8"))
        epochs = [row["epoch"] for row in history]
        best_ep = min(history, key=lambda r: r["val_loss"])["epoch"]
        fig = Figure(figsize=(9.2, 3.8), dpi=150)
        FigureCanvasAgg(fig)
        for col, (metric, ylabel) in enumerate((("loss", "Cross-Entropy Loss"), ("accuracy", "Accuracy")), 1):
            ax = fig.add_subplot(1, 2, col)
            ax.plot(epochs, [r[f"train_{metric}"] for r in history], marker="o", ms=3, color=PALETTE["steel"], label="train")
            ax.plot(epochs, [r[f"val_{metric}"] for r in history], marker="s", ms=3, color=PALETTE["teal"], label="val")
            ax.axvline(best_ep, color=PALETTE["amber"], linestyle="--", linewidth=1.2, label=f"best epoch {best_ep}")
            ax.set_xlabel("Эпоха")
            ax.set_ylabel(ylabel)
            ax.set_title(f"fusion_final: {metric}", fontsize=10)
            ax.grid(alpha=0.35, color=PALETTE["grid"])
            ax.legend(frameon=False, fontsize=8)
            if metric == "accuracy":
                ax.set_ylim(0.35, 1.02)
        fig.tight_layout()
        fig.savefig(plots_dir / "learning_curves_final.png", dpi=150)

    # 5. Modality dropout grid plot (seed=42)
    grid = experiments["fusion_grid_seed42"]
    frozen_keys = ("C2_p00", "C3_p03", "C4_p05", "C1_ctrl_p07")
    ps = [grid[k]["visual_modality_dropout"] for k in frozen_keys]
    vlosses = [grid[k]["val_loss"] for k in frozen_keys]
    ft = grid["C5_ft_bestp"]
    fig = Figure(figsize=(6.8, 4.0), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(ps, vlosses, marker="o", linewidth=1.8, color=PALETTE["teal"], label="frozen backbone (seed=42)")
    ax.scatter([ft["visual_modality_dropout"]], [ft["val_loss"]], marker="D", s=55, color=PALETTE["amber"],
               label=f"finetune (p={ft['visual_modality_dropout']}, val_loss={ft['val_loss']:.4f})")
    for p, vl in zip(ps, vlosses):
        ax.text(p, vl + 0.008, f"{vl:.4f}", ha="center", va="bottom", fontsize=8.5, color=PALETTE["slate"])
    ax.set_xlabel("Visual Modality Dropout (p)")
    ax.set_ylabel("Validation Loss")
    ax.set_title("Сетка по visual_modality_dropout (val, seed=42)", fontsize=10.5)
    ax.set_xticks(ps)
    ax.set_ylim(0.10, 0.31)
    ax.grid(alpha=0.4, linestyle="--", color=PALETTE["grid"])
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "modality_dropout_grid.png", dpi=150)
