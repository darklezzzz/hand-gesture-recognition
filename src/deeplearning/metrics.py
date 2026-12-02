"""Per-class classification metrics, confusion matrices and inspectable error reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def classification_metrics(true_ids: list[int], predicted_ids: list[int], classes: list[str]) -> dict:
    """Always include all configured classes; undefined ratios are explicitly zero."""
    if not classes or not all(isinstance(c, str) for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("Class names must be unique, non-empty strings.")
    if not all(classes):
        raise ValueError("Class names cannot be empty.")
    true, predicted = np.asarray(true_ids), np.asarray(predicted_ids)
    if true.ndim != 1 or predicted.ndim != 1 or not len(true) or len(true) != len(predicted):
        raise ValueError("Non-empty, equally sized label vectors are required.")
    for values in (true, predicted):
        if values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= len(classes):
            raise ValueError("Label IDs must be integers within the configured class range.")
    labels = list(range(len(classes)))
    matrix = confusion_matrix(true, predicted, labels=labels)
    report = classification_report(true, predicted, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    supports = matrix.sum(axis=1)
    normalized = np.divide(matrix, supports[:, None], out=np.zeros_like(matrix, dtype=float),
                           where=supports[:, None] != 0)
    per_class = []
    for index, label in enumerate(classes):
        tp = int(matrix[index, index])
        per_class.append({"class": label, "precision": float(report[label]["precision"]),
                          "recall": float(report[label]["recall"]), "f1": float(report[label]["f1-score"]),
                          "support": int(supports[index]), "predicted_count": int(matrix[:, index].sum()),
                          "true_positive": tp, "false_positive": int(matrix[:, index].sum()) - tp,
                          "false_negative": int(supports[index]) - tp})
    averages = {name: {metric: float(report[f"{name} avg"][key])
                       for metric, key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score"))}
                for name in ("macro", "weighted")}
    return {"classes": list(classes), "count": int(len(true)), "correct": int(np.trace(matrix)),
            "accuracy": float(np.trace(matrix) / len(true)), "per_class": per_class, **averages,
            "confusion_matrix": matrix.tolist(), "confusion_matrix_normalized_true": normalized.tolist(),
            "matrix_axes": {"rows": "true_class", "columns": "predicted_class"},
            "zero_division": 0, "macro_policy": "unweighted mean over every configured class, including absent classes"}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def error_analysis(records: list[dict], metrics: dict) -> dict:
    """Rank mistakes by model confidence; do not infer visual causes automatically."""
    classes = metrics["classes"]
    if len(records) != metrics["count"]:
        raise ValueError("Prediction count does not match classification metrics.")
    by_name = {label: index for index, label in enumerate(classes)}
    true_ids, predicted_ids = [], []
    seen = set()
    for record in records:
        if (record["image"] in seen or record["true_class"] not in by_name
                or record["predicted_class"] not in by_name):
            raise ValueError("Duplicate image or unknown prediction class.")
        seen.add(record["image"])
        expected = record["true_class"] == record["predicted_class"]
        if record["correct"] != expected or not np.isfinite(record["confidence"]) or not 0 <= record["confidence"] <= 1:
            raise ValueError("Inconsistent correctness flag or invalid confidence.")
        true_ids.append(by_name[record["true_class"]])
        predicted_ids.append(by_name[record["predicted_class"]])
    recalculated = classification_metrics(true_ids, predicted_ids, classes)
    if recalculated["confusion_matrix"] != metrics["confusion_matrix"]:
        raise ValueError("Prediction labels disagree with the confusion matrix.")
    mistakes = sorted((record for record in records if not record["correct"]),
                      key=lambda record: (-record["confidence"], record["image"]))
    matrix = metrics["confusion_matrix"]
    pairs = [{"true_class": true, "predicted_class": predicted, "count": matrix[i][j]}
             for i, true in enumerate(classes) for j, predicted in enumerate(classes)
             if i != j and matrix[i][j]]
    pairs.sort(key=lambda pair: (-pair["count"], by_name[pair["true_class"]], by_name[pair["predicted_class"]]))
    return {"error_count": len(mistakes), "correct_count": len(records) - len(mistakes),
            "confusion_pairs": pairs, "errors_by_descending_confidence": mistakes,
            "confidence_audit": {"threshold": 0.9, "errors_at_or_above_threshold": sum(
                record["confidence"] >= 0.9 for record in mistakes),
                "purpose": "descriptive audit only; not a tuned rejection threshold or calibration measurement"},
            "interpretation": "Visual causes require manual review; confidence is not a correctness guarantee."}


def save_classification_artifacts(metrics: dict, records: list[dict], output: Path) -> dict:
    analysis = error_analysis(records, metrics)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("classification_report", metrics), ("error_analysis", analysis)):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    rows = metrics["per_class"]
    write_csv(output / "classification_report.csv", rows, list(rows[0]))
    write_csv(output / "errors.csv", analysis["errors_by_descending_confidence"],
              ["image", "true_class", "predicted_class", "confidence", "correct"])
    write_csv(output / "confusion_pairs.csv", analysis["confusion_pairs"], ["true_class", "predicted_class", "count"])
    for field in ("confusion_matrix", "confusion_matrix_normalized_true"):
        values = [{"true_class": label, **dict(zip(metrics["classes"], row))}
                  for label, row in zip(metrics["classes"], metrics[field])]
        write_csv(output / f"{field}.csv", values, ["true_class", *metrics["classes"]])
    lines = ["# Classification report (test)", "",
             f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['count']}).", "",
             "| Class | Precision | Recall | F1 | Support | FP | FN |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['class']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
                     f"{row['support']} | {row['false_positive']} | {row['false_negative']} |")
    for name in ("macro", "weighted"):
        average = metrics[name]
        lines.append(f"| {name} average | {average['precision']:.4f} | {average['recall']:.4f} | "
                     f"{average['f1']:.4f} | {metrics['count']} | | |")
    lines.extend(["", "Matrix rows = true classes; columns = predicted classes.",
                  "Normalized matrix divides each row by its true support; absent rows remain zero.",
                  "Undefined precision/recall/F1 are zero; macro includes all configured classes.", "",
                  "## Error analysis", "", f"Errors: {analysis['error_count']}.", ""])
    if analysis["confusion_pairs"]:
        lines.extend(["| True | Predicted | Count |", "|---|---|---:|"])
        lines.extend(f"| {p['true_class']} | {p['predicted_class']} | {p['count']} |" for p in analysis["confusion_pairs"])
    else:
        lines.append("No errors in this evaluation. This does not guarantee perfect performance on new data.")
    lines.extend(["", "All mistakes are retained in errors.csv, ordered by descending confidence.",
                  "Image grids are examples; metrics use the entire test split.",
                  analysis["interpretation"], ""])
    (output / "classification_report.md").write_text("\n".join(lines), encoding="utf-8")
    save_metric_plots(metrics, output)
    return analysis


def save_metric_plots(metrics: dict, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for field, normalized in (("confusion_matrix", False), ("confusion_matrix_normalized_true", True)):
        matrix = np.array(metrics[field])
        figure = Figure(figsize=(9, 7))
        FigureCanvasAgg(figure)
        axis = figure.add_subplot(111)
        heatmap = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalized else max(1, int(matrix.max())))
        figure.colorbar(heatmap, ax=axis, label="Fraction of true class" if normalized else "Images")
        axis.set_xticks(range(len(metrics["classes"])), metrics["classes"], rotation=35, ha="right")
        axis.set_yticks(range(len(metrics["classes"])), metrics["classes"])
        axis.set(xlabel="Predicted class", ylabel="True class",
                 title="Confusion matrix: row-normalized" if normalized else "Confusion matrix: image counts")
        threshold = (1 if normalized else max(1, matrix.max())) / 2
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                value = matrix[i, j]
                axis.text(j, i, f"{value:.1%}" if normalized else str(value), ha="center", va="center",
                          fontsize=9, color="white" if value > threshold else "black")
        figure.tight_layout()
        figure.savefig(output / f"{field}.png", dpi=150)
    figure = Figure(figsize=(11, 5))
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    positions = np.arange(len(metrics["classes"]))
    for index, metric in enumerate(("precision", "recall", "f1")):
        axis.bar(positions + (index - 1) * 0.25, [row[metric] for row in metrics["per_class"]],
                 width=0.24, label=metric)
    axis.set_xticks(positions, metrics["classes"], rotation=20, ha="right")
    axis.set(ylim=(0, 1.05), ylabel="Score", title="Per-class precision, recall and F1")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "per_class_metrics.png", dpi=150)
