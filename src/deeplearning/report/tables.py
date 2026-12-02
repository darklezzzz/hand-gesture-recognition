"""Fresh test recomputation, verification against saved JSONs, and deterministic tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import torch

from deeplearning.config import (
    BATCH_SIZE,
    EXTENDED_GESTURE_CLASSES,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)
from deeplearning.data import create_dataloaders
from deeplearning.hand_detection import DEFAULT_LANDMARK_CACHE_NAME, load_landmark_cache
from deeplearning.metrics import classification_metrics, error_analysis, write_csv
from deeplearning.report.plots import save_plots
from deeplearning.report.scenarios import run_smoothing_scenarios
from deeplearning.training import forward_batch, load_checkpoint, resolve_device

HISTORY_RUNS = ("baseline", "augmented", "mobilenet_frozen", "mobilenet_finetune")


def evaluate_checkpoint_fresh(
    checkpoint_path: Path,
    root: Path = PROCESSED_DATA_DIR,
    device_name: str = "auto",
    batch_size: int = BATCH_SIZE,
    use_landmarks: bool = True,
    reference_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Recompute test metrics from scratch and assert agreement with saved test_metrics.json."""
    device = resolve_device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    fusion = checkpoint["architecture"] == "MobileNetLandmarkFusion"
    classes = checkpoint["classes"]
    loader_kwargs = dict(
        mean=checkpoint["preprocessing"]["mean"],
        std=checkpoint["preprocessing"]["std"],
        classes=classes,
    )
    if fusion:
        cache = load_landmark_cache(root, classes, root / DEFAULT_LANDMARK_CACHE_NAME)
        loaders = create_dataloaders(
            root, batch_size, checkpoint["preprocessing"]["image_size"], 0,
            checkpoint["config"]["seed"], landmark_cache=cache, root_dir=root, **loader_kwargs,
        )
    else:
        loaders = create_dataloaders(
            root, batch_size, checkpoint["preprocessing"]["image_size"], 0,
            checkpoint["config"]["seed"], **loader_kwargs,
        )

    dataset = loaders["test"].dataset
    records, true_ids, pred_ids = [], [], []
    offset, total_loss = 0, 0.0
    with torch.inference_mode():
        for batch in loaders["test"]:
            if fusion and not use_landmarks:
                batch = (batch[0], batch[-1])
            logits, labels = forward_batch(model, batch, device)
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            total_loss += float(loss.item())
            labels_cpu = labels.cpu()
            probs = logits.softmax(dim=1).cpu()
            conf, pred = probs.max(dim=1)
            for idx in range(labels_cpu.size(0)):
                t_id, p_id = int(labels_cpu[idx].item()), int(pred[idx].item())
                true_ids.append(t_id)
                pred_ids.append(p_id)
                rec = {
                    "image": Path(dataset.samples[offset + idx][0]).relative_to(root).as_posix(),
                    "true_class": classes[t_id],
                    "predicted_class": classes[p_id],
                    "confidence": float(conf[idx].item()),
                    "correct": t_id == p_id,
                }
                if fusion:
                    rec["has_landmarks"] = bool(dataset.has_landmarks[offset + idx])
                records.append(rec)
            offset += labels_cpu.size(0)

    cls_metrics = classification_metrics(true_ids, pred_ids, classes)
    err_info = error_analysis(records, cls_metrics)
    avg_loss = total_loss / cls_metrics["count"]
    result = {
        "architecture": checkpoint["architecture"],
        "checkpoint": str(checkpoint_path.as_posix()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "val_loss": float(checkpoint["val_metrics"]["loss"]),
        "val_accuracy": float(checkpoint["val_metrics"]["accuracy"]),
        "accuracy": float(cls_metrics["accuracy"]),
        "correct": int(cls_metrics["correct"]),
        "count": int(cls_metrics["count"]),
        "errors": int(cls_metrics["count"] - cls_metrics["correct"]),
        "loss": float(avg_loss),
        "macro": cls_metrics["macro"],
        "weighted": cls_metrics["weighted"],
        "per_class": {row["class"]: row for row in cls_metrics["per_class"]},
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "confusion_matrix_normalized_true": cls_metrics["confusion_matrix_normalized_true"],
        "confusion_pairs": err_info["confusion_pairs"],
        "records": records,
        "use_landmarks": bool(use_landmarks if fusion else False),
    }

    if reference_metrics_path is not None:
        if not reference_metrics_path.exists():
            raise ValueError(f"Expected reference metrics file does not exist: {reference_metrics_path}")
        ref = json.loads(reference_metrics_path.read_text(encoding="utf-8"))
        if result["correct"] != int(ref["correct"]) or result["count"] != int(ref["count"]):
            raise ValueError(
                f"Recomputed correct/count ({result['correct']}/{result['count']}) disagrees with "
                f"{reference_metrics_path} ({ref['correct']}/{ref['count']})."
            )
        for key, fresh_val, ref_val in (
            ("loss", result["loss"], float(ref["loss"])),
            ("macro_f1", result["macro"]["f1"], float(ref["macro"]["f1"])),
            ("macro_precision", result["macro"]["precision"], float(ref["macro"]["precision"])),
        ):
            if not math.isclose(fresh_val, ref_val, abs_tol=1e-4, rel_tol=0.0):
                raise ValueError(
                    f"Recomputed {key}={fresh_val:.6f} disagrees with {reference_metrics_path} ({ref_val:.6f})."
                )
    return result


def generate_week8_report(
    out_dir: Path = OUTPUTS_DIR / "week8",
    root: Path = PROCESSED_DATA_DIR,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Recompute all Week 8 metrics from scratch, verify against saved JSONs, and write tables + plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = list(EXTENDED_GESTURE_CLASSES)

    targets = [
        ("cnn15_20ep", "GestureCNN (20 ep)", MODELS_DIR / "w8_cnn15_s42" / "best.pt",
         OUTPUTS_DIR / "w8_cnn15_s42" / "test_metrics.json", True),
        ("cnn15_aug_long", "GestureCNN (80 ep, aug)", MODELS_DIR / "w8_cnn15_aug_long_s123" / "best.pt",
         OUTPUTS_DIR / "w8_cnn15_aug_long_s123" / "test_metrics.json", True),
        ("mobilenet_15", "MobileNetV3Small (image-only)", MODELS_DIR / "mobilenet_15" / "best.pt",
         OUTPUTS_DIR / "mobilenet_15" / "test_metrics.json", True),
        ("fusion_v1", "Fusion v1 (код до исправлений)", MODELS_DIR / "mobilenet_landmark_fusion_15" / "best.pt",
         OUTPUTS_DIR / "mobilenet_landmark_fusion_15" / "test_metrics.json", True),
        ("fusion_final", "Fusion v2 (fusion_final)", MODELS_DIR / "fusion_final" / "best.pt",
         OUTPUTS_DIR / "w8_fusion_ctrl_p07_s123" / "test_metrics.json", True),
        ("fusion_final_ablation", "Fusion v2 (--without-landmarks)", MODELS_DIR / "fusion_final" / "best.pt",
         out_dir / "final_fusion_ablation_no_landmarks" / "test_metrics.json", False),
    ]

    evals: dict[str, dict[str, Any]] = {}
    model_rows: list[dict[str, Any]] = []
    for key, label, ckpt_path, ref_json, use_lm in targets:
        res = evaluate_checkpoint_fresh(
            ckpt_path, root=root, device_name=device_name,
            use_landmarks=use_lm, reference_metrics_path=ref_json,
        )
        evals[key] = res
        is_ablation = key == "fusion_final_ablation"
        model_rows.append({
            "key": key,
            "label": label,
            "architecture": res["architecture"],
            "parameters": res["parameters"],
            "epoch": res["checkpoint_epoch"],
            "val_loss": None if is_ablation else round(res["val_loss"], 6),
            "val_accuracy": None if is_ablation else round(res["val_accuracy"], 6),
            "test_loss": round(res["loss"], 6),
            "accuracy": round(res["accuracy"], 6),
            "correct": res["correct"],
            "count": res["count"],
            "errors": res["errors"],
            "macro_precision": round(res["macro"]["precision"], 6),
            "macro_recall": round(res["macro"]["recall"], 6),
            "macro_f1": round(res["macro"]["f1"], 6),
            "use_landmarks": res["use_landmarks"],
        })

    # 1. Model comparison CSV + MD
    write_csv(out_dir / "model_comparison.csv", model_rows, list(model_rows[0].keys()))
    mc_md = [
        "# Сравнение моделей на 15 классах (`data/processed15/test`, 225 снимков)",
        "",
        "| Модель | Архитектура | Эпоха | Val Loss | Test Accuracy | Ошибок | Test Loss | Macro-P | Macro-R | Macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in model_rows:
        val_loss_s = "—" if r["val_loss"] is None else f"{r['val_loss']:.4f}"
        mc_md.append(
            f"| {r['label']} | `{r['architecture']}` | {r['epoch']} | {val_loss_s} | "
            f"{r['accuracy']:.2%} ({r['correct']}/{r['count']}) | {r['errors']} | {r['test_loss']:.4f} | "
            f"{r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} |"
        )
    (out_dir / "model_comparison.md").write_text("\n".join(mc_md) + "\n", encoding="utf-8")

    # 2. Per-class precision/recall/F1
    mn15, fin, cnn_aug = evals["mobilenet_15"], evals["fusion_final"], evals["cnn15_aug_long"]
    pc_rows = []
    for c in classes:
        b, f, g = mn15["per_class"][c], fin["per_class"][c], cnn_aug["per_class"][c]
        pc_rows.append({
            "class": c,
            "support": b["support"],
            "cnn15_aug_f1": round(g["f1"], 6),
            "mobilenet15_precision": round(b["precision"], 6),
            "mobilenet15_recall": round(b["recall"], 6),
            "mobilenet15_f1": round(b["f1"], 6),
            "fusion_final_precision": round(f["precision"], 6),
            "fusion_final_recall": round(f["recall"], 6),
            "fusion_final_f1": round(f["f1"], 6),
            "delta_f1_vs_mobilenet15": round(f["f1"] - b["f1"], 6),
        })
    write_csv(out_dir / "per_class_metrics.csv", pc_rows, list(pc_rows[0].keys()))
    pc_md = [
        "# Метрики по классам (`data/processed15/test`, 15 снимков на класс)",
        "",
        "| Класс | CNN (80ep+aug) F1 | MobileNet15 P / R / F1 | Fusion Final P / R / F1 | Δ F1 |",
        "|---|---:|---|---|---:|",
    ]
    for r in pc_rows:
        pc_md.append(
            f"| `{r['class']}` | {r['cnn15_aug_f1']:.4f} | "
            f"{r['mobilenet15_precision']:.4f} / {r['mobilenet15_recall']:.4f} / {r['mobilenet15_f1']:.4f} | "
            f"{r['fusion_final_precision']:.4f} / {r['fusion_final_recall']:.4f} / {r['fusion_final_f1']:.4f} | "
            f"{r['delta_f1_vs_mobilenet15']:+.4f} |"
        )
    (out_dir / "per_class_metrics.md").write_text("\n".join(pc_md) + "\n", encoding="utf-8")

    # 3. Confusion matrices (absolute & row-normalized) for fusion_final
    for fname, matrix in (
        ("confusion_matrix_final.csv", fin["confusion_matrix"]),
        ("confusion_matrix_final_normalized.csv", fin["confusion_matrix_normalized_true"]),
    ):
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["true\\pred", *classes])
            for label, row in zip(classes, matrix):
                writer.writerow([label, *[round(v, 4) if isinstance(v, float) else v for v in row]])

    # 4. Directed confusion pairs comparison
    base_pairs = {(p["true_class"], p["predicted_class"]): p["count"] for p in mn15["confusion_pairs"]}
    fin_pairs = {(p["true_class"], p["predicted_class"]): p["count"] for p in fin["confusion_pairs"]}
    all_pairs = sorted(set(base_pairs) | set(fin_pairs), key=lambda k: (-max(base_pairs.get(k, 0), fin_pairs.get(k, 0)), k))
    pair_rows = [
        {
            "true_class": t,
            "predicted_class": p,
            "mobilenet_15": base_pairs.get((t, p), 0),
            "fusion_final": fin_pairs.get((t, p), 0),
            "delta": fin_pairs.get((t, p), 0) - base_pairs.get((t, p), 0),
        }
        for t, p in all_pairs
    ]
    write_csv(out_dir / "error_pairs.csv", pair_rows, ["true_class", "predicted_class", "mobilenet_15", "fusion_final", "delta"])
    ep_md = [
        "# Направленные пары ошибок (`mobilenet_15` vs `fusion_final`)",
        "",
        "| Истинный | Предсказанный | `mobilenet_15` | `fusion_final` | Δ |",
        "|---|---|---:|---:|---:|",
    ]
    for r in pair_rows:
        ep_md.append(f"| `{r['true_class']}` | `{r['predicted_class']}` | {r['mobilenet_15']} | {r['fusion_final']} | {r['delta']:+d} |")
    (out_dir / "error_pairs.md").write_text("\n".join(ep_md) + "\n", encoding="utf-8")

    # 5. Landmark subsets (detected vs missing) & landmark coverage
    cache = load_landmark_cache(root, classes, root / DEFAULT_LANDMARK_CACHE_NAME)
    has_lm_by_img = {r["image"]: r["has_landmarks"] for r in fin["records"]}
    subset_rows = []
    for subset_name, flag in (("detected_landmarks", True), ("missing_landmarks", False)):
        sub_b = [r for r in mn15["records"] if has_lm_by_img[r["image"]] is flag]
        sub_f = [r for r in fin["records"] if r["has_landmarks"] is flag]
        b_ok = sum(1 for r in sub_b if r["correct"])
        f_ok = sum(1 for r in sub_f if r["correct"])
        n = len(sub_f)
        subset_rows.append({
            "subset": subset_name,
            "count": n,
            "mobilenet15_correct": b_ok,
            "mobilenet15_accuracy": round(b_ok / n, 6) if n else 0.0,
            "fusion_final_correct": f_ok,
            "fusion_final_accuracy": round(f_ok / n, 6) if n else 0.0,
        })
    write_csv(out_dir / "landmark_subsets.csv", subset_rows, list(subset_rows[0].keys()))

    cov_rows = []
    for split in ("train", "val", "test"):
        sp = cache["summary"]["splits"][split]
        cov_rows.append({
            "scope": f"split:{split}",
            "total": sp["total"],
            "detected": sp["detected"],
            "missing": sp["missing"],
            "coverage": round(sp["coverage"], 6),
        })
    cov_rows.append({
        "scope": "split:total",
        "total": cache["summary"]["total"],
        "detected": cache["summary"]["detected"],
        "missing": cache["summary"]["missing"],
        "coverage": round(cache["summary"]["coverage"], 6),
    })
    for c in classes:
        cc = cache["summary"]["classes"][c]
        cov_rows.append({
            "scope": f"class:{c}",
            "total": cc["total"],
            "detected": cc["detected"],
            "missing": cc["missing"],
            "coverage": round(cc["coverage"], 6),
        })
    write_csv(out_dir / "landmark_coverage.csv", cov_rows, ["scope", "total", "detected", "missing", "coverage"])

    # 6. Experiments summary from experiments.json (with explicit ddof=1 note)
    exp = json.loads((out_dir / "experiments.json").read_text(encoding="utf-8"))
    ph = exp["post_hoc_sensitivity_checks"]
    exp_rows = []
    for cid, row in exp["fusion_grid_seed42"].items():
        exp_rows.append({
            "group": "grid_seed42",
            "id": cid,
            "run_name": row["run_name"],
            "transfer_mode": row["transfer_mode"],
            "moddrop_p": row["visual_modality_dropout"],
            "val_loss": round(row["val_loss"], 6),
            "val_accuracy": round(row["val_accuracy"], 6),
            "best_epoch": row["best_epoch"],
        })
    write_csv(out_dir / "experiments_summary.csv", exp_rows, list(exp_rows[0].keys()))

    exp_md = [
        "# Сводка экспериментов недели 8 (стандартное отклонение выборочное, `ddof=1`)",
        "",
        "## Сетка `MobileNetLandmarkFusion` (`seed=42`, выбор по `val_loss`)",
        "",
        "| ID | Run | Режим | ModDrop `p` | Best epoch | Val Loss | Val Accuracy |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in exp_rows:
        exp_md.append(
            f"| {r['id']} | `{r['run_name']}` | `{r['transfer_mode']}` | {r['moddrop_p']} | "
            f"{r['best_epoch']} | {r['val_loss']:.4f} | {r['val_accuracy']:.2%} |"
        )
    exp_md.extend([
        "",
        "## Парное сравнение `v1` (`7557f41`) vs `v2` (`f62d3e8`, 20 эпох, `p=0.7`) по 3 seed",
        "",
        "| Seed | `v1` Val Loss (`val_acc`, ep) | `v2` Val Loss (`val_acc`, ep) |",
        "|---:|---|---|",
    ])
    for r1, r2 in zip(ph["v1_pre_cleanup_paired_3seed"]["runs"], exp["control_3seed"]["runs"]):
        exp_md.append(
            f"| {r1['seed']} | {r1['val_loss']:.4f} ({r1['val_accuracy']:.2%}, ep {r1['best_epoch']}) | "
            f"{r2['val_loss']:.4f} ({r2['val_accuracy']:.2%}, ep {r2['best_epoch']}) |"
        )
    v1a, v2a = ph["v1_pre_cleanup_paired_3seed"]["aggregate"], exp["control_3seed"]["aggregate"]
    exp_md.append(
        f"| **Mean ± Std (`ddof=1`)** | **{v1a['val_loss_mean']:.4f} ± {v1a['val_loss_std']:.4f}** ({v1a['val_accuracy_mean']:.2%} ± {v1a['val_accuracy_std']:.2%}) | "
        f"**{v2a['val_loss_mean']:.4f} ± {v2a['val_loss_std']:.4f}** ({v2a['val_accuracy_mean']:.2%} ± {v2a['val_accuracy_std']:.2%}) |"
    )
    exp_md.extend([
        "",
        "## Последующие проверки чувствительности (`post_hoc_sensitivity_checks`, 3 seed, `ddof=1`)",
        "",
        "| Конфигурация | Val Loss (`mean ± std`) | Val Accuracy (`mean ± std`) | Test Accuracy (`mean ± std`) | Test Macro-F1 (`mean ± std`) |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, val_agg, test_key in (
        ("GestureCNN 20 ep (без аугм.)", exp["gesture_cnn_15"]["aggregate"], "w8_cnn15_20ep"),
        ("GestureCNN 80 ep (без аугм.)", ph["gesture_cnn_15_long_80ep"]["aggregate"], "w8_cnn15_long_80ep"),
        ("GestureCNN 80 ep (+аугм.)", ph["gesture_cnn_15_aug_long_80ep"]["aggregate"], "w8_cnn15_aug_long_80ep"),
        ("Fusion v2 20 ep (`p=0.7`, frozen)", exp["control_3seed"]["aggregate"], "final_fusion"),
    ):
        ta = ph["test_3seed_evaluations"][test_key]["aggregate"]
        exp_md.append(
            f"| {name} | {val_agg['val_loss_mean']:.4f} ± {val_agg['val_loss_std']:.4f} | "
            f"{val_agg['val_accuracy_mean']:.2%} ± {val_agg['val_accuracy_std']:.2%} | "
            f"{ta['test_accuracy_mean']:.2%} ± {ta['test_accuracy_std']:.2%} | "
            f"{ta['test_macro_f1_mean']:.4f} ± {ta['test_macro_f1_std']:.4f} |"
        )
    f40 = ph["fusion_p07_40ep"]["aggregate"]
    exp_md.append(
        f"| Fusion 40 ep (`p=0.7`, frozen, не принята: Δ < std) | "
        f"{f40['val_loss_mean']:.4f} ± {f40['val_loss_std']:.4f} | "
        f"{f40['val_accuracy_mean']:.2%} ± {f40['val_accuracy_std']:.2%} | — | — |"
    )
    (out_dir / "experiments_summary.md").write_text("\n".join(exp_md) + "\n", encoding="utf-8")

    # 7. Separate 6-class history table from outputs/history/
    hist_rows = []
    for run in HISTORY_RUNS:
        hdir = OUTPUTS_DIR / "history" / run
        if not (hdir / "test_metrics.json").exists():
            continue
        tm = json.loads((hdir / "test_metrics.json").read_text(encoding="utf-8"))
        cfg = json.loads((hdir / "config.json").read_text(encoding="utf-8"))
        hist_rows.append({
            "run": run,
            "architecture": cfg["architecture"],
            "classes": len(cfg["classes"]),
            "test_count": tm["count"],
            "val_loss": round(tm["checkpoint_val_metrics"]["loss"], 6),
            "test_accuracy": round(tm["accuracy"], 6),
            "test_correct": tm["correct"],
            "test_loss": round(tm["loss"], 6),
            "macro_f1": round(tm["macro"]["f1"], 6),
        })
    if hist_rows:
        write_csv(out_dir / "history_6class.csv", hist_rows, list(hist_rows[0].keys()))
        h_md = [
            "# Историческая справка: модели недель 3–6 (6 классов)",
            "",
            "> **Важно:** другой test-набор (`270` фото, 6 классов). Эти цифры нельзя напрямую сравнивать с 15-классовой задачей (`225` фото).",
            "",
            "| Прогон | Архитектура | Val Loss | Test Accuracy (270 фото) | Test Loss | Macro-F1 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in hist_rows:
            h_md.append(
                f"| `{r['run']}` | `{r['architecture']}` | {r['val_loss']:.4f} | "
                f"{r['test_accuracy']:.2%} ({r['test_correct']}/{r['test_count']}) | {r['test_loss']:.4f} | {r['macro_f1']:.4f} |"
            )
        (out_dir / "history_6class.md").write_text("\n".join(h_md) + "\n", encoding="utf-8")

    # 8. Deterministic smoothing & reaction scenarios
    scenarios = run_smoothing_scenarios(classes)
    if not all(s["passed"] for s in scenarios):
        raise ValueError("One or more deterministic smoothing scenarios failed.")
    (out_dir / "smoothing_scenarios.json").write_text(json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sm_md = [
        "# Детерминированная проверка сглаживания и реакций (`PredictionSmoother` / `FrameProcessor`)",
        "",
        "| Сценарий | Ожидаемое | Получено | Статус |",
        "|---|---|---|---|",
    ]
    for s in scenarios:
        sm_md.append(f"| {s['scenario']} | {s['expected']} | {s['actual']} | {'OK' if s['passed'] else 'FAIL'} |")
    (out_dir / "smoothing_scenarios.md").write_text("\n".join(sm_md) + "\n", encoding="utf-8")

    # 9. Plots
    save_plots(out_dir, model_rows, mn15, fin, exp, OUTPUTS_DIR / "w8_fusion_ctrl_p07_s123" / "history.json")

    # 10. Unified deterministic summary.json
    summary = {
        "dataset": "data/processed15 (1050 train / 225 val / 225 test, 15 classes)",
        "model_comparison_15class": model_rows,
        "landmark_subsets": subset_rows,
        "error_pairs": pair_rows,
        "history_6class_note": "Другой test-набор (270 фото, 6 классов); не смешивается с 15-классовой таблицей.",
        "history_6class": hist_rows,
        "smoothing_scenarios_all_passed": all(s["passed"] for s in scenarios),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
