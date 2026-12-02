"""Read-only inventory of saved classifiers for a defense: loads real checkpoints on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from deeplearning.config import MODELS_DIR, OUTPUTS_DIR
from deeplearning.training import load_checkpoint


RUNS = (
    "baseline",
    "augmented",
    "mobilenet_frozen",
    "mobilenet_finetune",
    "w8_cnn15_s42",
    "w8_cnn15_aug_long_s123",
    "mobilenet_15",
    "mobilenet_landmark_fusion_15",
    "fusion_final",
)


def _resolve_output_dir(name: str) -> Path:
    source_meta = MODELS_DIR / name / "SOURCE.json"
    if source_meta.exists():
        source_run = json.loads(source_meta.read_text())["source_run"]
        candidate = OUTPUTS_DIR / source_run
        if (candidate / "config.json").exists():
            return candidate
    if (OUTPUTS_DIR / name / "config.json").exists():
        return OUTPUTS_DIR / name
    return OUTPUTS_DIR / "history" / name


def inspect_run(name: str) -> dict:
    path = MODELS_DIR / name / "best.pt"
    output = _resolve_output_dir(name)
    model, checkpoint = load_checkpoint(path, torch.device("cpu"))
    config = json.loads((output / "config.json").read_text())
    history = json.loads((output / "history.json").read_text())
    summary = json.loads((output / "training_summary.json").read_text())
    test = json.loads((output / "test_metrics.json").read_text())
    best = min(history, key=lambda row: row["val_loss"])
    parameters = sum(p.numel() for p in model.parameters())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (config["classes"] != checkpoint["classes"] or config["architecture"] != checkpoint["architecture"]
            or checkpoint["epoch"] != best["epoch"] or summary["best_epoch"] != best["epoch"]
            or test["checkpoint_epoch"] != best["epoch"] or parameters != summary["parameters"]
            or model.classifier[-1].out_features != len(checkpoint["classes"])
            or not math.isclose(checkpoint["val_metrics"]["loss"], best["val_loss"], rel_tol=1e-6)
            or test["classes"] != checkpoint["classes"]
            or test.get("checkpoint_sha256", digest) != digest):
        raise ValueError(f"Inconsistent saved evidence for {name}.")
    if config.get("initialization_checkpoint"):
        source = Path(config["initialization_checkpoint"]).parent.name
        initialization = f"warm-start from {source} ({'15 -> 15 + landmarks' if len(checkpoint['classes']) == 15 and source == 'mobilenet_15' else '6 -> 15'})"
    elif checkpoint["architecture"] == "GestureCNN":
        initialization = "scratch: custom Conv/Linear layers, no pretrained loader"
    elif checkpoint["architecture"] == "MobileNetLandmarkFusion":
        initialization = "MobileNetV3Small visual backbone + landmark fusion head"
    else:
        initialization = "ImageNet IMAGENET1K_V1"
    report_path = output / "classification_report.json"
    if not report_path.exists():
        report_path = OUTPUTS_DIR / "history" / name / "classification_report.json"
    if not report_path.exists():
        report_path = OUTPUTS_DIR / "week6" / name / "classification_report.json"
    classification = json.loads(report_path.read_text()) if report_path.exists() else None
    return {"run": name, "architecture": checkpoint["architecture"], "classes": checkpoint["classes"],
            "class_count": len(checkpoint["classes"]), "parameters": parameters,
            "output_weight_shape": list(model.classifier[-1].weight.shape),
            "initialization": initialization, "pretrained_weights_recorded": config.get("pretrained_weights"),
            "initialization_checkpoint": config.get("initialization_checkpoint"),
            "augmentation": config.get("augmentation", {"enabled": False}),
            "transfer_mode": config.get("transfer_mode"), "best_epoch": checkpoint["epoch"],
            "epochs_completed": len(history), "first_train_accuracy": history[0]["train_accuracy"],
            "selected_epoch_train_accuracy": history[checkpoint["epoch"] - 1]["train_accuracy"],
            "validation_loss": checkpoint["val_metrics"]["loss"],
            "test_accuracy": test["accuracy"], "test_correct": test["correct"], "test_count": test["count"],
            "macro_f1": classification["macro"]["f1"] if classification else None,
            "checkpoint": str(path), "checkpoint_sha256": digest,
            "config": str(output / "config.json"), "history": str(output / "history.json"),
            "test_metrics": str(output / "test_metrics.json"), "preprocessing": checkpoint["preprocessing"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=RUNS, help="Inspect a single trained variant")
    parser.add_argument("--json", action="store_true", help="Print evidence as JSON")
    args = parser.parse_args()
    try:
        targets = (args.run,) if args.run else [name for name in RUNS if (MODELS_DIR / name / "best.pt").exists()]
        rows = [inspect_run(name) for name in targets]
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("SAVED TRAINED CLASSIFIERS (weights loaded and checked on CPU)")
    for row in rows:
        print(f"\n{row['run']}: {row['architecture']} | {row['class_count']} classes | {row['parameters']:,} parameters")
        print(f"  Initialization: {row['initialization']}")
        print(f"  Output weights: {row['output_weight_shape']}; selected epoch {row['best_epoch']}/{row['epochs_completed']}")
        print(f"  Saved test: {row['test_correct']}/{row['test_count']} = {row['test_accuracy']:.2%}")
        print(f"  Weights: {row['checkpoint']}")
        print(f"  History: {row['history']}")
    print("\nThese are trained variants of three classifier architectures (GestureCNN, MobileNetV3Small, MobileNetLandmarkFusion).")
    print("Test scores on 6 and 15 classes describe different tasks; they are not live-camera accuracy.")
    print("Initialization descriptions combine the implementation and saved metadata, not a forensic proof of training history.")


if __name__ == "__main__":
    main()
