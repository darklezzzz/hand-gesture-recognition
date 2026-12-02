"""Evaluate a saved best checkpoint, or predict a single hand-crop image."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from deeplearning.config import BATCH_SIZE, MODELS_DIR, OUTPUTS_DIR, SEED
from deeplearning.data import create_dataloaders
from deeplearning.dataset import load_rgb
from deeplearning.inference import GesturePredictor
from deeplearning.metrics import classification_metrics, save_classification_artifacts
from deeplearning.training import forward_batch, load_checkpoint, resolve_device


def predict_image(checkpoint_path: Path, image_path: Path, device_name: str = "auto") -> dict:
    predictor = GesturePredictor(checkpoint_path, device_name)
    image, landmarks = load_rgb(image_path), None
    if predictor.uses_landmarks:
        import numpy as np
        from deeplearning.hand_detection import DETECTOR_PATH, MediaPipeHandDetector, scale_landmarks_to_pixels

        if DETECTOR_PATH.exists():
            with MediaPipeHandDetector(DETECTOR_PATH, mode="image") as detector:
                raw_landmarks = detector.detect_image_landmarks(np.asarray(image, dtype=np.uint8))
                if raw_landmarks is not None:
                    landmarks = scale_landmarks_to_pixels(raw_landmarks, image.width, image.height)
    result = {"image": str(image_path), **predictor.predict(image, landmarks)}
    print(json.dumps(result, indent=2))
    return result


def save_prediction_grid(records: list[dict], output: Path, seed: int = SEED,
                          highest_confidence: bool = False) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not records:
        output.unlink(missing_ok=True)
        return
    selected = (sorted(records, key=lambda record: (-record["confidence"], record["image"]))[:18]
                if highest_confidence else random.Random(seed).sample(records, min(18, len(records))))
    columns = 6
    rows = (len(selected) + columns - 1) // columns
    figure = Figure(figsize=(15, rows * 3))
    FigureCanvasAgg(figure)
    for index, record in enumerate(selected, 1):
        axis = figure.add_subplot(rows, columns, index)
        axis.imshow(load_rgb(Path(record["image"])))
        axis.set_title(f"True: {record['true_class']}\nPred: {record['predicted_class']} ({record['confidence']:.1%})",
                       fontsize=9, color="darkgreen" if record["correct"] else "darkred")
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output, dpi=150)


DEFAULT_CHECKPOINT = (
    MODELS_DIR / "fusion_final" / "best.pt"
    if (MODELS_DIR / "fusion_final" / "best.pt").exists()
    else MODELS_DIR / "mobilenet_landmark_fusion_15" / "best.pt"
    if (MODELS_DIR / "mobilenet_landmark_fusion_15" / "best.pt").exists()
    else MODELS_DIR / "mobilenet_15" / "best.pt"
)


def evaluate(checkpoint_path: Path = DEFAULT_CHECKPOINT, root: Path | None = None,
             output: Path | None = None, batch_size: int = BATCH_SIZE,
             device_name: str = "auto", num_workers: int = 0, use_landmarks: bool = True) -> dict:
    """Fusion checkpoints receive cached test landmarks unless use_landmarks=False (ablation)."""
    device = resolve_device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    root = root if root is not None else Path(checkpoint["config"]["dataset_root"])
    output = output if output is not None else OUTPUTS_DIR / checkpoint["config"]["run_name"]
    fusion = checkpoint["architecture"] == "MobileNetLandmarkFusion"
    loader_arguments = dict(mean=checkpoint["preprocessing"]["mean"], std=checkpoint["preprocessing"]["std"],
                            classes=checkpoint["classes"])
    if fusion:
        from deeplearning.hand_detection import DEFAULT_LANDMARK_CACHE_NAME, load_landmark_cache
        cache_path = root / DEFAULT_LANDMARK_CACHE_NAME
        cache = load_landmark_cache(root, checkpoint["classes"], cache_path)
        loaders = create_dataloaders(root, batch_size, checkpoint["preprocessing"]["image_size"],
                                     num_workers, checkpoint["config"]["seed"],
                                     landmark_cache=cache, root_dir=root, **loader_arguments)
    else:
        loaders = create_dataloaders(root, batch_size, checkpoint["preprocessing"]["image_size"],
                                     num_workers, checkpoint["config"]["seed"], **loader_arguments)
    manifest = root / "manifest.json"
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    # One inference pass supplies loss, all class metrics and every displayed example.
    records = []
    dataset = loaders["test"].dataset
    offset, total_loss = 0, 0.0
    true_ids, predicted_ids = [], []
    with torch.inference_mode():
        for batch in loaders["test"]:
            if fusion and not use_landmarks:
                batch = (batch[0], batch[-1])  # image-only forward: the landmark branch contributes zeros
            logits, labels = forward_batch(model, batch, device)
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            labels = labels.cpu()
            if not torch.isfinite(loss).item():
                raise ValueError("Loss is not finite; evaluation cannot continue.")
            total_loss += loss.item()
            probabilities = logits.softmax(dim=1).cpu()
            confidence, predicted = probabilities.max(dim=1)
            for index in range(labels.size(0)):
                true_id, predicted_id = labels[index].item(), predicted[index].item()
                true_ids.append(true_id)
                predicted_ids.append(predicted_id)
                records.append({"image": dataset.samples[offset + index][0],
                                "true_class": checkpoint["classes"][true_id],
                                "predicted_class": checkpoint["classes"][predicted_id],
                                "confidence": confidence[index].item(), "correct": true_id == predicted_id,
                                "probabilities": dict(zip(checkpoint["classes"], probabilities[index].tolist()))})
                if fusion:
                    records[-1]["has_landmarks"] = dataset.has_landmarks[offset + index]
            offset += labels.size(0)
    classification = classification_metrics(true_ids, predicted_ids, checkpoint["classes"])
    metrics = {key: classification[key] for key in ("accuracy", "correct", "count", "macro", "weighted")}
    metrics["loss"] = total_loss / classification["count"]
    result = {**metrics, "split": "test", "device": str(device),
              "checkpoint": str(checkpoint_path.resolve()), "checkpoint_epoch": checkpoint["epoch"],
              "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
              "selection": "minimum validation loss", "classes": checkpoint["classes"],
              "checkpoint_val_metrics": checkpoint["val_metrics"],
              "architecture": checkpoint["architecture"], "preprocessing": checkpoint["preprocessing"],
              "dataset_root": str(root.resolve()), "dataset_manifest_sha256": manifest_hash,
              "same_dataset_as_training": manifest_hash is not None and manifest_hash == checkpoint["config"]["dataset_manifest_sha256"]}
    if fusion:
        cache = loaders["test"].landmark_cache
        test_coverage = {key: cache["summary"]["splits"]["test"][key] for key in ("total", "detected", "missing", "coverage")}
        result.update({"landmarks_used_in_evaluation": use_landmarks, "landmark_coverage": test_coverage,
                       "landmark_cache_sha256": cache["cache_sha256"],
                       "same_landmark_cache_as_training": cache["cache_sha256"] == checkpoint["config"].get(
                           "landmark_cache", {}).get("cache_sha256")})
    classification["provenance"] = {key: result[key] for key in (
        "checkpoint", "checkpoint_sha256", "checkpoint_epoch", "dataset_manifest_sha256", "device", "split")}
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output / "test_predictions.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    save_prediction_grid(records, output / "test_predictions.png", checkpoint["config"]["seed"])
    mistakes = [record for record in records if not record["correct"]]
    if mistakes:
        save_prediction_grid(mistakes, output / "test_mistakes.png", checkpoint["config"]["seed"])
    else:
        (output / "test_mistakes.png").unlink(missing_ok=True)
    save_prediction_grid(mistakes, output / "test_errors_by_confidence.png", highest_confidence=True)
    save_classification_artifacts(classification, records, output)
    print(f"Best checkpoint: epoch {checkpoint['epoch']}; device: {device}")
    print(f"Test: {metrics['correct']}/{metrics['count']} correct | accuracy={metrics['accuracy']:.2%} | loss={metrics['loss']:.4f}")
    print(f"Macro F1={metrics['macro']['f1']:.4f}; weighted F1={metrics['weighted']['f1']:.4f}")
    print(f"Metrics and prediction examples saved to {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image", type=Path, help="Predict one hand crop instead of evaluating test")
    parser.add_argument("--without-landmarks", action="store_true",
                        help="Ablation for fusion checkpoints: evaluate with the landmark input disabled")
    args = parser.parse_args()
    try:
        if args.image:
            predict_image(args.checkpoint, args.image, args.device)
        else:
            evaluate(args.checkpoint, args.root, args.output, args.batch_size, args.device, args.num_workers,
                     use_landmarks=not args.without_landmarks)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
