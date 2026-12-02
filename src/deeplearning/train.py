"""Train a custom CNN or MobileNet transfer model; select by validation loss."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import time

import torch

from deeplearning.config import (
    BATCH_SIZE, CLASS_SETS, DATA_DIR, EARLY_STOPPING_PATIENCE, GESTURE_CLASSES, IMAGE_SIZE,
    LEARNING_RATE, MODELS_DIR, NUM_EPOCHS, OUTPUTS_DIR,
    PROCESSED_DATA_DIR, SEED, WEIGHT_DECAY, seed_everything,
)
from deeplearning.data import augmentation_settings, create_dataloaders, landmark_augmentation_settings
from deeplearning.hand_detection import (
    DEFAULT_LANDMARK_CACHE_NAME, load_landmark_cache, prepare_landmark_cache,
)
from deeplearning.model import ARCHITECTURES, create_model, model_summary, preprocessing_for
from deeplearning.training import EarlyStopping, load_checkpoint, resolve_device, save_learning_curves, run_epoch


def _git_provenance() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def train(root: Path = PROCESSED_DATA_DIR, run_name: str = "baseline", epochs: int = NUM_EPOCHS,
          batch_size: int = BATCH_SIZE, learning_rate: float = LEARNING_RATE,
          image_size: int = IMAGE_SIZE, patience: int = EARLY_STOPPING_PATIENCE,
          weight_decay: float = WEIGHT_DECAY, seed: int = SEED, device_name: str = "auto",
          num_workers: int = 0, models_dir: Path = MODELS_DIR, outputs_dir: Path = OUTPUTS_DIR,
          augmentation: bool = False, architecture: str = "GestureCNN",
          transfer_mode: str = "frozen", warmup_epochs: int = 5,
          backbone_learning_rate: float = 1e-4, pretrained: bool = True,
          classes: list[str] = GESTURE_CLASSES, init_checkpoint: Path | None = None,
          landmark_cache_path: Path | None = None,
          visual_modality_dropout: float = 0.0) -> dict:
    if classes not in list(CLASS_SETS.values()):
        raise ValueError("Unsupported class order.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("Run name must contain letters, digits, underscores or hyphens.")
    if epochs < 1 or patience < 1 or image_size < 32:
        raise ValueError("Epochs and patience must be positive; image size must be at least 32.")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Learning rate must be positive and finite; weight decay must be non-negative and finite.")
    preprocessing = preprocessing_for(architecture, image_size)
    fusion = architecture == "MobileNetLandmarkFusion"
    if not 0 <= visual_modality_dropout < 1 or (visual_modality_dropout and not fusion):
        raise ValueError("Visual modality dropout must be in [0, 1) and requires MobileNetLandmarkFusion.")
    transfer = architecture in ("MobileNetV3Small", "MobileNetLandmarkFusion")
    if transfer_mode not in ("frozen", "finetune"):
        raise ValueError("Transfer mode must be frozen or finetune.")
    fine_tuning = transfer and transfer_mode == "finetune"
    if fine_tuning and (warmup_epochs < 1 or warmup_epochs >= epochs):
        raise ValueError("Fine-tuning requires at least one warmup epoch and one subsequent epoch.")
    if not math.isfinite(backbone_learning_rate) or backbone_learning_rate <= 0:
        raise ValueError("Backbone learning rate must be positive and finite.")
    model_dir, output = models_dir / run_name, outputs_dir / run_name
    if model_dir.exists() or output.exists():
        raise ValueError("Run already exists. Choose a new --run-name to preserve previous results.")
    device = resolve_device(device_name)
    seed_everything(seed)
    if fusion:
        cache_path = landmark_cache_path if landmark_cache_path is not None else root / DEFAULT_LANDMARK_CACHE_NAME
        if not cache_path.exists():
            prepare_landmark_cache(root, classes, cache_path)
        landmark_cache = load_landmark_cache(root, classes, cache_path)
        loaders = create_dataloaders(root, batch_size, image_size, num_workers, seed,
                                     augment_train=augmentation, mean=preprocessing["mean"],
                                     std=preprocessing["std"], classes=classes,
                                     landmark_cache=landmark_cache, root_dir=root)
    else:
        loaders = create_dataloaders(root, batch_size, image_size, num_workers, seed,
                                     augment_train=augmentation, mean=preprocessing["mean"], std=preprocessing["std"],
                                     classes=classes)
    model = create_model(architecture, pretrained=transfer and pretrained and init_checkpoint is None,
                         num_classes=len(classes)).to(device)
    if init_checkpoint is not None:
        source_model, source = load_checkpoint(init_checkpoint, torch.device("cpu"))
        compatible = (source["architecture"] == architecture
                      or (fusion and source["architecture"] == "MobileNetV3Small"))
        if not compatible or source["preprocessing"] != preprocessing:
            raise ValueError("Initialization checkpoint must match architecture and preprocessing.")
        if fusion and source["architecture"] == "MobileNetV3Small":
            # MobileNetV3Small -> fusion: copy visual weights; zero landmark weights reproduce the source logits.
            model.load_visual_checkpoint(source_model.to(device), source["classes"], classes)
        else:
            state = source_model.state_dict()
            last = f"classifier.{len(model.classifier) - 1}"
            model.load_state_dict({key: value for key, value in state.items() if not key.startswith(last + ".")}, strict=False)
            with torch.no_grad():
                for index, label in enumerate(classes):
                    if label in source["classes"]:
                        old_index = source["classes"].index(label)
                        model.classifier[-1].weight[index].copy_(source_model.classifier[-1].weight[old_index])
                        model.classifier[-1].bias[index].copy_(source_model.classifier[-1].bias[old_index])
            if fusion:
                model.set_fine_tune_blocks(0)
        del source_model
    if fusion and transfer_mode == "frozen":
        # Keep the warm-started visual representation fixed; train only landmarks + fusion classifier.
        model.set_visual_head_trainable(False)
    if fusion:
        model.visual_modality_dropout = visual_modality_dropout
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate, weight_decay=weight_decay)
    stopping = EarlyStopping(patience)
    model_dir.mkdir(parents=True)
    output.mkdir(parents=True)
    manifest_path = root / "manifest.json"
    config = {"run_name": run_name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              **_git_provenance(), "platform": f"{platform.system()} {platform.machine()}",
              "architecture": architecture, "classes": classes, "seed": seed,
              "initialization_checkpoint": str(init_checkpoint.resolve()) if init_checkpoint else None,
              "initialization_sha256": hashlib.sha256(init_checkpoint.read_bytes()).hexdigest() if init_checkpoint else None,
              "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
              "weight_decay": weight_decay, "patience": patience, "device": str(device),
              "num_workers": num_workers, "torch_version": str(torch.__version__),
              "preprocessing": preprocessing,
              "pretrained_weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1" if transfer and pretrained else None,
              "transfer_mode": transfer_mode if transfer else None,
              "warmup_epochs": warmup_epochs if fine_tuning else 0,
              "fine_tune_blocks": 3 if fine_tuning else 0,
              "backbone_learning_rate": backbone_learning_rate if fine_tuning else None,
              "dataset_root": str(root.resolve()), "dataset_sizes": {s: len(l.dataset) for s, l in loaders.items()},
              "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None,
              "augmentation": (landmark_augmentation_settings if fusion else augmentation_settings)(augmentation),
              "class_counts": {split: {label: loader.dataset.targets.count(index)
                                       for index, label in enumerate(classes)}
                               for split, loader in loaders.items()},
              "class_balancing": "none; unweighted loss and ordinary shuffled sampling",
              "checkpoint_selection": "minimum validation cross-entropy loss"}
    if fusion:
        cache = loaders["train"].landmark_cache
        config["landmark_cache_path"] = str(Path(cache.get("cache_path", cache_path)).resolve())
        config["landmark_cache_sha256"] = cache.get("cache_sha256")
        config["visual_head_trainable"] = getattr(model, "visual_head_trainable", False)
        config["visual_modality_dropout"] = visual_modality_dropout
        config["landmark_cache"] = {key: cache[key] for key in (
            "cache_path", "cache_sha256", "detector_sha256", "dataset_manifest_sha256") if key in cache}
        if "summary" in cache and "splits" in cache["summary"]:
            config["landmark_coverage"] = {split: {key: row[key] for key in ("total", "detected", "missing", "coverage")}
                                           for split, row in cache["summary"]["splits"].items()}
        (output / "landmark_cache_report.json").write_text(
            json.dumps({"cache_path": config["landmark_cache_path"],
                        "cache_sha256": config["landmark_cache_sha256"],
                        "summary": cache.get("summary")}, indent=2) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = model_summary(model, image_size)
    (output / "model_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(f"Device: {device}; datasets: {config['dataset_sizes']}", flush=True)
    print(f"Training augmentation: {augmentation}; class counts: {config['class_counts']['train']}", flush=True)
    history = []
    started = time.perf_counter()
    best_epoch = 0
    checkpoint_path = model_dir / "best.pt"
    for epoch in range(1, epochs + 1):
        if fine_tuning and epoch == warmup_epochs + 1:
            model.set_fine_tune_blocks(3)
            optimizer.add_param_group({"params": [p for p in model.features.parameters() if p.requires_grad],
                                       "lr": backbone_learning_rate})
            stopping.bad_epochs = 0
            print("Fine-tuning: last 3 feature blocks unfrozen; early-stopping patience reset.", flush=True)
        epoch_start = time.perf_counter()
        training = run_epoch(model, loaders["train"], device, optimizer)
        validation = run_epoch(model, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": training["loss"], "train_accuracy": training["accuracy"],
               "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
               "seconds": time.perf_counter() - epoch_start,
               "stage": "finetune" if fine_tuning and epoch > warmup_epochs else "frozen" if transfer else "scratch",
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "learning_rates": [group["lr"] for group in optimizer.param_groups]}
        history.append(row)
        improved = stopping.update(validation["loss"])
        if improved:
            best_epoch = epoch
            checkpoint = {"format_version": 1, "architecture": architecture, "epoch": epoch,
                          "fine_tune_blocks": getattr(model, "fine_tune_blocks", 0),
                          "classes": classes, "preprocessing": config["preprocessing"],
                          "config": config, "val_metrics": validation,
                          "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"Epoch {epoch:02d}/{epochs}: train loss={training['loss']:.4f} acc={training['accuracy']:.2%} | "
              f"val loss={validation['loss']:.4f} acc={validation['accuracy']:.2%} | "
              f"{row['seconds']:.1f}s{' | BEST' if improved else ''}", flush=True)
        if stopping.should_stop and (not fine_tuning or epoch > warmup_epochs):
            print(f"Early stopping: validation loss did not improve for {patience} epochs.", flush=True)
            break
    save_learning_curves(history, output / "learning_curves.png", title=f"{architecture}: {run_name}")
    result = {"best_epoch": best_epoch, "best_val_loss": stopping.best_loss,
              "best_val_accuracy": history[best_epoch - 1]["val_accuracy"], "epochs_completed": len(history),
              "stopped_early": stopping.should_stop, "seconds": time.perf_counter() - started,
              "parameters": sum(p.numel() for p in model.parameters()), "checkpoint": str(checkpoint_path.resolve()),
              "trainable_parameters_at_best": history[best_epoch - 1]["trainable_parameters"],
              "output": str(output.resolve()), "test_evaluated": False}
    (output / "training_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Best checkpoint: {checkpoint_path} (epoch {best_epoch}); plots: {output / 'learning_curves.png'}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--class-set", choices=CLASS_SETS, default="fifteen")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--image-size", type=int, help="Default: 128 for GestureCNN, 224 for MobileNet")
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--augmentation", action="store_true", help="Augment train only; val/test remain deterministic")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="GestureCNN")
    parser.add_argument("--transfer-mode", choices=("frozen", "finetune"), default="frozen")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-4)
    parser.add_argument("--landmark-cache", type=Path, help="Path to precomputed landmarks JSON cache")
    parser.add_argument("--visual-modality-dropout", type=float, default=0.0,
                        help="Fusion only: per-sample probability of hiding visual features during training")
    args = parser.parse_args()
    try:
        train(args.root if args.root is not None else PROCESSED_DATA_DIR if args.class_set == "fifteen" else DATA_DIR / "processed",
              args.run_name, args.epochs, args.batch_size, args.learning_rate,
              args.image_size if args.image_size is not None else 224 if args.architecture.startswith("MobileNet") else IMAGE_SIZE,
              args.patience, args.weight_decay, args.seed, args.device, args.num_workers,
              augmentation=args.augmentation, architecture=args.architecture, transfer_mode=args.transfer_mode,
              warmup_epochs=args.warmup_epochs, backbone_learning_rate=args.backbone_learning_rate,
              classes=CLASS_SETS[args.class_set], init_checkpoint=args.init_checkpoint,
              landmark_cache_path=args.landmark_cache,
              visual_modality_dropout=args.visual_modality_dropout)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
