"""Shared epoch execution, early stopping, checkpoint loading and plots."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from deeplearning.config import CLASS_SETS
from deeplearning.diagnostics import get_device
from deeplearning.model import ARCHITECTURES, create_model, preprocessing_for


def resolve_device(name: str = "auto") -> torch.device:
    device = get_device() if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available on this device.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available on this device.")
    return device


def forward_batch(model: nn.Module, batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, labels) for (images, labels) or (images, landmarks, has_landmarks, labels)."""
    if len(batch) == 2:
        images, labels = batch
        return model(images.to(device)), labels.to(device)
    if len(batch) == 4:
        images, landmarks, has_landmarks, labels = batch
        return model(images.to(device), landmarks.to(device), has_landmarks.to(device)), labels.to(device)
    raise ValueError("Batches must contain (images, labels) or (images, landmarks, has_landmarks, labels).")


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> dict:
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    with torch.enable_grad() if training else torch.inference_mode():
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, labels = forward_batch(model, batch, device)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise ValueError("Loss is not finite; training/evaluation cannot continue.")
            if training:
                loss.backward()
                optimizer.step()
            batch_count = labels.size(0)
            total_loss += loss.item() * batch_count
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += batch_count
    if not count:
        raise ValueError("Cannot calculate metrics for an empty dataset.")
    return {"loss": total_loss / count, "accuracy": correct / count,
            "correct": correct, "count": count}


@dataclass
class EarlyStopping:
    patience: int
    best_loss: float = math.inf
    bad_epochs: int = 0

    def update(self, validation_loss: float) -> bool:
        """Return whether the current epoch improves validation loss."""
        if not math.isfinite(validation_loss):
            raise ValueError("Validation loss must be finite.")
        improved = validation_loss < self.best_loss
        if improved:
            self.best_loss = validation_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    # Checkpoints contain tensors and plain metadata, never a pickled model object.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture")
    if checkpoint.get("format_version") != 1 or architecture not in ARCHITECTURES:
        raise ValueError("Unsupported checkpoint architecture or format.")
    if checkpoint.get("classes") not in list(CLASS_SETS.values()):
        raise ValueError("Checkpoint class order does not match config.")
    preprocessing = checkpoint.get("preprocessing", {})
    size = preprocessing.get("image_size")
    if (not isinstance(size, int) or size < 32
            or preprocessing != preprocessing_for(architecture, size)):
        raise ValueError("Checkpoint preprocessing does not match its architecture.")
    # Complete state is stored; loading never downloads pretrained weights.
    model = create_model(architecture, pretrained=False,
                         fine_tune_blocks=checkpoint.get("fine_tune_blocks", 0),
                         num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def save_learning_curves(history: list[dict], output: Path, title: str = "GestureCNN") -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4))
    FigureCanvasAgg(figure)
    epochs = [row["epoch"] for row in history]
    best_epoch = min(history, key=lambda row: row["val_loss"])["epoch"]
    for index, metric in enumerate(("loss", "accuracy"), 1):
        axis = figure.add_subplot(1, 2, index)
        for split in ("train", "val"):
            values = [row[f"{split}_{metric}"] for row in history]
            axis.plot(epochs, values, marker="o", markersize=3, label=split)
        axis.axvline(best_epoch, color="darkgreen", linestyle="--", alpha=0.7,
                     label=f"best checkpoint: epoch {best_epoch}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric.capitalize())
        axis.set_title(f"{title}: {metric}")
        axis.grid(alpha=0.25)
        axis.legend()
        if metric == "accuracy":
            axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
