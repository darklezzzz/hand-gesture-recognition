"""Load a trained classifier once and share its exact deterministic preprocessing."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from deeplearning.data import build_transforms
from deeplearning.training import load_checkpoint, resolve_device


class GesturePredictor:
    def __init__(self, checkpoint_path: Path, device_name: str = "auto"):
        self.device = resolve_device(device_name)
        self.model, self.checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.uses_landmarks = self.checkpoint.get("architecture") == "MobileNetLandmarkFusion"
        preprocessing = self.checkpoint["preprocessing"]
        self.transform = build_transforms(preprocessing["image_size"], mean=preprocessing["mean"],
                                          std=preprocessing["std"])

    def predict(self, image: Image.Image, landmarks: np.ndarray | None = None) -> dict:
        """Landmarks (21x2/21x3, any isotropic xy units) are used only by fusion checkpoints."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        inputs = (tensor,)
        landmarks_used = False
        if self.uses_landmarks:
            if landmarks is not None:
                from deeplearning.hand_detection import normalize_landmarks

                points = torch.from_numpy(normalize_landmarks(landmarks)).unsqueeze(0).to(self.device)
                inputs = (tensor, points, torch.ones(1, device=self.device))
                landmarks_used = True
            else:
                inputs = (tensor, torch.zeros(1, 21, 2, device=self.device), torch.zeros(1, device=self.device))
                landmarks_used = False
        with torch.inference_mode():
            probabilities = self.model(*inputs).softmax(dim=1)[0].cpu()
        if not torch.isfinite(probabilities).all():
            raise ValueError("Classifier produced non-finite scores.")
        index = probabilities.argmax().item()
        result = {"predicted_class": self.checkpoint["classes"][index],
                  "confidence": probabilities[index].item(), "checkpoint_epoch": self.checkpoint["epoch"],
                  "probabilities": dict(zip(self.checkpoint["classes"], probabilities.tolist()))}
        if self.uses_landmarks:
            result["landmarks_used"] = landmarks_used
        return result
