"""Custom CNN and model factory for the supported gesture class sets."""

from __future__ import annotations

import argparse

import torch
from torch import nn

from deeplearning.config import IMAGE_MEAN, IMAGE_STD, IMAGE_SIZE, NUM_CLASSES


ARCHITECTURES = ("GestureCNN", "MobileNetV3Small", "MobileNetLandmarkFusion")


def preprocessing_for(architecture: str, image_size: int) -> dict:
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {architecture}")
    mean, std = (IMAGE_MEAN, IMAGE_STD) if architecture == "GestureCNN" else (
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return {"image_size": image_size, "mean": list(mean), "std": list(std)}


def create_model(architecture: str = "GestureCNN", pretrained: bool = False,
                 fine_tune_blocks: int = 0, num_classes: int = NUM_CLASSES) -> nn.Module:
    if architecture == "GestureCNN":
        return GestureCNN(num_classes)
    if architecture == "MobileNetV3Small":
        from deeplearning.transfer import MobileNetV3Small
        return MobileNetV3Small(pretrained=pretrained, fine_tune_blocks=fine_tune_blocks, num_classes=num_classes)
    if architecture == "MobileNetLandmarkFusion":
        from deeplearning.transfer import MobileNetLandmarkFusion
        return MobileNetLandmarkFusion(pretrained=pretrained, fine_tune_blocks=fine_tune_blocks,
                                       num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {architecture}")


class GestureCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Raw logits: CrossEntropyLoss applies the required log-softmax itself.
        return self.classifier(self.features(images))


def model_summary(model: nn.Module, image_size: int = IMAGE_SIZE) -> str:
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    inputs = f"[N, 3, {image_size}, {image_size}]"
    if hasattr(model, "landmark_branch"):
        inputs += " + landmarks [N, 21, 2] + has_landmarks [N]"
    return (f"{model}\n\nInput: {inputs}\n"
            f"Output: [N, {model.classifier[-1].out_features}] logits\n"
            f"Parameters: {parameters:,}\nTrainable parameters: {trainable:,}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="GestureCNN")
    parser.add_argument("--fine-tune-blocks", type=int, default=0)
    args = parser.parse_args()
    image_size = args.image_size if args.image_size is not None else 224 if args.architecture.startswith("MobileNet") else IMAGE_SIZE
    if image_size < 32:
        parser.error("Image size must be at least 32.")
    try:
        model = create_model(args.architecture, fine_tune_blocks=args.fine_tune_blocks)
    except ValueError as error:
        parser.error(str(error))
    print(model_summary(model, image_size))


if __name__ == "__main__":
    main()
