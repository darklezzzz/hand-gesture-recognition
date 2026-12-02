"""MobileNetV3 Small transfer learning with genuinely frozen feature blocks."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from deeplearning.config import MODELS_DIR, NUM_CLASSES


VISUAL_FEATURES = 1024
LANDMARK_FEATURES = 64
LANDMARK_INPUTS = 42


def _mobilenet_v3_small(pretrained: bool) -> nn.Module:
    if pretrained:
        # Keep the downloaded, hash-verified weights inside the project cache.
        torch.hub.set_dir(str(MODELS_DIR / "pretrained"))
    return mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)


class _FreezableFeatures(nn.Module):
    """Shared freezing policy for the convolutional MobileNet feature blocks."""

    features: nn.Sequential
    fine_tune_blocks: int

    def set_fine_tune_blocks(self, count: int) -> None:
        if not 0 <= count <= len(self.features):
            raise ValueError("Invalid number of fine-tuning blocks.")
        self.fine_tune_blocks = count
        for index, block in enumerate(self.features):
            block.requires_grad_(index >= len(self.features) - count)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        # requires_grad=False alone does not freeze BatchNorm running statistics.
        for index, block in enumerate(self.features):
            block.train(mode and index >= len(self.features) - self.fine_tune_blocks)
        return self


class MobileNetV3Small(_FreezableFeatures):
    def __init__(self, pretrained: bool = False, fine_tune_blocks: int = 0, num_classes: int = NUM_CLASSES):
        super().__init__()
        network = _mobilenet_v3_small(pretrained)
        self.features, self.avgpool, self.classifier = network.features, network.avgpool, network.classifier
        self.classifier[-1] = nn.Linear(self.classifier[-1].in_features, num_classes)
        self.set_fine_tune_blocks(fine_tune_blocks)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.avgpool(self.features(images))
        return self.classifier(torch.flatten(features, 1))


class MobileNetLandmarkFusion(_FreezableFeatures):
    """Late fusion: 1024-d MobileNet crop features + 64-d normalized-landmark features."""

    def __init__(self, pretrained: bool = False, fine_tune_blocks: int = 0, num_classes: int = NUM_CLASSES,
                 landmark_dim: int = LANDMARK_INPUTS, landmark_features: int = LANDMARK_FEATURES,
                 freeze_visual_head: bool = False):
        super().__init__()
        network = _mobilenet_v3_small(pretrained)
        self.features, self.avgpool = network.features, network.avgpool
        # MobileNet's own head up to (excluding) its final Linear: 576 -> 1024 visual features.
        self.visual_head = nn.Sequential(network.classifier[0], network.classifier[1], network.classifier[2])
        self.landmark_branch = nn.Sequential(
            nn.Linear(landmark_dim, landmark_features), nn.LayerNorm(landmark_features), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(landmark_features, landmark_features), nn.ReLU())
        # Keep classifier[0] as Identity (not a second Dropout after visual_head[2]) so
        # state_dict keys ('classifier.1.*') remain 100% compatible with saved checkpoints.
        self.classifier = nn.Sequential(nn.Identity(),
                                        nn.Linear(VISUAL_FEATURES + landmark_features, num_classes))
        self.landmark_dim = landmark_dim
        self.landmark_features = landmark_features
        self.set_fine_tune_blocks(fine_tune_blocks)
        self.set_visual_head_trainable(not freeze_visual_head)
        self.visual_modality_dropout = 0.0

    def set_fine_tune_blocks(self, count: int) -> None:
        super().set_fine_tune_blocks(count)
        self.set_visual_head_trainable(count > 0)

    def set_visual_head_trainable(self, trainable: bool) -> None:
        self.visual_head_trainable = bool(trainable)
        self.visual_head[0].requires_grad_(self.visual_head_trainable)

    def forward(self, images: torch.Tensor, landmarks: torch.Tensor | None = None,
                has_landmarks: torch.Tensor | None = None) -> torch.Tensor:
        """Fuse visual and landmark features.

        Modality dropout (ModDrop) is applied during training ONLY to samples with
        valid landmarks (has_landmarks > 0.5) so missing-landmark samples never
        collapse to all-zero classifier inputs. Following classic ModDrop, kept
        visual features are intentionally NOT rescaled by 1/(1-p): visual weights
        are warm-started from an image-only checkpoint calibrated at natural 1.0x
        scale, and eval/fallback samples also arrive unscaled.
        """
        pooled = torch.flatten(self.avgpool(self.features(images)), 1)
        visual_features = self.visual_head(pooled)
        batch = images.size(0)
        if landmarks is None:
            landmark_features = images.new_zeros((batch, LANDMARK_FEATURES))
            lm_present = torch.zeros((batch, 1), dtype=torch.bool, device=images.device)
        else:
            flat = landmarks.reshape(batch, -1).to(device=images.device, dtype=images.dtype)
            if flat.size(1) != LANDMARK_INPUTS:
                raise ValueError(f"Expected {LANDMARK_INPUTS} landmark values per sample; got {flat.size(1)}.")
            landmark_features = self.landmark_branch(flat)
            if has_landmarks is not None:
                # Missing hands contribute exactly zero, independent of the placeholder values.
                mask = has_landmarks.to(device=images.device, dtype=images.dtype).view(-1, 1)
                landmark_features = landmark_features * mask
                lm_present = mask > 0.5
            else:
                lm_present = torch.ones((batch, 1), dtype=torch.bool, device=images.device)
        if self.training and self.visual_modality_dropout > 0:
            keep = (torch.rand(batch, 1, device=images.device) >= self.visual_modality_dropout) | (~lm_present)
            visual_features = visual_features * keep.to(visual_features.dtype)
        return self.classifier(torch.cat([visual_features, landmark_features], dim=1))

    def load_visual_checkpoint(self, source_model: nn.Module, source_classes: list[str],
                               target_classes: list[str]) -> None:
        """Warm-start from MobileNetV3Small; zero landmark weights so initial logits equal the source."""
        if len(target_classes) != self.classifier[-1].out_features:
            raise ValueError("Target classes do not match the fusion classifier.")
        source_last = source_model.classifier[-1]
        if source_last.in_features != VISUAL_FEATURES or len(source_classes) != source_last.out_features:
            raise ValueError("Source must be a MobileNetV3Small classifier with matching classes.")
        self.features.load_state_dict(source_model.features.state_dict())
        self.visual_head[0].load_state_dict(source_model.classifier[0].state_dict())
        last = self.classifier[-1]
        with torch.no_grad():
            last.weight[:, VISUAL_FEATURES:].zero_()
            for index, label in enumerate(target_classes):
                if label in source_classes:
                    old_index = source_classes.index(label)
                    last.weight[index, :VISUAL_FEATURES].copy_(source_last.weight[old_index])
                    last.bias[index].copy_(source_last.bias[old_index])
        self.set_fine_tune_blocks(0)
