"""RGB transforms, optional training augmentation and reproducible DataLoaders."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from deeplearning.config import (
    BATCH_SIZE,
    CLASS_SETS,
    GESTURE_CLASSES,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    PROCESSED_DATA_DIR,
    SEED,
)
from deeplearning.dataset import (
    SPLITS,
    group_samples,
    inspect_dataset,
    load_rgb,
    require_valid,
)


def augmentation_settings(enabled: bool = False) -> dict:
    """Record the recipe; the supported labels preserve meaning under left/right mirroring."""
    if not enabled:
        return {"enabled": False}
    return {"enabled": True, "rotation_degrees": 10, "translate_fraction": [0.05, 0.05],
            "scale": [0.95, 1.05], "brightness": 0.2, "contrast": 0.2,
            "saturation": 0.1, "horizontal_flip_probability": 0.5,
            "interpolation": "bilinear", "fill_rgb": [128, 128, 128]}


def landmark_augmentation_settings(enabled: bool = False) -> dict:
    """Augmentation settings for multimodal models; rotation is 0 to preserve landmark alignment."""
    if not enabled:
        return {"enabled": False}
    return {"enabled": True, "rotation_degrees": 0, "translate_fraction": [0.05, 0.05], "scale": [0.95, 1.05],
            "brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "horizontal_flip_probability": 0.5,
            "flip_synchronized_with_landmarks": True, "interpolation": "bilinear", "fill_rgb": [128, 128, 128]}


def build_transforms(image_size: int = IMAGE_SIZE, augment: bool = False,
                     mean=IMAGE_MEAN, std=IMAGE_STD) -> transforms.Compose:
    """Keep evaluation deterministic; apply gentle perturbations only when requested."""
    if image_size < 1:
        raise ValueError("Image size must be positive.")
    operations = [transforms.Resize((image_size, image_size))]
    if augment:
        settings = augmentation_settings(True)
        operations.extend([
            transforms.RandomAffine(
                degrees=settings["rotation_degrees"], translate=settings["translate_fraction"],
                scale=settings["scale"], interpolation=transforms.InterpolationMode.BILINEAR,
                fill=tuple(settings["fill_rgb"])),
            transforms.ColorJitter(brightness=settings["brightness"], contrast=settings["contrast"],
                                   saturation=settings["saturation"]),
            transforms.RandomHorizontalFlip(settings["horizontal_flip_probability"]),
        ])
    return transforms.Compose(operations + [
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class GestureDataset(ImageFolder):
    """Keep numeric labels in config order instead of ImageFolder's alphabetical order."""

    def __init__(self, *args, classes: list[str] = GESTURE_CLASSES,
                 landmark_cache: dict | None = None, root_dir: Path | None = None,
                 flip_probability: float = 0.0, **kwargs):
        self.gesture_classes = list(classes)
        self.landmark_cache = landmark_cache
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.flip_probability = flip_probability
        super().__init__(*args, **kwargs)
        if self.landmark_cache is not None:
            self.cache_summary = self.landmark_cache.get("summary")
            self.has_landmarks = []
            for path, target in self.samples:
                rel = Path(path).relative_to(self.root_dir).as_posix() if self.root_dir else Path(path).name
                entry = self.landmark_cache.get("samples", {}).get(rel)
                self.has_landmarks.append(bool(entry.get("has_landmarks")) if entry else False)

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        actual = {p.name for p in Path(directory).iterdir() if p.is_dir()}
        if actual != set(self.gesture_classes):
            raise ValueError(f"Expected class directories {self.gesture_classes}; got {sorted(actual)}")
        classes = list(self.gesture_classes)
        return classes, {label: index for index, label in enumerate(classes)}

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.landmark_cache is None:
            if self.transform is not None:
                sample = self.transform(sample)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return sample, target

        rel = Path(path).relative_to(self.root_dir).as_posix() if self.root_dir else Path(path).name
        entry = self.landmark_cache.get("samples", {}).get(rel)
        if entry is None:
            raise ValueError(f"Landmark cache does not describe {rel}.")
        has_lm = float(1.0 if entry.get("has_landmarks") else 0.0)
        if has_lm:
            landmarks = torch.tensor(entry["landmarks"], dtype=torch.float32)
        else:
            landmarks = torch.zeros((21, 2), dtype=torch.float32)

        if self.flip_probability > 0 and torch.rand(1).item() < self.flip_probability:
            from PIL import ImageOps
            sample = ImageOps.mirror(sample)
            if has_lm:
                landmarks[:, 0] = -landmarks[:, 0]

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, landmarks, torch.tensor(has_lm, dtype=torch.float32), target


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def create_dataloaders(root: Path = PROCESSED_DATA_DIR, batch_size: int = BATCH_SIZE,
                       image_size: int = IMAGE_SIZE, num_workers: int = 0,
                       seed: int = SEED, augment_train: bool = False,
                       mean=IMAGE_MEAN, std=IMAGE_STD,
                       classes: list[str] = GESTURE_CLASSES,
                       landmark_cache: dict | None = None,
                       root_dir: Path | None = None) -> dict[str, DataLoader]:
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive; worker count cannot be negative.")
    all_samples = []
    split_by_path = {}
    for split in SPLITS:
        result = inspect_dataset(root / split, classes)
        require_valid(result)
        all_samples.extend(result.samples)
        split_by_path.update({s.path: split for s in result.samples})
    # Validate actual images, not just a manifest that could be stale or edited.
    for group in group_samples(all_samples):
        if len({split_by_path[s.path] for s in group}) > 1:
            raise ValueError("Data leakage: identical images or a capture session span multiple splits.")
        if len({s.label for s in group}) > 1:
            raise ValueError("An image or capture session has conflicting class labels.")
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("samples", [])
        if any("subject_id" in record for record in records):
            by_path = {record["path"]: record for record in records}
            subject_splits = {}
            for sample in all_samples:
                record = by_path.get(sample.path.relative_to(root).as_posix())
                if not record or record.get("sha256_rgb") != sample.digest or not record.get("subject_id"):
                    raise ValueError("Subject metadata is missing or stale for a dataset image.")
                split = split_by_path[sample.path]
                if subject_splits.setdefault(record["subject_id"], split) != split:
                    raise ValueError("Data leakage: a subject spans multiple splits.")
    loaders = {}
    effective_root = root if root_dir is None else root_dir
    for split in SPLITS:
        if landmark_cache is not None and augment_train and split == "train":
            settings = landmark_augmentation_settings(True)
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomAffine(
                    degrees=settings["rotation_degrees"], translate=settings["translate_fraction"],
                    scale=settings["scale"], interpolation=transforms.InterpolationMode.BILINEAR,
                    fill=tuple(settings["fill_rgb"])),
                transforms.ColorJitter(brightness=settings["brightness"], contrast=settings["contrast"],
                                       saturation=settings["saturation"]),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
            flip_prob = settings["horizontal_flip_probability"]
        else:
            transform = build_transforms(
                image_size, augment=augment_train and split == "train", mean=mean, std=std)
            flip_prob = 0.0

        dataset = GestureDataset(
            root / split, transform=transform, loader=load_rgb, classes=classes,
            landmark_cache=landmark_cache, root_dir=effective_root, flip_probability=flip_prob)
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size, shuffle=split == "train", num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
        )
        loaders[split].landmark_cache = landmark_cache
    return loaders


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate loaders and print one batch from every split")
    parser.add_argument("--root", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--class-set", choices=CLASS_SETS, default="fifteen")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        loaders = create_dataloaders(
            args.root, args.batch_size, args.image_size, args.num_workers, args.seed,
            classes=CLASS_SETS[args.class_set],
        )
        print(f"Class IDs: {loaders['train'].dataset.class_to_idx}")
        for split, loader in loaders.items():
            images, labels = next(iter(loader))
            print(f"{split}: {len(loader.dataset)} images, batch {tuple(images.shape)}, labels {labels.tolist()}")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
