"""Import, inspect and split class-folder datasets without duplicate leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.datasets.folder import IMG_EXTENSIONS

from deeplearning.config import (
    CLASS_SETS,
    GESTURE_CLASSES,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SEED,
    SPLIT_RATIOS,
)

SPLITS = ("train", "val", "test")
SESSION_PATTERN = re.compile(r"^capture_([0-9a-f]{32})_\d+$")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    digest: str
    session: str | None


@dataclass
class Inspection:
    samples: list[Sample]
    broken: list[Path]
    issues: list[str]


def load_rgb(path: Path) -> Image.Image:
    """Use the same orientation and color conversion for inspection and training."""
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def inspect_dataset(root: Path, classes: list[str] = GESTURE_CLASSES) -> Inspection:
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    issues = []
    unexpected = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in classes)
    if unexpected:
        issues.append(f"Unexpected class directories: {', '.join(unexpected)}")
    loose = sorted(p.name for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)
    if loose:
        issues.append(f"Images outside class directories: {', '.join(loose)}")
    samples, broken = [], []
    for label in classes:
        directory = root / label
        if not directory.is_dir():
            issues.append(f"Missing class directory: {label}")
            continue
        count = 0
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMG_EXTENSIONS:
                continue
            try:
                image = load_rgb(path)
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError):
                broken.append(path)
                continue
            match = SESSION_PATTERN.fullmatch(path.stem)
            samples.append(Sample(path, label, digest, match.group(1) if match else None))
            count += 1
        if not count:
            issues.append(f"No readable images in class: {label}")
    labels_by_digest = defaultdict(set)
    for sample in samples:
        labels_by_digest[sample.digest].add(sample.label)
    for digest, labels in labels_by_digest.items():
        if len(labels) > 1:
            issues.append(f"Identical image has conflicting labels {sorted(labels)} (hash {digest[:12]})")
    return Inspection(samples, broken, issues)


def print_inspection(result: Inspection, classes: list[str] | None = None) -> None:
    counts = Counter(sample.label for sample in result.samples)
    labels = list(classes) if classes is not None else (list(dict.fromkeys(s.label for s in result.samples)) or GESTURE_CLASSES)
    print("Class distribution:")
    for label in labels:
        print(f"  {label:12s}: {counts[label]}")
    duplicates = len(result.samples) - len({sample.digest for sample in result.samples})
    print(f"Total: {len(result.samples)} | duplicate copies: {duplicates} | broken: {len(result.broken)}")
    for path in result.broken:
        print(f"  BROKEN: {path}")
    for issue in result.issues:
        print(f"  ISSUE: {issue}")


def require_valid(result: Inspection) -> None:
    if result.issues or result.broken:
        raise ValueError("Dataset validation failed. Run 'check' and fix the reported issues first.")


def import_dataset(source: Path, destination: Path) -> None:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate, non-nested directories.")
    result = inspect_dataset(source)
    print_inspection(result)
    require_valid(result)
    # Check all collisions before making any changes; existing images are never overwritten.
    copies = [(s.path, destination / s.path.relative_to(source)) for s in result.samples]
    for original, target in copies:
        if target.exists() and original.read_bytes() != target.read_bytes():
            raise ValueError(f"Destination file already exists with different content: {target}")
    for original, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(original, target)
    print(f"Imported {len(copies)} images into {destination}")


def group_samples(samples: list[Sample]) -> list[list[Sample]]:
    """Join exact duplicates and capture sessions, including transitive overlaps."""
    parents = list(range(len(samples)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, sample in enumerate(samples):
        keys = [("image", sample.digest)]
        if sample.session:
            keys.append(("session", sample.session))
        for key in keys:
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[find(index)].append(sample)
    return list(groups.values())


def split_dataset(source: Path, destination: Path, ratios=SPLIT_RATIOS, seed: int = SEED) -> dict:
    if len(ratios) != 3 or any(not math.isfinite(r) or r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError("Three positive finite split ratios must sum to 1.")
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate, non-nested directories.")
    if destination.exists() and any(p.name != ".gitkeep" for p in destination.iterdir()):
        raise ValueError("Output directory is not empty. Choose a new --output to preserve the existing split.")
    result = inspect_dataset(source)
    print_inspection(result)
    require_valid(result)
    groups = group_samples(result.samples)
    by_class = defaultdict(list)
    for group in groups:
        labels = {s.label for s in group}
        if len(labels) != 1:
            raise ValueError("A capture session spans multiple classes; collect each class in a separate session.")
        by_class[group[0].label].append(group)
    rng = random.Random(seed)
    assignments = {split: [] for split in SPLITS}
    for label in GESTURE_CLASSES:
        class_groups = by_class[label]
        if len(class_groups) < 3:
            raise ValueError(f"{label}: need at least 3 independent images/sessions for train/val/test; got {len(class_groups)}.")
        rng.shuffle(class_groups)
        # Large groups first; random tie order makes the result repeatable with the seed.
        class_groups.sort(key=len, reverse=True)
        total = sum(map(len, class_groups))
        counts = [0, 0, 0]
        for index, group in enumerate(class_groups):
            empty = [i for i, count in enumerate(counts) if count == 0]
            candidates = empty if len(class_groups) - index == len(empty) else range(3)
            selected = max(candidates, key=lambda i: total * ratios[i] - counts[i])
            assignments[SPLITS[selected]].extend(group)
            counts[selected] += len(group)
    manifest = {"seed": seed, "ratios": dict(zip(SPLITS, ratios)), "classes": GESTURE_CLASSES,
                "source": str(source), "samples": [], "counts": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        for split, samples in assignments.items():
            for label in GESTURE_CLASSES:
                (staging / split / label).mkdir(parents=True, exist_ok=True)
            for sample in samples:
                relative = sample.path.relative_to(source)
                target = staging / split / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sample.path, target)
                manifest["samples"].append({"source": relative.as_posix(), "path": f"{split}/{relative.as_posix()}",
                                            "class": sample.label, "split": split,
                                            "sha256_rgb": sample.digest, "session": sample.session})
            manifest["counts"][split] = dict(Counter(s.label for s in samples))
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Preserve an existing empty directory's .gitkeep, without deleting user files.
        destination.mkdir(exist_ok=True)
        for child in staging.iterdir():
            shutil.move(str(child), destination / child.name)
    print("\nSplit distribution (whole groups; ratios are approximate):")
    print(f"{'class':12s} {'train':>7s} {'val':>7s} {'test':>7s}")
    for label in GESTURE_CLASSES:
        print(f"{label:12s}" + "".join(f" {manifest['counts'][s].get(label, 0):7d}" for s in SPLITS))
    for split in SPLITS:
        print(f"{split}: {len(assignments[split])}")
    print(f"Saved dataset and manifest to {destination}")
    return manifest


def visualize_dataset(source: Path, output: Path, count: int = 18, seed: int = SEED) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if count < 1:
        raise ValueError("Sample count must be positive.")
    result = inspect_dataset(source)
    require_valid(result)
    samples = random.Random(seed).sample(result.samples, min(count, len(result.samples)))
    columns = min(6, len(samples))
    figure = Figure(figsize=(columns * 2.5, math.ceil(len(samples) / columns) * 2.8))
    FigureCanvasAgg(figure)
    for index, sample in enumerate(samples, 1):
        axis = figure.add_subplot(math.ceil(len(samples) / columns), columns, index)
        axis.imshow(load_rgb(sample.path))
        axis.set_title(sample.label)
        axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    print(f"Saved {len(samples)} examples to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Validate and count class images")
    check.add_argument("--root", type=Path, default=RAW_DATA_DIR)
    check.add_argument("--class-set", choices=CLASS_SETS, default="fifteen")
    check.add_argument("--remove-broken", action="store_true", help="Delete only images that cannot be decoded")
    importer = commands.add_parser("import", help="Copy an existing class-folder dataset")
    importer.add_argument("--source", type=Path, required=True)
    importer.add_argument("--output", type=Path, default=RAW_DATA_DIR)
    splitter = commands.add_parser("split", help="Create reproducible, leakage-free train/val/test folders")
    splitter.add_argument("--root", type=Path, default=RAW_DATA_DIR)
    splitter.add_argument("--output", type=Path, default=PROCESSED_DATA_DIR)
    splitter.add_argument("--ratios", type=float, nargs=3, default=SPLIT_RATIOS, metavar=("TRAIN", "VAL", "TEST"))
    splitter.add_argument("--seed", type=int, default=SEED)
    visualizer = commands.add_parser("visualize", help="Save a random example grid")
    visualizer.add_argument("--root", type=Path, default=RAW_DATA_DIR)
    visualizer.add_argument("--output", type=Path, default=OUTPUTS_DIR / "dataset_examples.png")
    visualizer.add_argument("--count", type=int, default=18)
    visualizer.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        if args.command == "check":
            classes = CLASS_SETS[args.class_set]
            result = inspect_dataset(args.root, classes=classes)
            print_inspection(result, classes=classes)
            if args.remove_broken:
                for path in result.broken:
                    path.unlink()
                print(f"Removed {len(result.broken)} broken files.")
                result = inspect_dataset(args.root, classes=classes)
                print_inspection(result, classes=classes)
            require_valid(result)
        elif args.command == "import":
            import_dataset(args.source, args.output)
        elif args.command == "split":
            split_dataset(args.root, args.output, args.ratios, args.seed)
        else:
            visualize_dataset(args.root, args.output, args.count, args.seed)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
