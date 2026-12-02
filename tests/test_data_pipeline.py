"""Regression checks for data integrity, split leakage and camera collection."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from deeplearning.config import GESTURE_CLASSES
from deeplearning.data import create_dataloaders
from deeplearning.dataset import (
    Sample, group_samples, import_dataset, inspect_dataset, main, split_dataset, visualize_dataset,
)


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        for class_id, label in enumerate(GESTURE_CLASSES):
            directory = self.raw / label
            directory.mkdir(parents=True)
            for index in range(12):
                Image.new("RGB", (24, 20), (class_id * 30, index * 10, 50)).save(directory / f"{index}.png")

    def test_check_and_explicit_broken_removal(self):
        broken = self.raw / "fist" / "broken.jpg"
        broken.write_bytes(b"not an image")
        result = inspect_dataset(self.raw)
        self.assertEqual(result.broken, [broken])
        self.assertEqual(len(result.samples), 72)
        with patch("sys.argv", ["dataset", "check", "--root", str(self.raw), "--class-set", "six", "--remove-broken"]):
            main()
        self.assertFalse(broken.exists())

    def test_duplicates_and_sessions_never_cross_splits(self):
        folder = self.raw / "fist"
        # Same decoded pixels in a different file encoding.
        with Image.open(folder / "0.png") as image:
            image.save(folder / "duplicate.bmp")
        for index in (1, 2, 3):
            (folder / f"{index}.png").rename(folder / f"capture_{'a' * 32}_{index:06d}.png")
        output = self.root / "processed"
        first = split_dataset(self.raw, output)
        second = split_dataset(self.raw, self.root / "repeat")
        self.assertEqual(first, second)
        seen_hashes, seen_sessions = {}, {}
        for sample in first["samples"]:
            for key, seen in (("sha256_rgb", seen_hashes), ("session", seen_sessions)):
                if sample[key] is not None:
                    previous = seen.setdefault(sample[key], sample["split"])
                    self.assertEqual(previous, sample["split"])
        self.assertEqual(len(first["samples"]), 73)
        for split in ("train", "val", "test"):
            self.assertEqual(set(first["counts"][split]), set(GESTURE_CLASSES))
        with self.assertRaisesRegex(ValueError, "not empty"):
            split_dataset(self.raw, output)

    def test_transitive_session_and_duplicate_groups(self):
        samples = [Sample(Path("a"), "fist", "x", "s1"),
                   Sample(Path("b"), "fist", "x", "s2"),
                   Sample(Path("c"), "fist", "y", "s2")]
        self.assertEqual(len(group_samples(samples)), 1)

    def test_invalid_structure_labels_and_small_dataset(self):
        shutil.copy2(self.raw / "fist" / "0.png", self.raw / "peace" / "conflict.png")
        with self.assertRaisesRegex(ValueError, "validation failed"):
            split_dataset(self.raw, self.root / "invalid")
        (self.raw / "peace" / "conflict.png").unlink()
        for path in (self.raw / "fist").iterdir():
            if path.stem not in ("0", "1"):
                path.unlink()
        with self.assertRaisesRegex(ValueError, "at least 3"):
            split_dataset(self.raw, self.root / "small")
        self.assertFalse((self.root / "small").exists())
        (self.raw / "unknown").mkdir()
        self.assertTrue(any("Unexpected" in issue for issue in inspect_dataset(self.raw).issues))

    def test_import_is_repeatable_and_does_not_overwrite(self):
        target = self.root / "imported"
        import_dataset(self.raw, target)
        import_dataset(self.raw, target)
        self.assertEqual(len(inspect_dataset(target).samples), 72)
        existing = target / "fist" / "0.png"
        existing.write_bytes(b"user data")
        with self.assertRaisesRegex(ValueError, "different content"):
            import_dataset(self.raw, target)
        self.assertEqual(existing.read_bytes(), b"user data")

    def test_loader_shapes_labels_and_repeatability(self):
        output = self.root / "processed"
        split_dataset(self.raw, output)
        first = create_dataloaders(output, batch_size=4, image_size=32)
        second = create_dataloaders(output, batch_size=4, image_size=32)
        self.assertEqual(first["train"].dataset.class_to_idx,
                         {label: index for index, label in enumerate(GESTURE_CLASSES)})
        images, labels = next(iter(first["train"]))
        repeated_images, repeated_labels = next(iter(second["train"]))
        self.assertEqual(tuple(images.shape), (4, 3, 32, 32))
        self.assertEqual(images.dtype, torch.float32)
        self.assertTrue(torch.equal(images, repeated_images))
        self.assertTrue(torch.equal(labels, repeated_labels))
        self.assertGreaterEqual(images.min().item(), -1)
        self.assertLessEqual(images.max().item(), 1)
        for split in ("val", "test"):
            self.assertTrue(torch.equal(first[split].dataset[0][0], first[split].dataset[0][0]))

    def test_loader_rejects_leakage_after_manual_copy(self):
        output = self.root / "processed"
        split_dataset(self.raw, output)
        train_image = next((output / "train" / "fist").glob("*.png"))
        shutil.copy2(train_image, output / "test" / "fist" / "leaked.png")
        with self.assertRaisesRegex(ValueError, "Data leakage"):
            create_dataloaders(output)

    def test_visualization_and_invalid_ratios(self):
        output = self.root / "examples.png"
        visualize_dataset(self.raw, output, count=7)
        with Image.open(output) as image:
            image.verify()
        for ratios in ((0.5, 0.4, 0.4), (1, 0, 0), (float("nan"), 0.2, 0.2)):
            with self.assertRaises(ValueError):
                split_dataset(self.raw, self.root / "invalid", ratios)


if __name__ == "__main__":
    unittest.main()
