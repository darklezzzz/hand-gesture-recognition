"""Train-only augmentation, reproducible previews and comparable experiment artifacts."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from deeplearning.config import GESTURE_CLASSES
from deeplearning.data import create_dataloaders
from deeplearning.evaluate import evaluate
from deeplearning.train import train


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.dataset = self.root / "dataset"
        for split_id, split in enumerate(("train", "val", "test")):
            for class_id, label in enumerate(GESTURE_CLASSES):
                folder = self.dataset / split / label
                folder.mkdir(parents=True)
                pixels = np.zeros((40, 40, 3), dtype=np.uint8)
                pixels[:, :, 0] = np.arange(40, dtype=np.uint8) * 5
                pixels[:, :, 1] = class_id * 35 + 10
                pixels[:, :, 2] = split_id * 45 + 20
                Image.fromarray(pixels).save(folder / "sample.png")
        (self.dataset / "manifest.json").write_text('{"samples": []}\n')

    def test_augmentation_changes_train_only_and_keeps_labels(self):
        clean = create_dataloaders(self.dataset, batch_size=3, image_size=32)
        augmented = create_dataloaders(self.dataset, batch_size=3, image_size=32, augment_train=True)
        for split in ("val", "test"):
            for index in range(len(clean[split].dataset)):
                expected, label = clean[split].dataset[index]
                actual, actual_label = augmented[split].dataset[index]
                self.assertTrue(torch.equal(expected, actual))
                self.assertEqual(label, actual_label)
                self.assertTrue(torch.equal(actual, augmented[split].dataset[index][0]))
        source, label = clean["train"].dataset[0]
        torch.manual_seed(42)
        first, actual_label = augmented["train"].dataset[0]
        torch.manual_seed(42)
        repeated, _ = augmented["train"].dataset[0]
        different, _ = augmented["train"].dataset[0]
        self.assertTrue(torch.equal(first, repeated))
        self.assertFalse(torch.equal(first, source))
        self.assertFalse(torch.equal(first, different))
        self.assertEqual(label, actual_label)
        self.assertEqual(tuple(first.shape), (3, 32, 32))
        self.assertTrue(torch.isfinite(first).all())
        self.assertGreaterEqual(first.min().item(), -1)
        self.assertLessEqual(first.max().item(), 1)

    def test_augmented_training_and_evaluation(self):
        outputs, models = self.root / "outputs", self.root / "models"
        for name, augmentation in (("baseline", False), ("augmented", True)):
            result = train(self.dataset, run_name=name, epochs=2, batch_size=3, image_size=32,
                           device_name="cpu", models_dir=models, outputs_dir=outputs,
                           augmentation=augmentation)
            evaluate(Path(result["checkpoint"]), output=outputs / name, device_name="cpu", batch_size=3)
        config_path = outputs / "augmented/config.json"
        config = json.loads(config_path.read_text())
        self.assertTrue(config["augmentation"]["enabled"])
        self.assertEqual(config["class_counts"]["train"], dict.fromkeys(GESTURE_CLASSES, 1))
        self.assertTrue((outputs / "baseline/test_metrics.json").exists())
        self.assertTrue((outputs / "augmented/test_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
