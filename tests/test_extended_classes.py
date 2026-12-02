"""Fifteen-class data, warm-start training and compatibility with six-class models."""

from contextlib import redirect_stdout
import io
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from deeplearning.config import EXTENDED_GESTURE_CLASSES, GESTURE_CLASSES
from deeplearning.data import create_dataloaders
from deeplearning.download_dataset import EXTENDED_MAPPING, fetch, select_images
from deeplearning.evaluate import evaluate
from deeplearning.live import FrameProcessor, render_frame
from deeplearning.model import GestureCNN, create_model, preprocessing_for
from deeplearning.train import train
from deeplearning.training import load_checkpoint
from unittest.mock import Mock, patch


class ExtendedClassesTests(unittest.TestCase):
    def test_image_transfer_retries_truncated_response(self):
        with patch("deeplearning.download_dataset.urllib.request.urlopen") as request, \
             patch("deeplearning.download_dataset.time.sleep"):
            request.return_value.__enter__.return_value.read.side_effect = [IncompleteRead(b"partial", 10), b"complete"]
            self.assertEqual(fetch("https://example.test/image.jpg"), b"complete")
            self.assertEqual(request.call_count, 2)

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_expanded_source_selection_preserves_all_fifteen_labels(self):
        rows, annotations = [], {}
        for label in EXTENDED_MAPPING:
            for split in ("train", "val", "test"):
                for index in range(20):
                    image_id = f"{label}-{split}-{index}"
                    rows.append({"image_path": f"data/train/{label}/{image_id}.jpg", "label": label, "split": "train"})
                    annotations[image_id] = {"subject_id": f"{split}-{index}", "split": split,
                                              "labels": [label], "bboxes": [[0.2, 0.2, 0.3, 0.4]]}
        selected = select_images(rows, annotations, 20, 42, EXTENDED_MAPPING)
        self.assertEqual(len(selected), 300)
        self.assertEqual(set(item["class"] for item in selected), set(EXTENDED_GESTURE_CLASSES))
        for label in EXTENDED_GESTURE_CLASSES:
            self.assertEqual([sum(item["class"] == label and item["split"] == split for item in selected)
                              for split in ("train", "val", "test")], [14, 3, 3])

    def test_warm_start_train_evaluate_and_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset = root / "dataset"
            for split_id, split in enumerate(("train", "val", "test")):
                for class_id, label in enumerate(EXTENDED_GESTURE_CLASSES):
                    folder = dataset / split / label
                    folder.mkdir(parents=True)
                    Image.new("RGB", (32, 32), (class_id * 14, split_id * 40, 100)).save(folder / "0.png")
            (dataset / "manifest.json").write_text('{"samples": []}\n')
            original = root / "six.pt"
            torch.save({"format_version": 1, "architecture": "GestureCNN", "classes": GESTURE_CLASSES,
                        "preprocessing": preprocessing_for("GestureCNN", 32), "epoch": 1,
                        "model_state_dict": GestureCNN().state_dict()}, original)
            original_bytes = original.read_bytes()
            loaders = create_dataloaders(dataset, image_size=32, classes=EXTENDED_GESTURE_CLASSES)
            self.assertEqual(loaders["train"].dataset.classes, EXTENDED_GESTURE_CLASSES)
            result = train(dataset, run_name="expanded", epochs=1, batch_size=5, image_size=32,
                           device_name="cpu", models_dir=root / "models", outputs_dir=root / "outputs",
                           classes=EXTENDED_GESTURE_CLASSES, init_checkpoint=original)
            model, checkpoint = load_checkpoint(Path(result["checkpoint"]), torch.device("cpu"))
            self.assertEqual(model.classifier[-1].out_features, 15)
            self.assertEqual(checkpoint["classes"], EXTENDED_GESTURE_CLASSES)
            metrics = evaluate(Path(result["checkpoint"]), output=root / "evaluation", device_name="cpu")
            self.assertEqual(metrics["count"], 15)
            self.assertEqual(metrics["classes"], EXTENDED_GESTURE_CLASSES)
            self.assertEqual(original.read_bytes(), original_bytes)
            old_model, _ = load_checkpoint(original, torch.device("cpu"))
            self.assertEqual(old_model.classifier[-1].out_features, 6)
            mobilenet = create_model("MobileNetV3Small", num_classes=15).eval()
            self.assertEqual(tuple(mobilenet(torch.randn(1, 3, 64, 64)).shape), (1, 15))

    def test_live_ui_uses_checkpoint_classes_and_fits_fifteen_scores(self):
        predictor, detector = Mock(), Mock()
        predictor.checkpoint = {"classes": EXTENDED_GESTURE_CLASSES}
        detector.detect.return_value = None
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result, crop = FrameProcessor(predictor, detector).process(frame, 0)
        self.assertEqual(result["classes"], EXTENDED_GESTURE_CLASSES)
        preview = render_frame(frame, result, crop, "MobileNetV3Small")
        self.assertGreaterEqual(preview.shape[0], 760)
        self.assertEqual(preview.shape[1], 940)
        predictor.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
