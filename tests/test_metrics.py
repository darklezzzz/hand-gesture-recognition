"""Known-answer metrics, zero divisions, one-pass evaluation and report provenance."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from deeplearning.config import GESTURE_CLASSES
from deeplearning.data import create_dataloaders
from deeplearning.evaluate import evaluate, save_prediction_grid
from deeplearning.metrics import classification_metrics, error_analysis, save_classification_artifacts
from deeplearning.model import GestureCNN, preprocessing_for
from deeplearning.training import run_epoch


class MetricsTests(unittest.TestCase):
    def test_known_precision_recall_f1_and_matrix_orientation(self):
        result = classification_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], ["a", "b", "c"])
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertEqual(result["confusion_matrix_normalized_true"], [[0.5, 0.5, 0], [0, 1, 0], [0.5, 0, 0.5]])
        self.assertEqual(result["correct"], 4)
        self.assertAlmostEqual(result["accuracy"], 4 / 6)
        for row, precision, recall, f1 in zip(result["per_class"], (0.5, 2 / 3, 1), (0.5, 1, 0.5), (0.5, 0.8, 2 / 3)):
            self.assertAlmostEqual(row["precision"], precision)
            self.assertAlmostEqual(row["recall"], recall)
            self.assertAlmostEqual(row["f1"], f1)
        self.assertAlmostEqual(result["macro"]["f1"], (0.5 + 0.8 + 2 / 3) / 3)
        self.assertAlmostEqual(result["macro"]["f1"], result["weighted"]["f1"])

    def test_absent_classes_and_support_weighted_average(self):
        result = classification_metrics([0, 0, 0, 1], [0, 0, 0, 0], ["a", "b", "absent"])
        self.assertEqual(result["per_class"][1]["precision"], 0)
        self.assertEqual(result["per_class"][2]["support"], 0)
        self.assertEqual(result["confusion_matrix_normalized_true"][2], [0, 0, 0])
        self.assertAlmostEqual(result["macro"]["f1"], (6 / 7) / 3)
        self.assertAlmostEqual(result["weighted"]["f1"], (6 / 7) * 3 / 4)
        self.assertTrue(np.isfinite(np.array(result["confusion_matrix_normalized_true"])).all())

    def test_invalid_labels_are_rejected(self):
        for true, predicted, classes in (([], [], ["a"]), ([0], [], ["a"]),
                                          ([0.1], [0], ["a"]), ([True], [0], ["a"]),
                                          ([0], [1], ["a"]), ([-1], [0], ["a"]),
                                          ([0], [0], ["a", "a"])):
            with self.subTest(true=true, predicted=predicted, classes=classes), self.assertRaises(ValueError):
                classification_metrics(true, predicted, classes)

    def test_errors_are_complete_sorted_and_validated(self):
        metrics = classification_metrics([0, 1, 1], [1, 0, 1], ["a", "b"])
        records = [{"image": "first.png", "true_class": "a", "predicted_class": "b", "confidence": 0.7, "correct": False},
                   {"image": "second.png", "true_class": "b", "predicted_class": "a", "confidence": 0.95, "correct": False},
                   {"image": "third.png", "true_class": "b", "predicted_class": "b", "confidence": 0.99, "correct": True}]
        result = error_analysis(records, metrics)
        self.assertEqual(result["error_count"], 2)
        self.assertEqual([row["image"] for row in result["errors_by_descending_confidence"]], ["second.png", "first.png"])
        self.assertEqual(sum(pair["count"] for pair in result["confusion_pairs"]), 2)
        self.assertEqual(result["confidence_audit"]["errors_at_or_above_threshold"], 1)
        for changes in ({"confidence": float("nan")}, {"correct": True}, {"image": "second.png"}, {"true_class": "unknown"}):
            modified = [{**records[0], **changes}, *records[1:]]
            with self.assertRaises(ValueError):
                error_analysis(modified, metrics)

    def test_perfect_predictions_create_no_stale_error_grid(self):
        metrics = classification_metrics([0], [0], ["a", "b"])
        record = {"image": "a.png", "true_class": "a", "predicted_class": "a", "confidence": 1., "correct": True}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            analysis = save_classification_artifacts(metrics, [record], output)
            self.assertEqual(analysis["error_count"], 0)
            self.assertEqual(analysis["confusion_pairs"], [])
            self.assertEqual(len((output / "errors.csv").read_text().splitlines()), 1)
            stale = output / "errors.png"
            stale.write_bytes(b"previous errors")
            save_prediction_grid([], stale, highest_confidence=True)
            self.assertFalse(stale.exists())

    def test_evaluation_one_pass_partial_batch_and_summary_integrity(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset = root / "data"
            for split_id, split in enumerate(("train", "val", "test")):
                for class_id, label in enumerate(GESTURE_CLASSES):
                    folder = dataset / split / label
                    folder.mkdir(parents=True)
                    for index in range(2):
                        Image.new("RGB", (32, 32), (class_id * 35 + 10, split_id * 40 + index, 100)).save(folder / f"{index}.png")
            manifest = dataset / "manifest.json"
            manifest.write_text('{"samples": []}\n')
            import hashlib
            model = GestureCNN().eval()
            loaders = create_dataloaders(dataset, batch_size=5, image_size=32)
            expected = run_epoch(model, loaders["test"], torch.device("cpu"))
            checkpoint = {"format_version": 1, "architecture": "GestureCNN", "classes": GESTURE_CLASSES,
                          "epoch": 1, "preprocessing": preprocessing_for("GestureCNN", 32),
                          "config": {"dataset_root": str(dataset), "run_name": "demo", "seed": 42,
                                     "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
                          "val_metrics": {"loss": 0.5}, "model_state_dict": model.state_dict()}
            path = root / "best.pt"
            torch.save(checkpoint, path)
            with patch("deeplearning.evaluate.load_checkpoint", return_value=(model, checkpoint)), \
                 patch.object(model, "forward", wraps=model.forward) as forward:
                result = evaluate(path, output=root / "first", batch_size=5, device_name="cpu")
                self.assertEqual(forward.call_count, 3)  # 12 images: 5 + 5 + 2, exactly once.
            self.assertAlmostEqual(result["loss"], expected["loss"], places=6)
            self.assertEqual(result["correct"], expected["correct"])
            report = json.loads((root / "first/classification_report.json").read_text())
            self.assertEqual(sum(sum(row) for row in report["confusion_matrix"]), 12)
            self.assertEqual(sum(row["support"] for row in report["per_class"]), 12)
            predictions = json.loads((root / "first/test_predictions.json").read_text())
            for record in predictions:
                self.assertAlmostEqual(sum(record["probabilities"].values()), 1, places=6)
            for name in ("classification_report.csv", "confusion_matrix.csv", "confusion_matrix_normalized_true.png",
                         "per_class_metrics.png", "errors.csv", "error_analysis.json"):
                self.assertTrue((root / "first" / name).exists())


if __name__ == "__main__":
    unittest.main()
