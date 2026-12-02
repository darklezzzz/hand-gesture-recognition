"""Regression tests for optimization, metric weighting and checkpoint selection."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deeplearning.config import GESTURE_CLASSES
from deeplearning.evaluate import evaluate, predict_image
from deeplearning.model import GestureCNN
from deeplearning.train import train
from deeplearning.training import EarlyStopping, load_checkpoint, run_epoch


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)

    def test_metrics_weight_the_last_partial_batch(self):
        logits = torch.tensor([[4., 0.], [0., 4.], [4., 0.]])
        labels = torch.tensor([0, 1, 1])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        result = run_epoch(nn.Identity(), loader, torch.device("cpu"))
        self.assertAlmostEqual(result["loss"], nn.CrossEntropyLoss()(logits, labels).item(), places=6)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["count"], 3)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)

    def test_training_changes_weights_validation_does_not(self):
        model = GestureCNN()
        loader = DataLoader(TensorDataset(torch.randn(3, 3, 32, 32), torch.tensor([0, 1, 2])), batch_size=2)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        run_epoch(model, loader, torch.device("cpu"))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()))
        run_epoch(model, loader, torch.device("cpu"), torch.optim.AdamW(model.parameters(), lr=0.01))
        self.assertFalse(torch.equal(before["features.0.weight"], model.state_dict()["features.0.weight"]))
        self.assertEqual(tuple(model(torch.randn(1, 3, 64, 64)).shape), (1, 6))

    def test_early_stopping_resets_only_on_improvement(self):
        stopping = EarlyStopping(2)
        self.assertTrue(stopping.update(1.0))
        self.assertFalse(stopping.update(1.0))
        self.assertFalse(stopping.should_stop)
        self.assertTrue(stopping.update(0.8))
        self.assertEqual(stopping.bad_epochs, 0)
        stopping.update(0.9)
        stopping.update(1.0)
        self.assertTrue(stopping.should_stop)
        with self.assertRaises(ValueError):
            stopping.update(float("nan"))

    def test_train_checkpoint_evaluate_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset = root / "dataset"
            for split_id, split in enumerate(("train", "val", "test")):
                for class_id, label in enumerate(GESTURE_CLASSES):
                    directory = dataset / split / label
                    directory.mkdir(parents=True)
                    for index in range(2):
                        Image.new("RGB", (32, 32), (class_id * 35, split_id * 40 + index, 100)).save(directory / f"{index}.png")
            result = train(dataset, epochs=3, batch_size=5, image_size=32, device_name="cpu",
                           models_dir=root / "models", outputs_dir=root / "outputs")
            history = json.loads((root / "outputs/baseline/history.json").read_text())
            expected = min(history, key=lambda row: row["val_loss"])
            self.assertEqual(result["best_epoch"], expected["epoch"])
            self.assertFalse(result["test_evaluated"])
            path = Path(result["checkpoint"])
            model, checkpoint = load_checkpoint(path, torch.device("cpu"))
            self.assertEqual(checkpoint["epoch"], expected["epoch"])
            self.assertEqual(checkpoint["classes"], GESTURE_CLASSES)
            self.assertFalse(model.training)
            metrics = evaluate(path, output=root / "evaluation", batch_size=5, device_name="cpu")
            predictions = json.loads((root / "evaluation/test_predictions.json").read_text())
            self.assertEqual(metrics["count"], 12)
            self.assertEqual(metrics["correct"], sum(p["correct"] for p in predictions))
            self.assertEqual((root / "evaluation/test_mistakes.png").exists(),
                             metrics["correct"] < metrics["count"])
            self.assertEqual(metrics["checkpoint_epoch"], expected["epoch"])
            prediction = predict_image(path, dataset / "test/fist/0.png", "cpu")
            self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1, places=6)
            self.assertIn(prediction["predicted_class"], GESTURE_CLASSES)
            with self.assertRaisesRegex(ValueError, "already exists"):
                train(dataset, models_dir=root / "models", outputs_dir=root / "outputs")
            checkpoint["classes"] = list(reversed(GESTURE_CLASSES))
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "class order"):
                load_checkpoint(path, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
