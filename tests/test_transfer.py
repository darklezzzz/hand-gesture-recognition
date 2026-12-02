"""Regression checks for frozen BatchNorm, partial fine-tuning and offline checkpoints."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from deeplearning.config import GESTURE_CLASSES
from deeplearning.data import build_transforms
from deeplearning.evaluate import evaluate, predict_image
from deeplearning.model import preprocessing_for
from deeplearning.train import train
from deeplearning.training import load_checkpoint, run_epoch
from deeplearning.transfer import MobileNetV3Small


class TransferTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        torch.manual_seed(42)

    def test_frozen_features_include_batchnorm_buffers(self):
        model = MobileNetV3Small()
        before = {key: value.clone() for key, value in model.features.state_dict().items()}
        head = model.classifier[-1].weight.detach().clone()
        loader = DataLoader(TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([0, 1])), batch_size=2)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        run_epoch(model, loader, torch.device("cpu"), optimizer)
        self.assertTrue(all(torch.equal(value, model.features.state_dict()[key]) for key, value in before.items()))
        self.assertFalse(torch.equal(head, model.classifier[-1].weight))
        self.assertTrue(model.classifier.training)
        self.assertTrue(all(not block.training for block in model.features))

    def test_partial_unfreeze_preserves_early_blocks(self):
        model = MobileNetV3Small(fine_tune_blocks=3)
        early = {key: value.clone() for key, value in model.features[0].state_dict().items()}
        tail = {key: value.clone() for key, value in model.features[-1].state_dict().items()}
        loader = DataLoader(TensorDataset(torch.randn(2, 3, 64, 64), torch.tensor([0, 1])), batch_size=2)
        run_epoch(model, loader, torch.device("cpu"),
                  torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001))
        self.assertTrue(all(torch.equal(value, model.features[0].state_dict()[key]) for key, value in early.items()))
        self.assertTrue(any(not torch.equal(value, model.features[-1].state_dict()[key]) for key, value in tail.items()))
        self.assertTrue(all(not block.training for block in model.features[:-3]))
        self.assertTrue(all(block.training for block in model.features[-3:]))
        model.eval()
        self.assertTrue(all(not block.training for block in model.features))

    def test_imagenet_normalization_is_used(self):
        settings = preprocessing_for("MobileNetV3Small", 64)
        image = Image.new("RGB", (80, 80), (255, 0, 0))
        tensor = build_transforms(64, mean=settings["mean"], std=settings["std"])(image)
        self.assertAlmostEqual(tensor[0, 0, 0].item(), (1 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(tensor[1, 0, 0].item(), -0.456 / 0.224, places=5)

    def test_transfer_train_reload_and_evaluate(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset = root / "dataset"
            for split_id, split in enumerate(("train", "val", "test")):
                for class_id, label in enumerate(GESTURE_CLASSES):
                    folder = dataset / split / label
                    folder.mkdir(parents=True)
                    Image.new("RGB", (64, 64), (class_id * 35 + 10, split_id * 50 + 20, 100)).save(folder / "0.png")
            (dataset / "manifest.json").write_text('{"samples": []}\n')
            names = ("baseline", "augmented", "mobilenet_frozen", "mobilenet_finetune")
            for index, name in enumerate(names):
                result = train(dataset, run_name=name, epochs=2, batch_size=3, image_size=64,
                               device_name="cpu", models_dir=root / "models", outputs_dir=root / "outputs",
                               augmentation=index > 0, architecture="GestureCNN" if index < 2 else "MobileNetV3Small",
                               transfer_mode="finetune" if index == 3 else "frozen", warmup_epochs=1,
                               pretrained=False)
                with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Must load offline")):
                    model, checkpoint = load_checkpoint(Path(result["checkpoint"]), torch.device("cpu"))
                    self.assertEqual(tuple(model(torch.randn(1, 3, 64, 64)).shape), (1, 6))
                    evaluate(Path(result["checkpoint"]), output=root / "outputs" / name, device_name="cpu")
                    prediction = predict_image(Path(result["checkpoint"]), dataset / "test/fist/0.png", "cpu")
                    self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1, places=6)
            output = root / "outputs"
            history = json.loads((output / "mobilenet_finetune/history.json").read_text())
            self.assertEqual([row["stage"] for row in history], ["frozen", "finetune"])
            self.assertGreater(history[1]["trainable_parameters"], history[0]["trainable_parameters"])
            self.assertEqual(history[1]["learning_rates"], [0.001, 0.0001])


if __name__ == "__main__":
    unittest.main()
