"""Week 8 unit and integration tests: landmarks, fusion model, cache integrity, smoothing, and UI."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from deeplearning.config import EXTENDED_GESTURE_CLASSES, GESTURE_CLASSES, MODELS_DIR
from deeplearning.data import create_dataloaders
from deeplearning.hand_detection import (
    LANDMARK_DIM,
    NUM_HAND_LANDMARKS,
    load_landmark_cache,
    normalize_landmarks,
    prepare_landmark_cache,
)
from deeplearning.inference import GesturePredictor
from deeplearning.live import FrameProcessor, render_frame
from deeplearning.smoothing import PredictionSmoother
from deeplearning.model import create_model, preprocessing_for
from deeplearning.train import train
from deeplearning.training import load_checkpoint
from deeplearning.transfer import MobileNetLandmarkFusion


def _sample_landmarks() -> np.ndarray:
    """Deterministic non-degenerate (21, 2) hand landmarks."""
    angles = np.linspace(0.0, np.pi, NUM_HAND_LANDMARKS, dtype=np.float32)
    radii = np.linspace(0.0, 2.5, NUM_HAND_LANDMARKS, dtype=np.float32)
    points = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    points[0] = np.array([1.2, -0.4], dtype=np.float32)
    return points.astype(np.float32)


def _probs(classes: list[str], winner: str, confidence: float) -> dict[str, float]:
    """Build a valid class-probability mapping where `winner` has `confidence`."""
    remainder = (1.0 - confidence) / (len(classes) - 1)
    return {label: (confidence if label == winner else remainder) for label in classes}


def _create_tiny_dataset(root: Path, classes: list[str]) -> None:
    for split_id, split in enumerate(("train", "val", "test")):
        for class_id, label in enumerate(classes):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            color = ((class_id * 31 + 15) % 255, (split_id * 53 + 25) % 255, 110)
            Image.new("RGB", (64, 64), color).save(folder / "0.png")
    (root / "manifest.json").write_text('{"samples": []}\n', encoding="utf-8")


class Week8Tests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        torch.manual_seed(42)

    def test_landmark_normalization_invariance_and_validation(self):
        self.assertEqual(NUM_HAND_LANDMARKS, 21)
        self.assertEqual(LANDMARK_DIM, 42)
        points = _sample_landmarks()
        normalized = normalize_landmarks(points)
        self.assertEqual(normalized.shape, (21, 2))
        self.assertEqual(normalized.dtype, np.float32)
        self.assertTrue(np.allclose(normalized[0], np.zeros(2, dtype=np.float32), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.norm(normalized, axis=1).max()), 1.0, places=5)

        translated = points + np.array([12.5, -7.3], dtype=np.float32)
        scaled = points * 3.7
        transformed = (points * 3.7) + np.array([-4.0, 9.5], dtype=np.float32)
        self.assertTrue(np.allclose(normalize_landmarks(translated), normalized, atol=1e-5))
        self.assertTrue(np.allclose(normalize_landmarks(scaled), normalized, atol=1e-5))
        self.assertTrue(np.allclose(normalize_landmarks(transformed), normalized, atol=1e-5))

        points_3d = np.column_stack([points, np.linspace(-0.5, 0.5, NUM_HAND_LANDMARKS, dtype=np.float32)])
        self.assertTrue(np.allclose(normalize_landmarks(points_3d), normalized, atol=1e-6))

        for bad in (
            np.zeros((20, 2), dtype=np.float32),
            np.zeros((21, 4), dtype=np.float32),
            np.zeros((42,), dtype=np.float32),
            np.full((21, 2), 5.0, dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                normalize_landmarks(bad)

        for non_finite in (np.nan, np.inf, -np.inf):
            corrupt = points.copy()
            corrupt[3, 1] = non_finite
            with self.assertRaises(ValueError):
                normalize_landmarks(corrupt)

    def test_landmark_cache_binding_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "dataset"
            _create_tiny_dataset(dataset, GESTURE_CLASSES)
            unit_points = np.clip((normalize_landmarks(_sample_landmarks()) + 1.0) * 0.25 + 0.25, 0.05, 0.95)
            call_count = {"n": 0}

            def fake_detect(rgb):
                call_count["n"] += 1
                # Deterministic mix of detected and missing hands across splits/classes.
                return None if call_count["n"] % 4 == 0 else unit_points.astype(np.float32)

            detector_mock = Mock()
            detector_mock.detect_image_landmarks.side_effect = fake_detect
            detector_mock.__enter__ = Mock(return_value=detector_mock)
            detector_mock.__exit__ = Mock(return_value=False)

            with patch("deeplearning.hand_detection.MediaPipeHandDetector", return_value=detector_mock):
                cache = prepare_landmark_cache(dataset, classes=GESTURE_CLASSES)

            summary = cache["summary"]
            self.assertEqual(summary["total_images"], 18)
            self.assertEqual(summary["detected_images"], 14)
            self.assertEqual(summary["missing_images"], 4)
            self.assertEqual(sum(summary["by_split"][s]["detected"] for s in ("train", "val", "test")), 14)
            self.assertEqual(sum(summary["by_split"][s]["missing"] for s in ("train", "val", "test")), 4)

            loaded = load_landmark_cache(dataset, classes=GESTURE_CLASSES)
            self.assertEqual(loaded["summary"], summary)
            sample_key = "train/fist/0.png"
            entry = loaded["samples"][sample_key]
            self.assertEqual(entry["path"], sample_key)
            self.assertEqual(entry["split"], "train")
            self.assertEqual(entry["class"], "fist")
            self.assertEqual(len(entry["sha256_rgb"]), 64)

            # Dataset wrapper maps missing entries to zeros + 0.0 and detected entries to normalized + 1.0.
            loaders = create_dataloaders(dataset, batch_size=6, image_size=64, landmark_cache=loaded, root_dir=dataset, classes=GESTURE_CLASSES)
            train_ds = loaders["train"].dataset
            for idx in range(len(train_ds)):
                _, lm_tensor, has_lm, _ = train_ds[idx]
                self.assertEqual(tuple(lm_tensor.shape), (21, 2))
                if train_ds.has_landmarks[idx]:
                    self.assertEqual(float(has_lm), 1.0)
                else:
                    self.assertEqual(float(has_lm), 0.0)
                    self.assertTrue(torch.equal(lm_tensor, torch.zeros((21, 2), dtype=torch.float32)))

            # Tamper 1: modify an image file on disk -> sha256_rgb mismatch.
            target_img = dataset / "test/peace/0.png"
            saved_bytes = target_img.read_bytes()
            Image.new("RGB", (64, 64), (250, 10, 10)).save(target_img)
            with self.assertRaises(ValueError):
                load_landmark_cache(dataset, classes=GESTURE_CLASSES)
            target_img.write_bytes(saved_bytes)

            # Tamper 2: mismatch class/file mapping inside cache JSON.
            cache_path = dataset / "landmarks_cache.json"
            corrupted = json.loads(cache_path.read_text(encoding="utf-8"))
            corrupted["samples"][sample_key]["class"] = "peace"
            cache_path.write_text(json.dumps(corrupted), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_landmark_cache(dataset, classes=GESTURE_CLASSES)

    def test_fusion_model_shapes_masking_and_warm_start(self):
        fusion_15 = create_model("MobileNetLandmarkFusion", num_classes=15).eval()
        fusion_6 = create_model("MobileNetLandmarkFusion", num_classes=6).eval()
        self.assertIsInstance(fusion_15, MobileNetLandmarkFusion)

        images = torch.randn(3, 3, 224, 224)
        self.assertEqual(tuple(fusion_15(images).shape), (3, 15))
        self.assertEqual(tuple(fusion_6(images).shape), (3, 6))

        # Explicit missing-landmark masking: has_landmarks=0 ignores arbitrary landmark values.
        arbitrary = torch.randn(3, 21, 2) * 50.0 + 17.0
        zero_mask = torch.zeros(3, dtype=torch.float32)
        with torch.inference_mode():
            logits_none = fusion_15(images, landmarks=None)
            logits_masked = fusion_15(images, landmarks=arbitrary, has_landmarks=zero_mask)
            logits_present = fusion_15(images, landmarks=arbitrary, has_landmarks=torch.ones(3))
        self.assertTrue(torch.equal(logits_none, logits_masked))
        self.assertFalse(torch.allclose(logits_none, logits_present))

        # Warm-start from MobileNetV3Small produces identical initial logits when landmark weights are zeroed.
        source_model = create_model("MobileNetV3Small", num_classes=15).eval()
        warm_fusion = create_model("MobileNetLandmarkFusion", num_classes=15).eval()
        warm_fusion.load_visual_checkpoint(source_model, EXTENDED_GESTURE_CLASSES, EXTENDED_GESTURE_CLASSES)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(source_model(images), warm_fusion(images, arbitrary, torch.ones(3)), atol=1e-5))

        # End-to-end warm-start train + offline load_checkpoint verification.
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset = root / "dataset"
            _create_tiny_dataset(dataset, GESTURE_CLASSES)
            unit_points = np.clip((normalize_landmarks(_sample_landmarks()) + 1.0) * 0.25 + 0.25, 0.05, 0.95)
            detector_mock = Mock()
            detector_mock.detect_image_landmarks.return_value = unit_points.astype(np.float32)
            detector_mock.__enter__ = Mock(return_value=detector_mock)
            detector_mock.__exit__ = Mock(return_value=False)
            with patch("deeplearning.hand_detection.MediaPipeHandDetector", return_value=detector_mock):
                prepare_landmark_cache(dataset, classes=GESTURE_CLASSES)

            init_path = root / "mobilenet_6.pt"
            torch.save({
                "format_version": 1,
                "architecture": "MobileNetV3Small",
                "classes": GESTURE_CLASSES,
                "preprocessing": preprocessing_for("MobileNetV3Small", 64),
                "epoch": 1,
                "fine_tune_blocks": 0,
                "model_state_dict": create_model("MobileNetV3Small", num_classes=6).state_dict(),
            }, init_path)

            result = train(
                dataset, run_name="fusion_smoke", epochs=1, batch_size=3, image_size=64,
                device_name="cpu", models_dir=root / "models", outputs_dir=root / "outputs",
                architecture="MobileNetLandmarkFusion", transfer_mode="frozen", pretrained=False,
                classes=GESTURE_CLASSES, init_checkpoint=init_path,
            )
            with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Must load offline")):
                reloaded, ckpt = load_checkpoint(Path(result["checkpoint"]), torch.device("cpu"))
            self.assertEqual(ckpt["architecture"], "MobileNetLandmarkFusion")
            self.assertEqual(tuple(reloaded(torch.randn(2, 3, 64, 64)).shape), (2, 6))

    def test_old_mobilenet_and_gesturecnn_still_load(self):
        expected = [
            (MODELS_DIR / "baseline" / "best.pt", "GestureCNN", 6),
            (MODELS_DIR / "mobilenet_finetune" / "best.pt", "MobileNetV3Small", 6),
            (MODELS_DIR / "mobilenet_15" / "best.pt", "MobileNetV3Small", 15),
        ]
        fusion_ckpt = MODELS_DIR / "mobilenet_landmark_fusion_15" / "best.pt"
        if fusion_ckpt.exists():
            expected.append((fusion_ckpt, "MobileNetLandmarkFusion", 15))
        present = [(p, a, n) for p, a, n in expected if p.exists()]
        if not present:
            self.skipTest("Saved model checkpoints (.pt) are not present in this checkout.")

        dummy_image = Image.new("RGB", (256, 256), (120, 140, 160))
        landmarks = _sample_landmarks()

        with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Must load offline")):
            for path, arch, num_classes in present:
                model, checkpoint = load_checkpoint(path, torch.device("cpu"))
                self.assertEqual(checkpoint["architecture"], arch)
                self.assertEqual(len(checkpoint["classes"]), num_classes)
                self.assertEqual(model.classifier[-1].out_features, num_classes)

                predictor = GesturePredictor(path, "cpu")
                pred_no_lm = predictor.predict(dummy_image)
                self.assertIn(pred_no_lm["predicted_class"], checkpoint["classes"])
                self.assertAlmostEqual(sum(pred_no_lm["probabilities"].values()), 1.0, places=5)
                if arch == "MobileNetLandmarkFusion":
                    self.assertFalse(pred_no_lm["landmarks_used"])
                    pred_with_lm = predictor.predict(dummy_image, landmarks=landmarks)
                    self.assertTrue(pred_with_lm["landmarks_used"])
                    self.assertAlmostEqual(sum(pred_with_lm["probabilities"].values()), 1.0, places=5)

    def test_smoothing_rejects_single_random_frame(self):
        smoother = PredictionSmoother(window_size=5, min_stable_frames=3)
        single = smoother.update("KNOWN", _probs(GESTURE_CLASSES, "peace", 0.9), GESTURE_CLASSES, 0.7)
        self.assertFalse(single["is_stable"])
        self.assertFalse(single["reaction_triggered"])
        self.assertEqual(single["stable_label"], "STABILIZING")
        self.assertEqual(single["stability_count"], 1)

        # Single "rock" spike amidst "peace" frames breaks stability and never stabilizes.
        smoother.update("KNOWN", _probs(GESTURE_CLASSES, "peace", 0.9), GESTURE_CLASSES, 0.7)
        spike = smoother.update("KNOWN", _probs(GESTURE_CLASSES, "rock", 0.95), GESTURE_CLASSES, 0.7)
        self.assertFalse(spike["is_stable"])
        self.assertFalse(spike["reaction_triggered"])
        self.assertLess(spike["stability_count"], 3)

        after_spike = smoother.update("KNOWN", _probs(GESTURE_CLASSES, "peace", 0.9), GESTURE_CLASSES, 0.7)
        self.assertFalse(after_spike["is_stable"])
        self.assertFalse(after_spike["reaction_triggered"])
        self.assertLess(after_spike["stability_count"], 3)

    def test_smoothing_stabilizes_repeated_gesture(self):
        smoother = PredictionSmoother(window_size=5, min_stable_frames=3)
        probs = _probs(GESTURE_CLASSES, "peace", 0.9)
        f1 = smoother.update("KNOWN", probs, GESTURE_CLASSES, 0.7)
        f2 = smoother.update("KNOWN", probs, GESTURE_CLASSES, 0.7)
        f3 = smoother.update("KNOWN", probs, GESTURE_CLASSES, 0.7)
        self.assertFalse(f1["is_stable"])
        self.assertFalse(f2["is_stable"])
        self.assertTrue(f3["is_stable"])
        self.assertEqual(f3["stable_label"], "peace")
        self.assertEqual(f3["stability_count"], 3)

    def test_smoothing_clears_history_after_no_hand(self):
        smoother = PredictionSmoother(window_size=5, min_stable_frames=3, no_hand_reset_frames=1)
        peace_probs = _probs(GESTURE_CLASSES, "peace", 0.9)
        smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        second = smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        self.assertEqual(second["history_length"], 2)
        self.assertEqual(len(smoother.probability_history), 2)

        no_hand = smoother.update("NO_HAND")
        self.assertEqual(no_hand["stable_label"], "NO_HAND")
        self.assertFalse(no_hand["is_stable"])
        self.assertEqual(no_hand["history_length"], 0)
        self.assertEqual(len(smoother.probability_history), 0)

        # First frame back must start fresh at count 1 and NOT stabilize.
        first_back = smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        self.assertFalse(first_back["is_stable"])
        self.assertEqual(first_back["stability_count"], 1)
        self.assertEqual(first_back["history_length"], 1)

    def test_single_reaction_per_stable_gesture(self):
        smoother = PredictionSmoother(window_size=5, min_stable_frames=3, no_hand_reset_frames=1, reaction_duration_frames=8)
        peace_probs = _probs(GESTURE_CLASSES, "peace", 0.9)
        fist_probs = _probs(GESTURE_CLASSES, "fist", 0.9)

        for _ in range(2):
            self.assertFalse(smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)["reaction_triggered"])

        f3 = smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        self.assertTrue(f3["is_stable"])
        self.assertTrue(f3["reaction_triggered"])
        self.assertTrue(f3["reaction_active"])

        for _ in range(2):
            follow = smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
            self.assertTrue(follow["is_stable"])
            self.assertFalse(follow["reaction_triggered"])

        # After NO_HAND, stabilizing on "peace" again triggers once more.
        smoother.update("NO_HAND")
        smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        retrigger_after_no_hand = smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7)
        self.assertTrue(retrigger_after_no_hand["is_stable"])
        self.assertTrue(retrigger_after_no_hand["reaction_triggered"])

        # Switching to "fist" stabilizes and triggers "fist" once; switching back triggers "peace" once.
        fist_results = [smoother.update("KNOWN", fist_probs, GESTURE_CLASSES, 0.7) for _ in range(7)]
        fist_triggers = [res for res in fist_results if res["reaction_triggered"]]
        self.assertEqual(len(fist_triggers), 1)
        self.assertEqual(fist_triggers[0]["stable_label"], "fist")

        peace_results = [smoother.update("KNOWN", peace_probs, GESTURE_CLASSES, 0.7) for _ in range(7)]
        peace_triggers = [res for res in peace_results if res["reaction_triggered"]]
        self.assertEqual(len(peace_triggers), 1)
        self.assertEqual(peace_triggers[0]["stable_label"], "peace")

    def test_live_handles_missing_landmarks_for_fusion_model(self):
        frame = np.full((120, 160, 3), 80, dtype=np.uint8)
        predictor = Mock()
        predictor.checkpoint = {"architecture": "MobileNetLandmarkFusion", "classes": EXTENDED_GESTURE_CLASSES}
        predictor.predict.return_value = {
            "predicted_class": "four",
            "confidence": 0.91,
            "probabilities": _probs(EXTENDED_GESTURE_CLASSES, "four", 0.91),
            "checkpoint_epoch": 10,
            "landmarks_used": True,
        }
        detector = Mock()
        detector.detect.return_value = (10, 10, 90, 90)
        detector.last_landmarks = None

        processor = FrameProcessor(predictor, detector, confidence_threshold=0.7)
        result, crop = processor.process(frame, 0)
        self.assertEqual(result["status"], "KNOWN")
        self.assertEqual(result["label"], "four")
        self.assertEqual(result["landmark_status"], "FALLBACK_VISUAL")
        self.assertFalse(result["landmarks_available"])
        self.assertIsNotNone(crop)
        predictor.predict.assert_called_once()
        self.assertIsNone(predictor.predict.call_args.kwargs["landmarks"])
        preview = render_frame(frame, result, crop, "MobileNetLandmarkFusion", 15.0)
        self.assertEqual(preview.dtype, np.uint8)
        self.assertGreaterEqual(preview.shape[0], 760)
        self.assertEqual(preview.shape[1], 160 + 300)

        # When valid (21, 2) landmarks exist, FrameProcessor passes isotropically scaled landmarks.
        predictor.predict.reset_mock()
        valid_landmarks = _sample_landmarks()
        detector.last_landmarks = valid_landmarks
        result_ok, _ = processor.process(frame, 1)
        self.assertEqual(result_ok["status"], "KNOWN")
        self.assertEqual(result_ok["landmark_status"], "OK")
        self.assertTrue(result_ok["landmarks_available"])
        predictor.predict.assert_called_once()
        passed_landmarks = predictor.predict.call_args.kwargs["landmarks"]
        expected_px = valid_landmarks.copy()
        expected_px[:, 0] *= 160.0
        expected_px[:, 1] *= 120.0
        self.assertTrue(np.allclose(passed_landmarks, expected_px))

    def test_ui_renders_fifteen_classes_and_week8_elements(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop = Image.new("RGB", (256, 256), (40, 120, 200))
        result = {
            "status": "KNOWN",
            "label": "peace",
            "raw_label": "peace",
            "raw_confidence": 0.92,
            "smoothed_label": "peace",
            "smoothed_confidence": 0.89,
            "stable_label": "peace",
            "is_stable": True,
            "stability_count": 3,
            "min_stable_frames": 3,
            "smoothing_window": 5,
            "reaction_triggered": True,
            "reaction_active": True,
            "landmarks_available": True,
            "landmarks": _sample_landmarks().tolist(),
            "box": (120, 80, 360, 320),
            "classes": EXTENDED_GESTURE_CLASSES,
            "predicted_class": "peace",
            "confidence": 0.92,
            "probabilities": _probs(EXTENDED_GESTURE_CLASSES, "peace", 0.92),
            "confidence_threshold": 0.7,
            "processing_ms": 14.2,
        }
        preview = render_frame(frame, result, crop, "MobileNetLandmarkFusion", 24.5)
        self.assertEqual(preview.dtype, np.uint8)
        self.assertGreaterEqual(preview.shape[0], 760)
        self.assertEqual(preview.shape[1], 940)
        self.assertEqual(preview.shape[2], 3)

        for state, lm_status in (("NO_HAND", "NO_HAND"), ("UNKNOWN", "OK"), ("KNOWN", "FALLBACK_VISUAL")):
            state_result = {
                "status": state,
                "label": state if state != "KNOWN" else "four",
                "raw_label": state if state != "KNOWN" else "four",
                "raw_confidence": None if state == "NO_HAND" else (0.45 if state == "UNKNOWN" else 0.85),
                "smoothed_label": state if state != "KNOWN" else "four",
                "smoothed_confidence": None if state == "NO_HAND" else (0.45 if state == "UNKNOWN" else 0.85),
                "stable_label": state if state != "KNOWN" else "STABILIZING",
                "is_stable": False,
                "stability_count": 0 if state != "KNOWN" else 1,
                "min_stable_frames": 3,
                "smoothing_window": 5,
                "reaction_triggered": False,
                "reaction_active": False,
                "landmark_status": lm_status,
                "box": None if state == "NO_HAND" else (120, 80, 360, 320),
                "classes": EXTENDED_GESTURE_CLASSES,
                "probabilities": None if state == "NO_HAND" else _probs(EXTENDED_GESTURE_CLASSES, "four", 0.45 if state == "UNKNOWN" else 0.85),
                "confidence_threshold": 0.7,
                "processing_ms": 9.0,
            }
            rendered = render_frame(frame, state_result, None if state == "NO_HAND" else crop, "MobileNetLandmarkFusion", 24.5)
            self.assertEqual(rendered.shape, preview.shape)
            self.assertEqual(rendered.dtype, np.uint8)

    def test_live_scales_landmarks_isotropically_for_nonsquare_frames(self):
        predictor = Mock()
        predictor.uses_landmarks = True
        predictor.checkpoint = {"architecture": "MobileNetLandmarkFusion", "classes": EXTENDED_GESTURE_CLASSES}
        predictor.predict.return_value = {
            "predicted_class": "four",
            "confidence": 0.95,
            "probabilities": _probs(EXTENDED_GESTURE_CLASSES, "four", 0.95),
            "landmarks_used": True,
        }
        detector = Mock()
        detector.detect.return_value = (400, 120, 760, 480)
        detector.last_landmarks = np.column_stack([
            np.linspace(0.4, 0.55, 21, dtype=np.float32),
            np.linspace(0.3, 0.65, 21, dtype=np.float32),
        ])

        processor = FrameProcessor(predictor, detector, confidence_threshold=0.7)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result, _ = processor.process(frame, timestamp_ms=10)

        self.assertEqual(result["status"], "KNOWN")
        passed_landmarks = predictor.predict.call_args.kwargs["landmarks"]
        np.testing.assert_allclose(passed_landmarks[:, 0], detector.last_landmarks[:, 0] * 1280.0, rtol=1e-5)
        np.testing.assert_allclose(passed_landmarks[:, 1], detector.last_landmarks[:, 1] * 720.0, rtol=1e-5)

    def test_cli_defaults_are_consistent_with_fifteen_class_project(self):
        from deeplearning.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
        from deeplearning.evaluate import DEFAULT_CHECKPOINT as EVAL_DEFAULT_CHECKPOINT
        from deeplearning.live import DEFAULT_CHECKPOINT as LIVE_DEFAULT_CHECKPOINT, FINAL_FUSION_CHECKPOINT

        self.assertEqual(RAW_DATA_DIR.name, "raw15")
        self.assertEqual(PROCESSED_DATA_DIR.name, "processed15")
        self.assertEqual(FINAL_FUSION_CHECKPOINT.parent.name, "fusion_final")
        if not FINAL_FUSION_CHECKPOINT.exists():
            self.skipTest("Final fusion checkpoint models/fusion_final/best.pt is not present.")
        self.assertEqual(EVAL_DEFAULT_CHECKPOINT.parent.name, "fusion_final")
        self.assertEqual(LIVE_DEFAULT_CHECKPOINT.parent.name, "fusion_final")
        ckpt = torch.load(EVAL_DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["classes"], EXTENDED_GESTURE_CLASSES)
        self.assertEqual(Path(ckpt["config"]["dataset_root"]).name, PROCESSED_DATA_DIR.name)

    def test_saved_checkpoints_match_reference_logits(self):
        from deeplearning.data import build_transforms
        from deeplearning.dataset import load_rgb

        fixture_path = Path(__file__).resolve().parent / "fixtures" / "reference_logits.json"
        self.assertTrue(fixture_path.exists())
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        root = Path("data/processed15")
        if not root.exists() or not all((root / rel).exists() for rel in fixture["samples"]):
            self.skipTest("Dataset PNG images in data/processed15/test are not present.")
        if not all(Path(info["checkpoint"]).exists() for info in fixture["models"].values()):
            self.skipTest("Saved 15-class checkpoints (.pt) are not present.")
        cache = load_landmark_cache(root, EXTENDED_GESTURE_CLASSES)
        device = torch.device("cpu")

        for run_name, info in fixture["models"].items():
            ckpt_path = Path(info["checkpoint"])
            model, ckpt = load_checkpoint(ckpt_path, device)
            prep = ckpt["preprocessing"]
            tf = build_transforms(prep["image_size"], mean=prep["mean"], std=prep["std"])
            fusion = ckpt["architecture"] == "MobileNetLandmarkFusion"
            with torch.inference_mode():
                for rel in fixture["samples"]:
                    img = tf(load_rgb(root / rel)).unsqueeze(0)
                    if fusion:
                        entry = cache["samples"][rel]
                        has_lm = 1.0 if entry["has_landmarks"] else 0.0
                        lm = (torch.tensor(entry["landmarks"], dtype=torch.float32)
                              if has_lm else torch.zeros((21, 2), dtype=torch.float32))
                        logits = model(img, lm.unsqueeze(0), torch.tensor([has_lm], dtype=torch.float32))[0].numpy()
                    else:
                        logits = model(img)[0].numpy()
                    expected = np.asarray(info["logits"][rel], dtype=np.float32)
                    self.assertEqual(int(logits.argmax()), int(expected.argmax()),
                                     msg=f"Argmax drift in {run_name} on {rel}")
                    np.testing.assert_allclose(logits, expected, atol=1e-4, rtol=0.0,
                                               err_msg=f"Logit drift in {run_name} on {rel}")

    def test_modality_dropout_never_drops_visual_when_landmarks_missing(self):
        torch.manual_seed(42)
        model = MobileNetLandmarkFusion(pretrained=False, fine_tune_blocks=0, num_classes=15)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        with torch.no_grad():
            model.visual_head[0].bias.fill_(1.0)
        model.visual_modality_dropout = 1.0
        images = torch.randn(2, 3, 224, 224)
        landmarks = torch.zeros(2, 21, 2)
        has_landmarks = torch.zeros(2)

        model.eval()
        with torch.no_grad():
            eval_out = model(images, landmarks, has_landmarks)
            eval_none = model(images, None, None)

        model.train()
        torch.manual_seed(42)
        with torch.no_grad():
            train_out = model(images, landmarks, has_landmarks)
            train_none = model(images, None, None)

        torch.testing.assert_close(train_out, eval_out, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(train_none, eval_none, atol=1e-6, rtol=0.0)

    def test_fusion_identity_layer_state_dict_and_freeze_visual_head(self):
        unfrozen = MobileNetLandmarkFusion(pretrained=False, fine_tune_blocks=0, num_classes=15, freeze_visual_head=False)
        frozen = MobileNetLandmarkFusion(pretrained=False, fine_tune_blocks=0, num_classes=15, freeze_visual_head=True)

        self.assertIsInstance(unfrozen.classifier[0], torch.nn.Identity)
        self.assertTrue(unfrozen.visual_head[0].weight.requires_grad)
        self.assertTrue(unfrozen.visual_head_trainable)
        self.assertFalse(frozen.visual_head[0].weight.requires_grad)
        self.assertFalse(frozen.visual_head_trainable)

        ckpt_path = Path("models/mobilenet_landmark_fusion_15/best.pt")
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(list(unfrozen.state_dict().keys()), list(ckpt["model_state_dict"].keys()))
            unfrozen.load_state_dict(ckpt["model_state_dict"], strict=True)

    def test_predict_image_scales_landmarks_isotropically(self):
        from deeplearning.evaluate import predict_image

        raw_landmarks = np.column_stack([
            np.linspace(0.3, 0.6, 21, dtype=np.float32),
            np.linspace(0.2, 0.7, 21, dtype=np.float32),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            wide_path = Path(tmp) / "wide.png"
            square_path = Path(tmp) / "square.png"
            Image.new("RGB", (1280, 720), (100, 120, 140)).save(wide_path)
            Image.new("RGB", (256, 256), (100, 120, 140)).save(square_path)

            fake_predictor = Mock()
            fake_predictor.uses_landmarks = True
            fake_predictor.predict.return_value = {"predicted_class": "four", "confidence": 0.95}

            fake_detector = Mock()
            fake_detector.__enter__ = Mock(return_value=fake_detector)
            fake_detector.__exit__ = Mock(return_value=None)
            fake_detector.detect_image_landmarks.return_value = raw_landmarks

            with patch("deeplearning.evaluate.GesturePredictor", return_value=fake_predictor), \
                 patch("deeplearning.hand_detection.MediaPipeHandDetector", return_value=fake_detector), \
                 patch("deeplearning.hand_detection.DETECTOR_PATH", wide_path):
                predict_image(Path("dummy.pt"), wide_path, device_name="cpu")
                wide_passed = fake_predictor.predict.call_args.args[1]
                np.testing.assert_allclose(wide_passed[:, 0], raw_landmarks[:, 0] * 1280.0, rtol=1e-5)
                np.testing.assert_allclose(wide_passed[:, 1], raw_landmarks[:, 1] * 720.0, rtol=1e-5)

                predict_image(Path("dummy.pt"), square_path, device_name="cpu")
                square_passed = fake_predictor.predict.call_args.args[1]
                np.testing.assert_allclose(
                    normalize_landmarks(square_passed), normalize_landmarks(raw_landmarks), atol=1e-6
                )

    def test_fusion_augmentation_pipeline_matches_pre_3b3_settings(self):
        from torchvision import transforms as T

        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            _create_tiny_dataset(dataset, GESTURE_CLASSES)
            fake_cache = {"samples": {}, "summary": {}}
            for split in ("train", "val", "test"):
                for label in GESTURE_CLASSES:
                    rel = f"{split}/{label}/0.png"
                    fake_cache["samples"][rel] = {"has_landmarks": False, "landmarks": None}
            loaders = create_dataloaders(
                dataset, batch_size=2, image_size=224, augment_train=True,
                classes=GESTURE_CLASSES, landmark_cache=fake_cache, root_dir=dataset,
            )
            train_ds = loaders["train"].dataset
            self.assertEqual(train_ds.flip_probability, 0.5)
            ops = train_ds.transform.transforms
            affine = next(op for op in ops if isinstance(op, T.RandomAffine))
            jitter = next(op for op in ops if isinstance(op, T.ColorJitter))
            self.assertEqual(tuple(affine.degrees), (0.0, 0.0))
            self.assertEqual(tuple(affine.translate), (0.05, 0.05))
            self.assertEqual(tuple(affine.scale), (0.95, 1.05))
            self.assertEqual(tuple(jitter.brightness), (0.8, 1.2))
            self.assertEqual(tuple(jitter.contrast), (0.8, 1.2))
            self.assertEqual(tuple(jitter.saturation), (0.9, 1.1))

    def test_report_week8_smoothing_scenarios_all_pass(self):
        from deeplearning.report import run_smoothing_scenarios

        scenarios = run_smoothing_scenarios()
        self.assertEqual(len(scenarios), 6)
        for row in scenarios:
            with self.subTest(scenario=row["scenario"]):
                self.assertTrue(row["passed"], msg=f"Failed scenario: {row}")

    def test_report_week8_fresh_evaluation_and_mismatch_assertion(self):
        from deeplearning.model import GestureCNN, preprocessing_for
        from deeplearning.report import evaluate_checkpoint_fresh

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            _create_tiny_dataset(dataset, GESTURE_CLASSES)
            torch.manual_seed(42)
            model = GestureCNN(num_classes=len(GESTURE_CLASSES)).eval()
            ckpt = {
                "format_version": 1,
                "architecture": "GestureCNN",
                "classes": GESTURE_CLASSES,
                "epoch": 1,
                "preprocessing": preprocessing_for("GestureCNN", 32),
                "config": {"dataset_root": str(dataset), "run_name": "synth", "seed": 42},
                "val_metrics": {"loss": 0.5, "accuracy": 0.5},
                "model_state_dict": model.state_dict(),
            }
            ckpt_path = root / "best.pt"
            torch.save(ckpt, ckpt_path)

            fresh = evaluate_checkpoint_fresh(ckpt_path, dataset, device_name="cpu", batch_size=3)
            ref_path = root / "test_metrics.json"
            ref_payload = {
                "correct": fresh["correct"],
                "count": fresh["count"],
                "loss": fresh["loss"],
                "macro": fresh["macro"],
            }
            ref_path.write_text(json.dumps(ref_payload), encoding="utf-8")

            verified = evaluate_checkpoint_fresh(
                ckpt_path, dataset, device_name="cpu", batch_size=3, reference_metrics_path=ref_path
            )
            self.assertEqual(verified["correct"], fresh["correct"])
            self.assertEqual(verified["count"], len(GESTURE_CLASSES))

            tampered_count = {**ref_payload, "correct": fresh["correct"] + 1}
            ref_path.write_text(json.dumps(tampered_count), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_checkpoint_fresh(
                    ckpt_path, dataset, device_name="cpu", batch_size=3, reference_metrics_path=ref_path
                )

            tampered_f1 = {**ref_payload, "macro": {**fresh["macro"], "f1": 0.999999 if fresh["macro"]["f1"] < 0.5 else 0.000001}}
            ref_path.write_text(json.dumps(tampered_f1), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_checkpoint_fresh(
                    ckpt_path, dataset, device_name="cpu", batch_size=3, reference_metrics_path=ref_path
                )

    def test_report_week8_final_checkpoint_matches_saved_metrics(self):
        from deeplearning.report import evaluate_checkpoint_fresh

        ckpt_path = Path("models/fusion_final/best.pt")
        root = Path("data/processed15")
        ref_path = Path("outputs/w8_fusion_ctrl_p07_s123/test_metrics.json")
        if not (ckpt_path.exists() and (root / "test").exists() and (root / "landmarks_cache.json").exists() and ref_path.exists()):
            self.skipTest("Final fusion checkpoint or processed15 dataset is not present.")
        res = evaluate_checkpoint_fresh(
            ckpt_path, root, device_name="cpu", batch_size=32, use_landmarks=True, reference_metrics_path=ref_path
        )
        self.assertEqual(res["correct"], 217)
        self.assertEqual(res["count"], 225)

    def test_benchmark_handles_unavailable_camera_and_renders_missing_or_low_hand_notes(self):
        from deeplearning.report.benchmark import _capture_camera_frames, render_benchmark_markdown

        fake_cap = Mock()
        fake_cap.isOpened.return_value = False
        with tempfile.TemporaryDirectory() as tmp, \
             patch("deeplearning.report.benchmark.cv2.VideoCapture", return_value=fake_cap), \
             patch("deeplearning.report.benchmark.cv2.imshow") as mocked_imshow:
            wh, nh, res, samples = _capture_camera_frames(num_frames=20, preview=True, bench_frames_dir=Path(tmp))
            self.assertEqual(wh, [])
            self.assertEqual(nh, [])
            self.assertIsNone(res)
            self.assertEqual(samples, {})
            fake_cap.release.assert_called_once()
            mocked_imshow.assert_not_called()

        stage = {"median_ms": 10.0, "median_min_ms": 9.8, "median_max_ms": 10.2, "p95_ms": 11.5}
        payload = {
            "measured_at_utc": "2026-11-19 12:00 UTC",
            "platform": "Darwin arm64",
            "cpu_brand": "Apple M4 Pro",
            "python_version": "3.12.14",
            "torch_version": "2.14.0",
            "mediapipe_version": "1.0.1",
            "protocol": {"warmup_frames": 30, "repeats": 3, "frames_per_repeat": 200},
            "camera_rate_note": "cam note",
            "crop_resolution_note": "crop note",
            "live_camera_capture_note": "capture note",
            "detector_delegate_note": "delegate note",
            "test_frames_benchmark": {},
            "live_camera_benchmark": {
                "classifier_device": "mps",
                "detector_delegate": "GPU/Metal",
                "frame_resolution": "1920x1080",
                "total_frames_per_repeat": 200,
                "with_hand": None,
                "without_hand": {
                    "frames_per_repeat": 200,
                    "detector": stage, "crop": stage, "classifier": stage, "total": stage,
                    "throughput_min_frames_per_sec": 98.0, "throughput_max_frames_per_sec": 102.0,
                },
            },
        }
        md_missing = render_benchmark_markdown(payload)
        self.assertIn("рука не появлялась, не измерено", md_missing)

        payload["live_camera_benchmark"]["with_hand"] = {
            "frames_per_repeat": 75,
            "detector": stage, "crop": stage, "classifier": stage, "total": stage,
            "throughput_min_frames_per_sec": 50.0, "throughput_max_frames_per_sec": 55.0,
        }
        md_low = render_benchmark_markdown(payload)
        self.assertIn("75/200", md_low)
        self.assertIn("менее чем на половине кадров", md_low)


if __name__ == "__main__":
    unittest.main()
