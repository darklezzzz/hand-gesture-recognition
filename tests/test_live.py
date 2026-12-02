"""Camera lifecycle, hand geometry, cached inference, RGB and unknown/no-hand states."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from deeplearning.config import GESTURE_CLASSES
from deeplearning.hand_detection import MediaPipeHandDetector, box_from_landmarks, ensure_detector_model
from deeplearning.inference import GesturePredictor
from deeplearning.live import FrameProcessor, main, render_frame, run_camera, write_preview
from deeplearning.model import preprocessing_for


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.frame = np.zeros((20, 24, 3), dtype=np.uint8)
        self.frame[:] = (10, 20, 200)
        self.predictor = Mock()
        self.predictor.device = torch.device("cpu")
        self.predictor.checkpoint = {"architecture": "GestureCNN"}
        self.predictor.predict.return_value = {"predicted_class": "peace", "confidence": 0.8,
                                               "probabilities": dict.fromkeys(GESTURE_CLASSES, 0.1), "checkpoint_epoch": 7}
        self.detector = Mock()
        self.detector.detect.return_value = (2, 2, 18, 18)

    def test_square_crop_context_and_frame_boundaries(self):
        box = box_from_landmarks(np.array([[0.4, 0.4], [0.6, 0.6]]), 100, 80)
        self.assertEqual(box, (36, 26, 64, 54))
        for points in ([[0.01, 0.01], [0.3, 0.4]], [[-0.1, 0.8], [0.3, 1.2]], [[0, 0], [1, 1]]):
            x1, y1, x2, y2 = box_from_landmarks(np.array(points), 100, 80)
            self.assertTrue(0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 80)
            self.assertEqual(x2 - x1, y2 - y1)
        self.assertIsNone(box_from_landmarks(np.array([[0.5, 0.5], [0.5, 0.5]]), 100, 80))
        with self.assertRaises(ValueError):
            box_from_landmarks(np.array([[np.nan, 0], [1, 1]]), 100, 80)

    def test_download_hash_cache_and_corruption_protection(self):
        content = b"detector test asset"
        path = self.root / "detector.task"
        with patch("deeplearning.hand_detection.DETECTOR_SHA256", hashlib.sha256(content).hexdigest()), \
             patch("deeplearning.hand_detection.urlopen") as fetch:
            fetch.return_value.__enter__.return_value.read.return_value = content
            ensure_detector_model(path)
            self.assertEqual(path.read_bytes(), content)
            ensure_detector_model(path)
            self.assertEqual(fetch.call_count, 1)
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ensure_detector_model(path)
            self.assertEqual(path.read_bytes(), b"corrupted")
            with patch("deeplearning.hand_detection.DETECTOR_SHA256", "incorrect"):
                with self.assertRaisesRegex(ValueError, "was not installed"):
                    ensure_detector_model(self.root / "other.task")
            self.assertFalse((self.root / "other.task").exists())

    def test_video_timestamps_and_no_hand(self):
        detector = MediaPipeHandDetector.__new__(MediaPipeHandDetector)
        detector.last_timestamp = -1
        detector.delegate_name = "CPU"
        detector.mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB="RGB", SRGBA="RGBA"))
        detector.landmarker = Mock()
        detector.landmarker.detect_for_video.return_value.hand_landmarks = []
        self.assertIsNone(detector.detect(self.frame, 0))
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            detector.detect(self.frame, 0)
        detector.landmarker.detect_for_video.return_value.hand_landmarks = [
            [SimpleNamespace(x=0.2, y=0.2), SimpleNamespace(x=0.8, y=0.8)]]
        self.assertIsNotNone(detector.detect(self.frame, 1))
        detector.delegate_name = "GPU/Metal"
        detector.detect(self.frame, 2)
        image = detector.landmarker.detect_for_video.call_args.args[0]
        self.assertEqual(image["data"].shape[2], 4)
        self.assertTrue((image["data"][:, :, 3] == 255).all())

    def test_rgb_clean_crop_and_known_unknown_boundary(self):
        original = self.frame.copy()
        processor = FrameProcessor(self.predictor, self.detector, 0.7)
        result, crop = processor.process(self.frame, 0)
        self.assertEqual(result["status"], "KNOWN")
        self.assertEqual(result["label"], "peace")
        self.assertEqual(crop.size, (256, 256))
        self.assertEqual(crop.getpixel((0, 0)), (200, 20, 10))
        self.assertTrue(np.array_equal(self.frame, original))
        detector_rgb = self.detector.detect.call_args.args[0]
        self.assertEqual(tuple(detector_rgb[0, 0]), (200, 20, 10))
        self.predictor.predict.return_value["confidence"] = 0.69
        result, _ = processor.process(self.frame, 1)
        self.assertEqual(result["label"], "UNKNOWN")
        self.assertEqual(result["predicted_class"], "peace")
        self.predictor.predict.return_value["confidence"] = 0.7
        self.assertEqual(processor.process(self.frame, 2)[0]["status"], "KNOWN")
        for threshold in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                FrameProcessor(self.predictor, self.detector, threshold)

    def test_no_hand_skips_classifier_and_clears_scores(self):
        self.detector.detect.return_value = None
        result, crop = FrameProcessor(self.predictor, self.detector).process(self.frame, 0)
        self.assertEqual(result["status"], "NO_HAND")
        self.assertIsNone(result["confidence"])
        self.assertIsNone(result["probabilities"])
        self.assertIsNone(crop)
        self.predictor.predict.assert_not_called()

    def test_predictor_loads_once_uses_checkpoint_preprocessing_and_no_gradients(self):
        checkpoint = {"classes": GESTURE_CLASSES, "epoch": 7,
                      "preprocessing": preprocessing_for("MobileNetV3Small", 224)}
        observed = []

        class Network(nn.Module):
            def forward(self, tensor):
                observed.append((tensor.detach().clone(), torch.is_grad_enabled()))
                return torch.tensor([[0., 0., 10., 0., 0., 0.]])

        with patch("deeplearning.inference.load_checkpoint", return_value=(Network().eval(), checkpoint)) as loader:
            predictor = GesturePredictor(Path("unused.pt"), "cpu")
            for _ in range(2):
                result = predictor.predict(Image.new("RGB", (256, 256), (255, 0, 0)))
                self.assertEqual(result["predicted_class"], "peace")
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=6)
            loader.assert_called_once()
        self.assertEqual(tuple(observed[0][0].shape), (1, 3, 224, 224))
        self.assertFalse(observed[0][1])
        self.assertAlmostEqual(observed[0][0][0, 0, 0, 0].item(), (1 - 0.485) / 0.229, places=5)

    def test_preview_and_snapshot_preserve_clean_input(self):
        before = self.frame.copy()
        result, crop = FrameProcessor(self.predictor, self.detector).process(self.frame, 0)
        preview = render_frame(self.frame, result, crop, "GestureCNN", 12.5)
        self.assertTrue(np.array_equal(before, self.frame))
        output = self.root / "preview.png"
        write_preview(output, preview, result, crop)
        self.assertTrue(output.exists())
        self.assertEqual(json.loads(output.with_suffix(".json").read_text())["label"], "peace")
        with Image.open(self.root / "preview_crop.png") as saved:
            self.assertEqual(saved.getpixel((0, 0)), (200, 20, 10))
        self.detector.detect.return_value = None
        result, crop = FrameProcessor(self.predictor, self.detector).process(self.frame, 1)
        write_preview(output, render_frame(self.frame, result, crop, "GestureCNN"), result, crop)
        self.assertFalse((self.root / "preview_crop.png").exists())

    def test_headless_camera_bounded_timestamps_and_release(self):
        processor = FrameProcessor(self.predictor, self.detector)
        with patch("deeplearning.live.cv2.VideoCapture") as capture, patch("deeplearning.live.cv2.imshow") as show:
            capture.return_value.read.return_value = (True, self.frame)
            summary = run_camera(processor, headless=True, max_frames=2)
            self.assertEqual(summary["frames"], 2)
            self.assertEqual(summary["statuses"], {"KNOWN": 2})
            capture.return_value.release.assert_called_once()
            show.assert_not_called()
        timestamps = [call.args[1] for call in self.detector.detect.call_args_list]
        self.assertGreater(timestamps[1], timestamps[0])
        with self.assertRaisesRegex(ValueError, "requires --max-frames"):
            run_camera(processor, headless=True)

    def test_camera_error_paths_always_release(self):
        for opened, read_ok, processing_error in ((False, True, False), (True, False, False), (True, True, True)):
            with self.subTest(opened=opened, read_ok=read_ok, processing_error=processing_error), \
                 patch("deeplearning.live.cv2.VideoCapture") as capture:
                capture.return_value.isOpened.return_value = opened
                capture.return_value.read.return_value = (read_ok, self.frame)
                processor = FrameProcessor(self.predictor, self.detector)
                if processing_error:
                    self.detector.detect.side_effect = RuntimeError("detector failed")
                with self.assertRaises((OSError, RuntimeError)):
                    run_camera(processor, headless=True, max_frames=1)
                capture.return_value.release.assert_called_once()

    def test_gui_snapshot_quit_and_detector_cleanup(self):
        processor = FrameProcessor(self.predictor, self.detector)
        with patch("deeplearning.live.cv2.VideoCapture") as capture, \
             patch("deeplearning.live.cv2.imshow"), patch("deeplearning.live.cv2.waitKey", side_effect=[ord("s"), ord("q")]), \
             patch("deeplearning.live.cv2.getWindowProperty", return_value=1), \
             patch("deeplearning.live.cv2.destroyAllWindows") as destroy:
            capture.return_value.read.return_value = (True, self.frame)
            result = run_camera(processor, snapshot_dir=self.root / "captures")
            self.assertEqual(result["frames"], 2)
            self.assertEqual(len(list((self.root / "captures").glob("*.json"))), 1)
            capture.return_value.release.assert_called_once()
            destroy.assert_called_once()
        with patch("sys.argv", ["live", "--headless", "--max-frames", "1"]), \
             patch("deeplearning.live.GesturePredictor", return_value=self.predictor), \
             patch("deeplearning.live.MediaPipeHandDetector") as detector, \
             patch("deeplearning.live.run_camera", side_effect=RuntimeError("read failed")):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main()
            detector.return_value.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
