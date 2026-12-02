"""Week 8 application: landmark-aware inference, temporal smoothing and stable gesture reactions."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image

from deeplearning.config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    GESTURE_CLASSES,
    LANDMARK_STATUSES,
    MIN_STABLE_FRAMES,
    MODELS_DIR,
    NO_HAND_RESET_FRAMES,
    OUTPUTS_DIR,
    REACTION_DURATION_FRAMES,
    SMOOTHING_WINDOW,
)
from deeplearning.dataset import load_rgb
from deeplearning.hand_detection import (
    DETECTOR_PATH,
    MediaPipeHandDetector,
    ensure_detector_model,
    scale_landmarks_to_pixels,
)
from deeplearning.inference import GesturePredictor
from deeplearning.smoothing import PredictionSmoother, positive_int, validate_threshold
from deeplearning.ui import render_frame


FINAL_FUSION_CHECKPOINT = MODELS_DIR / "fusion_final" / "best.pt"
FUSION_CHECKPOINT = MODELS_DIR / "mobilenet_landmark_fusion_15" / "best.pt"
EXTENDED_CHECKPOINT = MODELS_DIR / "mobilenet_15" / "best.pt"
DEFAULT_CHECKPOINT = (
    FINAL_FUSION_CHECKPOINT if FINAL_FUSION_CHECKPOINT.exists()
    else FUSION_CHECKPOINT if FUSION_CHECKPOINT.exists()
    else EXTENDED_CHECKPOINT if EXTENDED_CHECKPOINT.exists()
    else MODELS_DIR / "mobilenet_finetune" / "best.pt"
)
WINDOW = "Hand Gesture Recognition | Q: exit | S: snapshot"


class FrameProcessor:
    def __init__(
        self,
        predictor: GesturePredictor,
        detector: MediaPipeHandDetector,
        confidence_threshold: float = 0.7,
        smoothing_window: int = SMOOTHING_WINDOW,
        min_stable_frames: int = MIN_STABLE_FRAMES,
        no_hand_reset_frames: int = NO_HAND_RESET_FRAMES,
        reaction_duration_frames: int = REACTION_DURATION_FRAMES,
    ):
        self.predictor = predictor
        self.detector = detector
        self.threshold = validate_threshold("confidence_threshold", confidence_threshold)
        self.smoother = PredictionSmoother(
            confidence_threshold=self.threshold,
            window_size=smoothing_window,
            min_stable_frames=min_stable_frames,
            no_hand_reset_frames=no_hand_reset_frames,
            reaction_duration_frames=reaction_duration_frames,
        )

    def _get_valid_landmarks(self) -> np.ndarray | None:
        raw = getattr(self.detector, "last_landmarks", None)
        if not isinstance(raw, (np.ndarray, list, tuple)):
            return None
        try:
            points = np.asarray(raw, dtype=np.float32)
        except (ValueError, TypeError):
            return None
        if points.shape not in ((21, 2), (21, 3)) or not np.isfinite(points).all():
            return None
        return points

    def process(self, frame: np.ndarray, timestamp_ms: int) -> tuple[dict, Image.Image | None]:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or min(frame.shape[:2]) < 1:
            raise ValueError("Expected a non-empty BGR uint8 frame.")
        started = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        checkpoint = getattr(self.predictor, "checkpoint", None)
        architecture = checkpoint.get("architecture", "GestureCNN") if isinstance(checkpoint, dict) else "GestureCNN"
        uses_landmarks = (architecture == "MobileNetLandmarkFusion") or (getattr(self.predictor, "uses_landmarks", False) is True)
        classes = checkpoint.get("classes", GESTURE_CLASSES) if isinstance(checkpoint, dict) else GESTURE_CLASSES

        box = self.detector.detect(rgb, timestamp_ms)
        raw_landmarks = self._get_valid_landmarks()
        has_valid_landmarks = raw_landmarks is not None

        crop: Image.Image | None = None
        prediction: dict | None = None

        if box is None:
            status = "NO_HAND"
            label = "NO_HAND"
            landmark_status = "NO_HAND"
            landmarks_detected = False
            smoothing = self.smoother.update("NO_HAND", None)
        else:
            crop = Image.fromarray(rgb).crop(box).resize((256, 256), Image.Resampling.LANCZOS)
            if uses_landmarks:
                if has_valid_landmarks:
                    height, width = frame.shape[:2]
                    isotropic_landmarks = scale_landmarks_to_pixels(raw_landmarks, width, height)
                    prediction = self.predictor.predict(crop, landmarks=isotropic_landmarks)
                    landmark_status = "OK"
                    landmarks_detected = True
                else:
                    prediction = self.predictor.predict(crop, landmarks=None)
                    landmark_status = "FALLBACK_VISUAL"
                    landmarks_detected = False
            else:
                prediction = self.predictor.predict(crop)
                landmark_status = "NOT_USED"
                landmarks_detected = has_valid_landmarks

            known = float(prediction["confidence"]) >= self.threshold
            status = "KNOWN" if known else "UNKNOWN"
            label = str(prediction["predicted_class"]) if known else "UNKNOWN"
            smoothing = self.smoother.update(status, prediction["probabilities"])

        result: dict[str, Any] = {
            "status": status,
            "label": label,
            "box": box,
            "classes": classes,
            "confidence_threshold": self.threshold,
            "raw_status": status,
            "raw_label": label,
            "landmark_status": landmark_status,
            "landmarks_available": landmarks_detected,
            "landmarks": raw_landmarks[:, :2].tolist() if has_valid_landmarks else None,
            "architecture": architecture,
            "num_classes": len(classes),
        }
        if prediction is not None:
            result.update(prediction)
            result["status"] = status
            result["label"] = label
            result["raw_confidence"] = prediction.get("confidence")
        else:
            result.update(
                predicted_class=None,
                confidence=None,
                probabilities=None,
                raw_confidence=None,
            )

        result.update(smoothing)
        result["processing_ms"] = (time.perf_counter() - started) * 1000
        return result, crop


def write_preview(output: Path, preview: np.ndarray, result: dict,
                  crop: Image.Image | None = None) -> None:
    if output.suffix.lower() != ".png":
        raise ValueError("Preview output must use a .png extension.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), preview):
        raise OSError(f"Cannot save preview: {output}")
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    crop_path = output.with_name(output.stem + "_crop.png")
    if crop is not None:
        crop.save(crop_path)
    else:
        crop_path.unlink(missing_ok=True)


def run_camera(processor: FrameProcessor, camera: int = CAMERA_INDEX, width: int = CAMERA_WIDTH,
               height: int = CAMERA_HEIGHT, mirror: bool = True, headless: bool = False,
               max_frames: int | None = None, snapshot_dir: Path = OUTPUTS_DIR / "week7" / "captures") -> dict:
    if camera < 0 or width < 1 or height < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("Camera index must be nonnegative; dimensions and max_frames must be positive.")
    if headless and max_frames is None:
        raise ValueError("Headless camera mode requires --max-frames to finish automatically.")
    capture = cv2.VideoCapture(camera)
    recent = deque(maxlen=30)
    counts, reactions = Counter(), 0
    last_timestamp, frames = -1, 0
    started = time.perf_counter()
    device = getattr(processor.predictor, "device", "cpu")
    checkpoint = getattr(processor.predictor, "checkpoint", None)
    arch = checkpoint.get("architecture", "GestureCNN") if isinstance(checkpoint, dict) else "GestureCNN"
    print(f"PyTorch device: {device}; camera: {camera}; Q/Esc exits; S saves a local snapshot.", flush=True)
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open camera {camera}. Check camera permissions or try --camera 1.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        while max_frames is None or frames < max_frames:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok or frame is None:
                raise OSError("Camera stopped returning frames. Close other camera apps and restart.")
            if mirror:
                frame = cv2.flip(frame, 1)
            timestamp = max(last_timestamp + 1, int((frame_started - started) * 1000))
            result, crop = processor.process(frame, timestamp)
            last_timestamp = timestamp
            frames += 1
            counts[result["status"]] += 1
            reactions += int(result.get("reaction_triggered", False))
            if not headless:
                fps = len(recent) / sum(recent) if recent and sum(recent) > 0 else 0
                preview = render_frame(frame, result, crop, arch, fps)
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    output = snapshot_dir / f"capture_{uuid.uuid4().hex}.png"
                    write_preview(output, preview, {**result, "mirror": mirror, "source": "camera"}, crop)
                    print(f"Snapshot saved to {output}", flush=True)
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            recent.append(time.perf_counter() - frame_started)
    finally:
        capture.release()
        if not headless:
            cv2.destroyAllWindows()
    summary = {
        "frames": frames,
        "statuses": dict(counts),
        "reactions": reactions,
        "seconds": time.perf_counter() - started,
        "device": str(device),
        "mirror": mirror,
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_image(image_path: Path, processor: FrameProcessor, output: Path,
              checkpoint_path: Path) -> dict:
    rgb = np.asarray(load_rgb(image_path))
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result, crop = processor.process(frame, 0)
    checkpoint = getattr(processor.predictor, "checkpoint", None)
    arch = checkpoint.get("architecture", "GestureCNN") if isinstance(checkpoint, dict) else "GestureCNN"
    prep = checkpoint.get("preprocessing", {}) if isinstance(checkpoint, dict) else {}
    detector_device = getattr(processor.detector, "delegate_name", "CPU")
    device = getattr(processor.predictor, "device", "cpu")
    result.update(source=str(image_path.resolve()), mirror=False,
                  checkpoint=str(checkpoint_path.resolve()),
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  architecture=arch,
                  preprocessing=prep,
                  detector_device=detector_device,
                  device=str(device))
    preview = render_frame(frame, result, crop, arch)
    write_preview(output, preview, result, crop)
    print(json.dumps(result, indent=2))
    print(f"Preview: {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.7,
                        help="Heuristic score gate; not calibrated or tuned on test")
    parser.add_argument("--smoothing-window", type=int, default=SMOOTHING_WINDOW,
                        help="Recent hand frames averaged for the smoothed prediction")
    parser.add_argument("--min-stable-frames", "--stability-frames", dest="min_stable_frames", type=int, default=MIN_STABLE_FRAMES,
                        help="Consecutive confident frames before a gesture is stable")
    parser.add_argument("--no-hand-reset-frames", "--no-hand-reset", dest="no_hand_reset_frames", type=int, default=NO_HAND_RESET_FRAMES,
                        help="Consecutive NO_HAND frames that clear smoothing history")
    parser.add_argument("--detector-model", type=Path, default=DETECTOR_PATH)
    parser.add_argument("--download-detector", action="store_true", help="Cache the detector and exit without opening a camera")
    parser.add_argument("--image", type=Path, help="Detect/classify one photo without camera or GUI")
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "week7" / "image_preview.png")
    parser.add_argument("--headless", action="store_true", help="Read a bounded number of camera frames without a window")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    try:
        if args.download_detector:
            print(f"Detector ready: {ensure_detector_model(args.detector_model)}")
            return
        if not math.isfinite(args.confidence_threshold) or not 0 <= args.confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be finite and between 0 and 1.")
        smoothing_window = positive_int("smoothing_window", args.smoothing_window)
        min_stable_frames = positive_int("min_stable_frames", args.min_stable_frames)
        no_hand_reset_frames = positive_int("no_hand_reset_frames", args.no_hand_reset_frames)

        predictor = GesturePredictor(args.checkpoint, args.device)
        with MediaPipeHandDetector(args.detector_model) as detector:
            processor = FrameProcessor(
                predictor,
                detector,
                confidence_threshold=args.confidence_threshold,
                smoothing_window=smoothing_window,
                min_stable_frames=min_stable_frames,
                no_hand_reset_frames=no_hand_reset_frames,
            )
            if args.image:
                run_image(args.image, processor, args.output, args.checkpoint)
            else:
                run_camera(
                    processor,
                    args.camera,
                    args.width,
                    args.height,
                    not args.no_mirror,
                    args.headless,
                    args.max_frames,
                )
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        print("Stopped; camera and detector resources released.")


if __name__ == "__main__":
    main()
