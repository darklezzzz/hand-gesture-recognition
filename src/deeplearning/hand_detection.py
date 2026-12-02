"""MediaPipe finds hand landmarks only; our PyTorch network classifies the crop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from deeplearning.config import MODELS_DIR


DETECTOR_PATH = MODELS_DIR / "mediapipe" / "hand_landmarker.task"
DETECTOR_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DETECTOR_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

NUM_HAND_LANDMARKS = 21
LANDMARK_COORDS = 2
LANDMARK_DIM = 42
DEFAULT_LANDMARK_CACHE_NAME = "landmarks_cache.json"


def scale_landmarks_to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalized [0, 1] image coordinates into isotropic pixel xy coordinates."""
    if width < 1 or height < 1:
        raise ValueError("Image width and height must be positive.")
    values = np.asarray(points, dtype=np.float32)
    if (values.ndim != 2 or values.shape[0] != NUM_HAND_LANDMARKS
            or values.shape[1] not in (2, 3) or not np.isfinite(values[:, :2]).all()):
        raise ValueError(f"Expected finite landmarks of shape ({NUM_HAND_LANDMARKS}, 2) or ({NUM_HAND_LANDMARKS}, 3); got {values.shape}.")
    scaled = values[:, :2].copy()
    scaled[:, 0] *= float(width)
    scaled[:, 1] *= float(height)
    return scaled


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """Center relative to wrist and scale by max Euclidean distance from wrist."""
    values = np.asarray(points, dtype=np.float32)
    if (values.ndim != 2 or values.shape[0] != NUM_HAND_LANDMARKS
            or values.shape[1] not in (2, 3) or not np.isfinite(values[:, :2]).all()):
        raise ValueError(f"Expected finite landmarks of shape ({NUM_HAND_LANDMARKS}, 2) or ({NUM_HAND_LANDMARKS}, 3); got {values.shape}.")
    xy = values[:, :2]
    centered = xy - xy[0]
    scale = float(np.linalg.norm(centered, axis=1).max())
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError("Degenerate landmarks with zero or non-finite scale.")
    return (centered / scale).astype(np.float32)


def ensure_detector_model(path: Path = DETECTOR_PATH) -> Path:
    """Pin the official asset by URL and SHA; never silently replace an invalid cache."""
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != DETECTOR_SHA256:
            raise ValueError(f"Detector SHA-256 mismatch: {path}. Choose a new --detector-model path to download a clean copy.")
        return path
    try:
        with urlopen(DETECTOR_URL, timeout=60) as response:
            content = response.read()
    except (URLError, TimeoutError) as error:
        raise OSError("Cannot download the hand detector. Prepare it with 'uv run deeplearning --download-detector' while online.") from error
    if hashlib.sha256(content).hexdigest() != DETECTOR_SHA256:
        raise ValueError("Downloaded detector SHA-256 mismatch; file was not installed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(content)
    temporary.replace(path)
    return path


def box_from_landmarks(points: np.ndarray, width: int, height: int,
                       context: float = 0.2) -> tuple[int, int, int, int] | None:
    """Square, in-frame xyxy box with the same 20%-per-side context policy as crops."""
    values = np.asarray(points, dtype=float)
    if (width < 1 or height < 1 or not np.isfinite(context) or context < 0
            or values.ndim != 2 or values.shape[1] != 2 or len(values) < 2
            or not np.isfinite(values).all()):
        raise ValueError("Expected finite normalized xy landmarks and valid frame geometry.")
    pixels = np.clip(values, 0, 1) * np.array([width, height])
    minimum, maximum = pixels.min(axis=0), pixels.max(axis=0)
    extent = float((maximum - minimum).max())
    if extent < 1:
        return None
    side = min(width, height, max(1, int(np.ceil(extent * (1 + 2 * context)))))
    center = (minimum + maximum) / 2
    left = max(0, min(width - side, int(round(center[0] - side / 2))))
    top = max(0, min(height - side, int(round(center[1] - side / 2))))
    return left, top, left + side, top + side


def mediapipe_delegate() -> tuple[str, str]:
    """The installed macOS build needs its Metal service even for detection.

    Its CPU delegate aborts natively in TensorsToDetectionsCalculator.
    """
    return ("GPU/Metal", "GPU") if platform.system() == "Darwin" else ("CPU", "CPU")


def mediapipe_image(mp, rgb: np.ndarray, delegate_name: str):
    """Wrap an RGB uint8 array; MediaPipe's macOS Metal image bridge accepts RGBA pixel buffers."""
    if delegate_name == "GPU/Metal":
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        pixels, image_format = np.concatenate((rgb, alpha), axis=2), mp.ImageFormat.SRGBA
    else:
        pixels, image_format = rgb, mp.ImageFormat.SRGB
    return mp.Image(image_format=image_format, data=np.ascontiguousarray(pixels))


class MediaPipeHandDetector:
    def __init__(self, model_path: Path = DETECTOR_PATH, mode: str = "video"):
        if mode not in ("video", "image"):
            raise ValueError(f"Unsupported detector mode: {mode}. Must be 'video' or 'image'.")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.mode = mode
        self.delegate_name, delegate = mediapipe_delegate()
        running_mode = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        kwargs = dict(
            base_options=BaseOptions(model_asset_path=str(ensure_detector_model(model_path)),
                                     delegate=getattr(BaseOptions.Delegate, delegate)),
            running_mode=running_mode, num_hands=1,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
        if mode == "video":
            kwargs["min_tracking_confidence"] = 0.5
        options = vision.HandLandmarkerOptions(**kwargs)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1
        # Raw normalized [0, 1] xy of the last detected hand: (21, 2)
        self.last_landmarks: np.ndarray | None = None

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> tuple[int, int, int, int] | None:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Detector expects an RGB uint8 frame.")
        if timestamp_ms <= self.last_timestamp:
            raise ValueError("Video timestamps must increase strictly.")
        self.last_landmarks = None
        image = mediapipe_image(self.mp, rgb, self.delegate_name)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        self.last_timestamp = timestamp_ms
        if not result.hand_landmarks:
            return None
        points = np.array([[lm.x, lm.y] for lm in result.hand_landmarks[0]], dtype=np.float32)
        if len(points) == NUM_HAND_LANDMARKS:
            self.last_landmarks = points
        return box_from_landmarks(points, rgb.shape[1], rgb.shape[0])

    def detect_image_landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        if self.mode != "image":
            raise ValueError("detect_image_landmarks requires mode='image'.")
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Detector expects an RGB uint8 image.")
        image = mediapipe_image(self.mp, rgb, self.delegate_name)
        result = self.landmarker.detect(image)
        if not result.hand_landmarks:
            return None
        points = np.array([[lm.x, lm.y] for lm in result.hand_landmarks[0]], dtype=np.float32)
        if points.shape == (NUM_HAND_LANDMARKS, 2) and np.isfinite(points).all():
            return points
        return None

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def prepare_landmark_cache(root: Path, classes: list[str], cache_path: Path | None = None,
                           detector_model: Path = DETECTOR_PATH) -> dict:
    from deeplearning.dataset import SPLITS, inspect_dataset, load_rgb, require_valid

    cache_path = cache_path if cache_path is not None else root / DEFAULT_LANDMARK_CACHE_NAME
    rows = []
    for split in SPLITS:
        result = inspect_dataset(root / split, classes)
        require_valid(result)
        rows.extend((split, sample) for sample in result.samples)

    samples = {}
    with MediaPipeHandDetector(detector_model, mode="image") as detector:
        for split, sample in rows:
            rgb = np.asarray(load_rgb(sample.path), dtype=np.uint8)
            raw_points = detector.detect_image_landmarks(rgb)
            normalized = None
            if raw_points is not None:
                try:
                    normalized = normalize_landmarks(raw_points)
                except ValueError:
                    normalized = None
            relative = sample.path.relative_to(root).as_posix()
            samples[relative] = {
                "path": relative,
                "split": split,
                "class": sample.label,
                "sha256_rgb": sample.digest,
                "has_landmarks": normalized is not None,
                "landmarks": normalized.tolist() if normalized is not None else None,
            }

    samples = dict(sorted(samples.items()))
    entries = sorted(samples.values(), key=lambda entry: entry["path"])
    total = len(entries)
    detected = sum(1 for e in entries if e["has_landmarks"])
    missing = total - detected
    rate = detected / total if total else 0.0

    by_split = {}
    for split in SPLITS:
        split_entries = [e for e in entries if e["split"] == split]
        s_total = len(split_entries)
        s_detected = sum(1 for e in split_entries if e["has_landmarks"])
        s_missing = s_total - s_detected
        s_rate = s_detected / s_total if s_total else 0.0
        by_split[split] = {
            "total": s_total,
            "detected": s_detected,
            "missing": s_missing,
            "coverage": s_rate,
            "total_images": s_total,
            "detected_images": s_detected,
            "missing_images": s_missing,
            "detection_rate": s_rate,
            "by_class": {
                label: {
                    "total": sum(1 for e in split_entries if e["class"] == label),
                    "detected": sum(1 for e in split_entries if e["class"] == label and e["has_landmarks"]),
                    "missing": sum(1 for e in split_entries if e["class"] == label and not e["has_landmarks"]),
                    "coverage": (sum(1 for e in split_entries if e["class"] == label and e["has_landmarks"]) /
                                 max(1, sum(1 for e in split_entries if e["class"] == label))),
                }
                for label in classes
            },
            "classes": {
                label: {
                    "total": sum(1 for e in split_entries if e["class"] == label),
                    "detected": sum(1 for e in split_entries if e["class"] == label and e["has_landmarks"]),
                    "missing": sum(1 for e in split_entries if e["class"] == label and not e["has_landmarks"]),
                    "coverage": (sum(1 for e in split_entries if e["class"] == label and e["has_landmarks"]) /
                                 max(1, sum(1 for e in split_entries if e["class"] == label))),
                }
                for label in classes
            },
            "missing_paths": [e["path"] for e in split_entries if not e["has_landmarks"]],
        }

    by_class = {
        label: {
            "total": sum(1 for e in entries if e["class"] == label),
            "detected": sum(1 for e in entries if e["class"] == label and e["has_landmarks"]),
            "missing": sum(1 for e in entries if e["class"] == label and not e["has_landmarks"]),
            "coverage": (sum(1 for e in entries if e["class"] == label and e["has_landmarks"]) /
                         max(1, sum(1 for e in entries if e["class"] == label))),
        }
        for label in classes
    }

    manifest_path = root / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None

    summary = {
        "total_images": total,
        "detected_images": detected,
        "missing_images": missing,
        "detection_rate": rate,
        "by_split": by_split,
        "by_class": by_class,
        "missing_strategy": "zero landmark vector with has_landmarks=0 mask",
        "total": total,
        "detected": detected,
        "missing": missing,
        "coverage": rate,
        "splits": by_split,
        "classes": by_class,
    }

    cache = {
        "format_version": 1,
        "dataset_root": str(root.resolve()),
        "dataset_manifest_sha256": manifest_hash,
        "classes": list(classes),
        "detector_sha256": DETECTOR_SHA256,
        "detector_running_mode": "IMAGE",
        "min_hand_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "coordinates": "wrist-centred, divided by max Euclidean distance from wrist",
        "summary": summary,
        "samples": samples,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(cache, indent=1) + "\n", encoding="utf-8")
    temporary.replace(cache_path)
    return cache


def load_landmark_cache(root: Path, classes: list[str], cache_path: Path | None = None) -> dict:
    from deeplearning.dataset import SPLITS, inspect_dataset, require_valid

    cache_path = cache_path if cache_path is not None else root / DEFAULT_LANDMARK_CACHE_NAME
    if not cache_path.exists():
        raise ValueError(f"Landmark cache does not exist: {cache_path}")
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Corrupt landmark cache: {cache_path}") from error

    if cache.get("format_version") != 1 or cache.get("classes") != list(classes):
        raise ValueError("Landmark cache format version or class order does not match.")
    if "detector_sha256" in cache and cache.get("detector_sha256") != DETECTOR_SHA256:
        raise ValueError("Landmark cache was produced by a different hand detector.")
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and cache.get("dataset_manifest_sha256") is not None:
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if cache.get("dataset_manifest_sha256") != manifest_hash:
            raise ValueError("Landmark cache is stale: dataset manifest changed.")
    samples = cache.get("samples")
    if not isinstance(samples, dict):
        raise ValueError("Landmark cache must contain a samples dictionary.")

    rows = []
    for split in SPLITS:
        result = inspect_dataset(root / split, classes)
        require_valid(result)
        rows.extend((split, sample) for sample in result.samples)

    if len(samples) != len(rows):
        raise ValueError(f"Landmark cache sample count ({len(samples)}) does not match dataset ({len(rows)}).")

    for split, sample in rows:
        relative = sample.path.relative_to(root).as_posix()
        entry = samples.get(relative)
        if (not isinstance(entry, dict) or entry.get("path") != relative or entry.get("split") != split
                or entry.get("class") != sample.label or entry.get("sha256_rgb") != sample.digest):
            raise ValueError(f"Landmark cache entry is missing or stale for {relative}.")
        if entry.get("has_landmarks") is True:
            values = np.asarray(entry.get("landmarks"), dtype=np.float32)
            if values.shape != (NUM_HAND_LANDMARKS, 2) or not np.isfinite(values).all():
                raise ValueError(f"Invalid cached landmarks for {relative}.")
        elif entry.get("has_landmarks") is False:
            if entry.get("landmarks") is not None:
                raise ValueError(f"Invalid missing-landmark entry for {relative}.")
        else:
            raise ValueError(f"Invalid has_landmarks flag for {relative}.")

    cache["cache_path"] = str(cache_path.resolve())
    cache["cache_sha256"] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    return cache
