"""Project-wide configuration.

All tuneable constants live here so nothing is hard-coded elsewhere.
Paths are always relative to the project root (resolved at import time).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

# ──────────────────────────────────────────────
# Paths (relative to project root)
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # src/deeplearning/ → src/ → DeepLearning/
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw15"
PROCESSED_DATA_DIR = DATA_DIR / "processed15"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"

# ──────────────────────────────────────────────
# Gesture classes
# ──────────────────────────────────────────────
GESTURE_CLASSES: list[str] = [
    "thumbs_up",
    "thumbs_down",
    "peace",
    "ok",
    "open_palm",
    "fist",
]
NUM_CLASSES: int = len(GESTURE_CLASSES)
EXTENDED_GESTURE_CLASSES = GESTURE_CLASSES + [
    "call", "four", "mute", "one", "rock", "three", "two_up", "grabbing", "point",
]
CLASS_SETS = {"six": GESTURE_CLASSES, "fifteen": EXTENDED_GESTURE_CLASSES}

# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
SEED: int = 42

# Dataset preparation (train / validation / test).
SPLIT_RATIOS: tuple[float, float, float] = (0.7, 0.15, 0.15)
IMAGE_MEAN: tuple[float, float, float] = (0.5, 0.5, 0.5)
IMAGE_STD: tuple[float, float, float] = (0.5, 0.5, 0.5)


def seed_everything(seed: int = SEED) -> None:
    """Fix random state for Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────
# Baseline training hyper-parameters
# ──────────────────────────────────────────────
IMAGE_SIZE: int = 128
BATCH_SIZE: int = 32
LEARNING_RATE: float = 1e-3
NUM_EPOCHS: int = 20
WEIGHT_DECAY: float = 1e-4
EARLY_STOPPING_PATIENCE: int = 5

# ──────────────────────────────────────────────
# Camera settings
# ──────────────────────────────────────────────
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480

# ──────────────────────────────────────────────
# Week 8 live temporal smoothing defaults
# ──────────────────────────────────────────────
SMOOTHING_WINDOW: int = 5
MIN_STABLE_FRAMES: int = 3
NO_HAND_RESET_FRAMES: int = 2
REACTION_DURATION_FRAMES: int = 6
# Single source of truth for landmark status values across live inference, UI, and reports.
LANDMARK_STATUSES: tuple[str, ...] = ("OK", "FALLBACK_VISUAL", "NO_HAND", "NOT_USED")
