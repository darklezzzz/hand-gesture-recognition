"""Temporal probability smoothing and single-trigger gesture reactions for live inference."""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from deeplearning.config import (
    MIN_STABLE_FRAMES,
    NO_HAND_RESET_FRAMES,
    REACTION_DURATION_FRAMES,
    SMOOTHING_WINDOW,
)

NO_STATE_LABELS = ("NO_HAND",)


def positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def validate_threshold(name: str, value: Any) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating))
            or not math.isfinite(value) or not (0.0 <= value <= 1.0)):
        raise ValueError(f"{name} must be a finite float in [0, 1].")
    return float(value)


class PredictionSmoother:
    """Smooths class probabilities over a bounded window and triggers one reaction per stable gesture."""

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        window_size: int = SMOOTHING_WINDOW,
        min_stable_frames: int = MIN_STABLE_FRAMES,
        no_hand_reset_frames: int = NO_HAND_RESET_FRAMES,
        reaction_duration_frames: int = REACTION_DURATION_FRAMES,
    ):
        self.confidence_threshold = validate_threshold("confidence_threshold", confidence_threshold)
        self.window_size = positive_int("window_size", window_size)
        self.min_stable_frames = positive_int("min_stable_frames", min_stable_frames)
        self.no_hand_reset_frames = positive_int("no_hand_reset_frames", no_hand_reset_frames)
        self.reaction_duration_frames = positive_int("reaction_duration_frames", reaction_duration_frames)

        self.probability_history: deque[dict[str, float]] = deque(maxlen=self.window_size)
        self.candidate_gesture: str | None = None
        self.stability_count: int = 0
        self.stable_gesture: str | None = None
        self.last_triggered_gesture: str | None = None
        self.no_hand_streak: int = 0
        self.reaction_frames_left: int = 0
        self.reaction_gesture: str | None = None

    def reset(self, clear_reaction_lock: bool = True) -> None:
        self.probability_history.clear()
        self.candidate_gesture = None
        self.stability_count = 0
        self.stable_gesture = None
        self.reaction_frames_left = 0
        self.reaction_gesture = None
        self.no_hand_streak = 0
        if clear_reaction_lock:
            self.last_triggered_gesture = None

    def update(
        self,
        status: str,
        probabilities: dict[str, float] | None = None,
        classes: list[str] | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        conf_thresh = validate_threshold("threshold", threshold) if threshold is not None else self.confidence_threshold

        if status in NO_STATE_LABELS or not probabilities:
            self.probability_history.clear()
            self.candidate_gesture = None
            self.stability_count = 0
            self.stable_gesture = None
            self.reaction_frames_left = 0
            self.reaction_gesture = None
            self.no_hand_streak += 1
            if self.no_hand_streak >= self.no_hand_reset_frames:
                self.last_triggered_gesture = None
            return {
                "smoothed_class": None,
                "smoothed_confidence": None,
                "smoothed_probabilities": None,
                "smoothed_status": status,
                "smoothed_label": status,
                "candidate_gesture": None,
                "stable_gesture": None,
                "stable_label": status,
                "is_stable": False,
                "stability_count": 0,
                "min_stable_frames": self.min_stable_frames,
                "smoothing_window": self.window_size,
                "history_length": 0,
                "reaction_triggered": False,
                "reaction_active": False,
                "reaction_gesture": None,
                "reaction_frames_left": 0,
            }

        self.no_hand_streak = 0
        class_list = list(classes) if classes is not None else list(probabilities.keys())
        frame_probs = {c: float(probabilities.get(c, 0.0)) for c in class_list}
        self.probability_history.append(frame_probs)

        num_history = len(self.probability_history)
        smoothed_probabilities = {
            c: sum(h.get(c, 0.0) for h in self.probability_history) / num_history
            for c in class_list
        }
        smoothed_class = max(smoothed_probabilities, key=smoothed_probabilities.get)
        smoothed_confidence = float(smoothed_probabilities[smoothed_class])

        if smoothed_confidence >= conf_thresh:
            smoothed_status = "KNOWN"
            smoothed_label = smoothed_class
            if smoothed_class == self.candidate_gesture:
                self.stability_count += 1
            else:
                self.candidate_gesture = smoothed_class
                self.stability_count = 1
        else:
            smoothed_status = "UNKNOWN"
            smoothed_label = "UNKNOWN"
            self.candidate_gesture = None
            self.stability_count = 0
            self.stable_gesture = None

        reaction_triggered = False
        if self.stability_count >= self.min_stable_frames and self.candidate_gesture is not None:
            self.stable_gesture = self.candidate_gesture
            if self.last_triggered_gesture != self.stable_gesture:
                reaction_triggered = True
                self.last_triggered_gesture = self.stable_gesture
                self.reaction_gesture = self.stable_gesture
                self.reaction_frames_left = self.reaction_duration_frames
            elif self.reaction_frames_left > 0:
                self.reaction_frames_left -= 1
        else:
            self.stable_gesture = None
            self.reaction_frames_left = 0
            self.reaction_gesture = None

        is_stable = self.stable_gesture is not None
        stable_label = self.stable_gesture if is_stable else ("STABILIZING" if smoothed_status == "KNOWN" else "UNKNOWN")
        reaction_active = reaction_triggered or (is_stable and self.reaction_frames_left > 0)

        return {
            "smoothed_class": smoothed_class,
            "smoothed_confidence": smoothed_confidence,
            "smoothed_probabilities": smoothed_probabilities,
            "smoothed_status": smoothed_status,
            "smoothed_label": smoothed_label,
            "candidate_gesture": self.candidate_gesture,
            "stable_gesture": self.stable_gesture,
            "stable_label": stable_label,
            "is_stable": is_stable,
            "stability_count": self.stability_count,
            "min_stable_frames": self.min_stable_frames,
            "smoothing_window": self.window_size,
            "history_length": num_history,
            "reaction_triggered": reaction_triggered,
            "reaction_active": reaction_active,
            "reaction_gesture": self.reaction_gesture,
            "reaction_frames_left": self.reaction_frames_left,
        }
