"""Deterministic smoothing, stability, reaction, and visual-fallback scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np

from deeplearning.config import EXTENDED_GESTURE_CLASSES
from deeplearning.live import FrameProcessor
from deeplearning.smoothing import PredictionSmoother


def _probs(classes: list[str], winner: str, conf: float) -> dict[str, float]:
    rem = (1.0 - conf) / max(1, len(classes) - 1)
    return {c: (conf if c == winner else rem) for c in classes}


def run_smoothing_scenarios(classes: list[str] = EXTENDED_GESTURE_CLASSES) -> list[dict[str, Any]]:
    """Run 6 deterministic smoothing & reaction scenarios and verify expected outcomes."""
    scenarios: list[dict[str, Any]] = []

    # 1. Stable gesture -> exactly 1 reaction
    s1 = PredictionSmoother(confidence_threshold=0.7, window_size=5, min_stable_frames=3,
                            no_hand_reset_frames=2, reaction_duration_frames=6)
    res1 = [s1.update("KNOWN", _probs(classes, "four", 0.92), classes) for _ in range(8)]
    triggers1 = sum(1 for r in res1 if r["reaction_triggered"])
    ok1 = triggers1 == 1 and res1[2]["is_stable"] and res1[2]["stable_label"] == "four"
    scenarios.append({
        "scenario": "Стабильный жест (8 кадров four @ 0.92)",
        "expected": "is_stable=True с 3-го кадра, ровно 1 reaction_triggered",
        "actual": f"stable_frame=3 ({res1[2]['stable_label']}), triggers={triggers1}",
        "passed": ok1,
    })

    # 2. Flickering between gestures -> no reaction
    s2 = PredictionSmoother(confidence_threshold=0.7, window_size=5, min_stable_frames=3,
                            no_hand_reset_frames=2, reaction_duration_frames=6)
    seq2 = ["four", "three", "four", "three", "four", "three"]
    res2 = [s2.update("KNOWN", _probs(classes, g, 0.85), classes) for g in seq2]
    triggers2 = sum(1 for r in res2 if r["reaction_triggered"])
    stable2 = any(r["is_stable"] for r in res2)
    ok2 = triggers2 == 0 and not stable2
    scenarios.append({
        "scenario": "Мерцание между жестами (four/three через кадр)",
        "expected": "is_stable=False, 0 реакций",
        "actual": f"any_stable={stable2}, triggers={triggers2}",
        "passed": ok2,
    })

    # 3. Hand lost for 1 frame (< NO_HAND_RESET_FRAMES=2) -> no retrigger for same gesture
    s3 = PredictionSmoother(confidence_threshold=0.7, window_size=5, min_stable_frames=3,
                            no_hand_reset_frames=2, reaction_duration_frames=6)
    for _ in range(3):
        s3.update("KNOWN", _probs(classes, "peace", 0.92), classes)
    s3.update("NO_HAND", None)
    after_1 = [s3.update("KNOWN", _probs(classes, "peace", 0.92), classes) for _ in range(4)]
    triggers3 = sum(1 for r in after_1 if r["reaction_triggered"])
    ok3 = triggers3 == 0 and after_1[-1]["is_stable"]
    scenarios.append({
        "scenario": "Рука пропала на 1 кадр (< NO_HAND_RESET_FRAMES=2)",
        "expected": "История очищается, но повторная реакция на тот же жест заблокирована (0 triggers)",
        "actual": f"retriggers={triggers3}, final_stable={after_1[-1]['is_stable']}",
        "passed": ok3,
    })

    # 4. Hand lost for >= 2 frames -> retrigger allowed
    s4 = PredictionSmoother(confidence_threshold=0.7, window_size=5, min_stable_frames=3,
                            no_hand_reset_frames=2, reaction_duration_frames=6)
    for _ in range(3):
        s4.update("KNOWN", _probs(classes, "peace", 0.92), classes)
    s4.update("NO_HAND", None)
    s4.update("NO_HAND", None)
    after_2 = [s4.update("KNOWN", _probs(classes, "peace", 0.92), classes) for _ in range(4)]
    triggers4 = sum(1 for r in after_2 if r["reaction_triggered"])
    ok4 = triggers4 == 1
    scenarios.append({
        "scenario": "Рука пропала на 2 кадра (>= NO_HAND_RESET_FRAMES=2)",
        "expected": "Блокировка снята, новая реакция разрешена (1 trigger)",
        "actual": f"retriggers={triggers4}",
        "passed": ok4,
    })

    # 5. Low confidence (< 0.7) -> UNKNOWN
    s5 = PredictionSmoother(confidence_threshold=0.7, window_size=5, min_stable_frames=3,
                            no_hand_reset_frames=2, reaction_duration_frames=6)
    res5 = [s5.update("UNKNOWN", _probs(classes, "four", 0.45), classes) for _ in range(4)]
    ok5 = all(r["smoothed_status"] == "UNKNOWN" and r["stable_label"] == "UNKNOWN" and not r["reaction_triggered"] for r in res5)
    scenarios.append({
        "scenario": "Низкая уверенность (4 кадра @ 0.45 < 0.70)",
        "expected": "smoothed_status=UNKNOWN, stable_label=UNKNOWN, 0 реакций",
        "actual": f"status={res5[-1]['smoothed_status']}, label={res5[-1]['stable_label']}",
        "passed": ok5,
    })

    # 6. FALLBACK_VISUAL through FrameProcessor (missing landmarks -> visual-only classification)
    class _StubPredictor:
        uses_landmarks = True
        checkpoint = {"architecture": "MobileNetLandmarkFusion", "classes": classes}

        def predict(self, crop, landmarks=None):
            return {
                "predicted_class": "open_palm",
                "confidence": 0.91,
                "probabilities": _probs(classes, "open_palm", 0.91),
                "landmarks_used": landmarks is not None,
            }

    class _StubDetector:
        last_landmarks = None

        def detect(self, rgb, ts):
            return (20, 20, 140, 140)

    proc = FrameProcessor(_StubPredictor(), _StubDetector(), confidence_threshold=0.7)
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    fb_res = [proc.process(dummy, i)[0] for i in range(3)]
    ok6 = (
        all(r["landmark_status"] == "FALLBACK_VISUAL" and not r["landmarks_available"] for r in fb_res)
        and fb_res[-1]["is_stable"]
        and fb_res[-1]["stable_label"] == "open_palm"
        and fb_res[-1]["reaction_triggered"]
    )
    scenarios.append({
        "scenario": "FALLBACK_VISUAL (рука найдена, landmarks=None, 3 кадра)",
        "expected": "landmark_status=FALLBACK_VISUAL, визуальная классификация работает и стабилизируется",
        "actual": f"landmark_status={fb_res[-1]['landmark_status']}, stable={fb_res[-1]['stable_label']}, triggered={fb_res[-1]['reaction_triggered']}",
        "passed": ok6,
    })

    return scenarios
