"""OpenCV rendering for the 15-class live gesture recognition interface."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from deeplearning.config import GESTURE_CLASSES, MIN_STABLE_FRAMES, SMOOTHING_WINDOW
from deeplearning.smoothing import NO_STATE_LABELS

BG = (24, 28, 34)
CARD_BG = (36, 42, 50)
BAR_BG = (55, 60, 70)
GREEN = (90, 210, 100)
AMBER = (30, 190, 245)
ORANGE = (40, 140, 255)
RED = (80, 80, 235)
GRAY = (180, 180, 180)
CYAN = (235, 200, 60)
WHITE = (240, 245, 250)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _draw_landmarks(canvas: np.ndarray, landmarks: Any, width: int, height: int) -> None:
    if not isinstance(landmarks, (list, tuple, np.ndarray)) or len(landmarks) != 21:
        return
    pts: list[tuple[int, int]] = []
    for pt in landmarks:
        if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) < 2:
            return
        x = int(round(float(pt[0]) * width))
        y = int(round(float(pt[1]) * height))
        pts.append((max(0, min(width - 1, x)), max(0, min(height - 1, y))))
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, pts[a], pts[b], CYAN, 2, cv2.LINE_AA)
    for idx, (x, y) in enumerate(pts):
        pt_color = GREEN if idx in (4, 8, 12, 16, 20) else WHITE
        cv2.circle(canvas, (x, y), 4 if idx in (0, 4, 8, 12, 16, 20) else 3, pt_color, -1, cv2.LINE_AA)


def _state_color(result: dict) -> tuple[int, int, int]:
    if result.get("landmark_status") == "FALLBACK_VISUAL":
        return ORANGE
    if result.get("is_stable"):
        return GREEN
    status = result.get("status", "NO_HAND")
    stable = result.get("stable_label", status)
    if stable == "STABILIZING":
        return CYAN
    if status == "KNOWN":
        return GREEN
    if status == "UNKNOWN":
        return AMBER
    return GRAY


def render_frame(
    frame: np.ndarray,
    result: dict,
    crop: Image.Image | None,
    model_name: str,
    fps: float = 0.0,
) -> np.ndarray:
    height, width = frame.shape[:2]
    classes = result.get("classes", GESTURE_CLASSES)
    row_height = 22
    first_row = 370
    footer = first_row + len(classes) * row_height + 14
    canvas_height = max(height, footer + 70)
    canvas_width = width + 300
    canvas = np.full((canvas_height, canvas_width, 3), BG, dtype=np.uint8)
    canvas[:height, :width] = frame

    color = _state_color(result)
    status = result.get("status", "NO_HAND")
    lm_status = result.get("landmark_status")
    is_fallback = lm_status == "FALLBACK_VISUAL"
    is_stable = bool(result.get("is_stable", False))
    reaction_active = bool(result.get("reaction_active", False))
    reaction_triggered = bool(result.get("reaction_triggered", False))
    stable_label = str(result.get("stable_label", result.get("label", status)))

    needed = int(result.get("min_stable_frames", MIN_STABLE_FRAMES))
    count = int(result.get("stability_count", 0))

    raw_lbl = str(result.get("raw_label", result.get("label", status)))
    raw_conf = result.get("raw_confidence", result.get("confidence"))
    raw_score = raw_lbl if raw_conf is None else f"{raw_lbl} {raw_conf:.1%}"

    # Hand skeleton landmarks on camera canvas (never on classifier input crop).
    _draw_landmarks(canvas, result.get("landmarks"), width, height)

    # Bounding box on camera frame.
    box = result.get("box")
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        if reaction_triggered:
            cv2.rectangle(canvas, (max(0, x1 - 5), max(0, y1 - 5)), (min(width - 1, x2 + 4), min(height - 1, y2 + 4)), CYAN, 2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN, 3)
        elif reaction_active or is_stable:
            cv2.rectangle(canvas, (max(0, x1 - 3), max(0, y1 - 3)), (min(width - 1, x2 + 2), min(height - 1, y2 + 2)), CYAN, 1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    # Top camera overlay banner.
    cv2.rectangle(canvas, (0, 0), (width, 38), BG, -1)
    if is_stable:
        primary_banner = f"STABLE: {stable_label}"
        primary_color = GREEN
    elif stable_label == "STABILIZING":
        sm_lbl = result.get("smoothed_label", raw_lbl)
        sm_conf = result.get("smoothed_confidence")
        conf_str = f" {sm_conf:.1%}" if sm_conf is not None else ""
        primary_banner = f"SMOOTHED: {sm_lbl}{conf_str}"
        primary_color = CYAN
    elif status in NO_STATE_LABELS:
        primary_banner = status
        primary_color = GRAY
    else:
        primary_banner = f"STATE: {status}"
        primary_color = AMBER

    (primary_w, _), _ = cv2.getTextSize(primary_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    banner_scale = 0.65 if primary_w <= width - 24 else max(0.42, 0.65 * (width - 24) / max(1, primary_w))
    (primary_w, _), _ = cv2.getTextSize(primary_banner, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, 2)
    cv2.putText(canvas, primary_banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, banner_scale, primary_color, 2, cv2.LINE_AA)

    info_str = f"Raw: {raw_score} | Stab: {min(count, needed)}/{needed}"
    (tw, _), _ = cv2.getTextSize(info_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    info_x = width - tw - 12
    if info_x >= primary_w + 24:
        cv2.putText(canvas, info_str, (info_x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 210), 1, cv2.LINE_AA)

    # Secondary banners: prominent visual fallback warning or reaction banner.
    banner_y = 38
    if is_fallback:
        fb_text = "FALLBACK_VISUAL: IMAGE-ONLY (NO LANDMARKS)"
        (fb_w, _), _ = cv2.getTextSize(fb_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        fb_scale = 0.52 if fb_w <= width - 24 else max(0.36, 0.52 * (width - 24) / max(1, fb_w))
        cv2.rectangle(canvas, (0, banner_y), (width, banner_y + 30), ORANGE, -1)
        cv2.putText(canvas, fb_text, (12, banner_y + 21), cv2.FONT_HERSHEY_SIMPLEX, fb_scale, BG, 2, cv2.LINE_AA)
        banner_y += 30

    if reaction_triggered:
        cv2.rectangle(canvas, (0, banner_y), (width, banner_y + 30), CYAN, -1)
        cv2.putText(canvas, f"TRIGGERED: {stable_label.upper()}", (12, banner_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BG, 2, cv2.LINE_AA)
    elif reaction_active:
        cv2.rectangle(canvas, (0, banner_y), (width, banner_y + 28), (35, 75, 45), -1)
        cv2.putText(canvas, f"CONFIRMED: {stable_label.upper()}", (12, banner_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, GREEN, 1, cv2.LINE_AA)

    def text(value: str, y: int, scale: float = 0.45, tone: tuple[int, int, int] = (220, 225, 230),
             x_offset: int = 15, thickness: int = 1) -> None:
        cv2.putText(canvas, str(value), (width + x_offset, y), cv2.FONT_HERSHEY_SIMPLEX, scale, tone, thickness, cv2.LINE_AA)

    # Right sidebar header.
    text(f"HAND GESTURE ({len(classes)} classes)", 26, 0.52, WHITE, thickness=2)
    text(str(model_name), 48, 0.44, GRAY)
    processing_ms = float(result.get("processing_ms", 0.0))
    text(f"FPS {fps:.1f} | {processing_ms:.0f} ms", 68, 0.42, GRAY)

    # Stable prediction card.
    card_border = CYAN if reaction_triggered else (GREEN if is_stable else color)
    card_thick = 2 if (reaction_triggered or is_stable) else 1
    cv2.rectangle(canvas, (width + 10, 78), (width + 290, 146), CARD_BG, -1)
    cv2.rectangle(canvas, (width + 10, 78), (width + 290, 146), card_border, card_thick)
    text("STABLE PREDICTION", 94, 0.38, GRAY, 18)
    text(stable_label, 120, 0.72 if len(stable_label) < 13 else 0.58, color, 18, 2)
    if is_stable:
        card_sub = f"{needed}/{needed} frames - CONFIRMED"
    elif stable_label == "STABILIZING":
        card_sub = f"{min(count, needed)}/{needed} frames stabilizing"
    else:
        card_sub = status
    text(card_sub, 138, 0.38, color, 18)

    # Sidebar metadata.
    raw_tone = GREEN if status == "KNOWN" else AMBER if status == "UNKNOWN" else GRAY
    text(f"Raw: {raw_score}", 162, 0.42, raw_tone)

    smoothed_lbl = str(result.get("smoothed_label", raw_lbl))
    smoothed_conf = result.get("smoothed_confidence")
    smoothed_score = smoothed_lbl if smoothed_conf is None else f"{smoothed_lbl} {smoothed_conf:.1%}"
    win_size = result.get("smoothing_window", SMOOTHING_WINDOW)
    text(f"Smoothed (w={win_size}): {smoothed_score}", 180, 0.42, WHITE)

    text(f"Stability: {min(count, needed)}/{needed} frames", 198, 0.40, GRAY)

    if lm_status == "OK":
        text("Landmarks: OK", 216, 0.42, GREEN, thickness=1)
    elif is_fallback:
        cv2.rectangle(canvas, (width + 12, 203), (width + 288, 222), ORANGE, -1)
        text("Landmarks: FALLBACK_VISUAL", 217, 0.43, BG, x_offset=18, thickness=2)
    elif lm_status in ("NOT_USED", "NO_HAND"):
        text(f"Landmarks: {lm_status}", 216, 0.40, GRAY)
    elif result.get("landmarks_available"):
        text("Landmarks: OK", 216, 0.42, GREEN)
    else:
        text("Landmarks: N/A", 216, 0.40, GRAY)

    # 128x128 crop preview.
    box_x1, box_y1 = width + 86, 226
    box_x2, box_y2 = width + 214, 354
    if crop is not None:
        preview_crop = cv2.cvtColor(np.asarray(crop.resize((128, 128))), cv2.COLOR_RGB2BGR)
        canvas[box_y1:box_y2, box_x1:box_x2] = preview_crop
        cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), ORANGE if is_fallback else GRAY, 2 if is_fallback else 1)
    else:
        cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (32, 36, 44), -1)
        cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (60, 65, 75), 1)
        cv2.putText(canvas, "Show one hand", (box_x1 + 12, box_y1 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)

    # Probability bars.
    probs = result.get("smoothed_probabilities") or result.get("probabilities") or {}
    for idx, label in enumerate(classes):
        y = first_row + idx * row_height
        p = float(probs.get(label, 0.0))
        is_stable_cls = is_stable and (label == stable_label)
        cls_tone = GREEN if is_stable_cls else ((230, 235, 240) if p >= 0.5 else (180, 185, 190))
        prefix = "> " if is_stable_cls else ""
        text(f"{prefix}{label}: {p:.1%}", y, 0.38, cls_tone, thickness=2 if is_stable_cls else 1)
        bar_y = y + 3
        cv2.rectangle(canvas, (width + 15, bar_y), (width + 275, bar_y + 4), BAR_BG, -1)
        if p > 0:
            bar_w = int(round(260 * min(1.0, max(0.0, p))))
            bar_color = GREEN if is_stable_cls else color
            cv2.rectangle(canvas, (width + 15, bar_y), (width + 15 + bar_w, bar_y + 4), bar_color, -1)

    # Footer.
    thresh = float(result.get("confidence_threshold", 0.7))
    text(f"Threshold: {thresh:.2f} (heuristic)", footer, 0.40, GRAY)
    text(f"Window: {win_size} | Stable: {needed}", footer + 20, 0.40, GRAY)
    text("Q / Esc: exit  S: save snapshot", footer + 40, 0.40, GRAY)
    text("Scores are not accuracy guarantees", footer + 58, 0.36, (140, 145, 150))

    return canvas
