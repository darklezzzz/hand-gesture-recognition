"""Pipeline smoke check (detector -> crop -> classifier) and repeatable stage throughput benchmarks."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import cv2
import matplotlib
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from deeplearning.config import (
    EXTENDED_GESTURE_CLASSES,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)
from deeplearning.dataset import load_rgb
from deeplearning.hand_detection import (
    DETECTOR_PATH,
    MediaPipeHandDetector,
    scale_landmarks_to_pixels,
)
from deeplearning.inference import GesturePredictor
from deeplearning.live import FrameProcessor
from deeplearning.ui import GREEN, RED, _draw_landmarks


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _detect_cpu_brand() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def _has_display() -> bool:
    if platform.system() == "Linux":
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    if font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _annotate_sample_frame(frame_bgr: np.ndarray, box: tuple[int, int, int, int] | None, landmarks: Any) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN, 3, cv2.LINE_AA)
        _draw_landmarks(canvas, landmarks, w, h)
    return canvas


def _draw_preview_overlay(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int] | None,
    landmarks: Any,
    *,
    title: str,
    subtitle: str,
    preview_fps: float,
    countdown: int | None = None,
    progress: tuple[int, int] | None = None,
) -> np.ndarray:
    canvas = _annotate_sample_frame(frame_bgr, box, landmarks)
    h, w = canvas.shape[:2]
    # Scale display canvas down if Full HD / 4K so it fits comfortably on laptop screens
    max_w = 960
    if w > max_w:
        scale = max_w / float(w)
        canvas = cv2.resize(canvas, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ch, cw = canvas.shape[:2]

    # Semi-transparent top banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (cw, 108), (18, 22, 28), -1)
    if progress is not None:
        cv2.rectangle(overlay, (0, ch - 58), (cw, ch), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    f_big = _load_font(28)
    f_med = _load_font(18)
    f_small = _load_font(15)
    f_huge = _load_font(96)

    hand_found = box is not None
    status_text = "РУКА НАЙДЕНА" if hand_found else "РУКИ НЕТ"
    status_rgb = (80, 220, 110) if hand_found else (240, 85, 85)
    draw.text((18, 12), status_text, font=f_big, fill=status_rgb)
    draw.text((18, 48), title, font=f_med, fill=(240, 245, 250))
    draw.text((18, 76), subtitle, font=f_small, fill=(195, 205, 215))

    meta = f"{w}x{h}  |  предпросмотр: {preview_fps:.1f} кадр/с"
    meta_bbox = draw.textbbox((0, 0), meta, font=f_small)
    draw.text((cw - (meta_bbox[2] - meta_bbox[0]) - 18, 18), meta, font=f_small, fill=(210, 220, 230))

    if countdown is not None:
        c_str = str(countdown)
        c_bbox = draw.textbbox((0, 0), c_str, font=f_huge)
        tw, th = c_bbox[2] - c_bbox[0], c_bbox[3] - c_bbox[1]
        cx, cy = (cw - tw) // 2, (ch - th) // 2
        draw.rounded_rectangle([cx - 34, cy - 20, cx + tw + 34, cy + th + 28], radius=16, fill=(18, 22, 28))
        draw.text((cx, cy), c_str, font=f_huge, fill=(250, 215, 70))

    if progress is not None:
        cur, tot = progress
        ratio = max(0.0, min(1.0, cur / max(1, tot)))
        bar_x1, bar_x2 = 18, cw - 18
        bar_y1, bar_y2 = ch - 24, ch - 10
        draw.rectangle([bar_x1, bar_y1, bar_x2, bar_y2], fill=(60, 68, 78))
        draw.rectangle([bar_x1, bar_y1, int(bar_x1 + (bar_x2 - bar_x1) * ratio), bar_y2], fill=(80, 210, 110))
        draw.text((18, ch - 50), f"Захват кадров в память: {cur}/{tot}", font=f_med, fill=(240, 245, 250))

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def _capture_phase_with_preview(
    cap: cv2.VideoCapture,
    detector: MediaPipeHandDetector,
    ts_ref: list[int],
    *,
    want_hand: bool,
    num_frames: int,
    window_name: str,
    stable_needed: int = 15,
    timeout_sec: float = 60.0,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Interactive preview -> 3-2-1 countdown -> raw BGR frame capture into memory (main thread)."""
    phase_title = "Фаза 1/2: покажите руку в кадре" if want_hand else "Фаза 2/2: уберите руку из кадра"
    countdown_title = "Держите руку, захват..." if want_hand else "Не показывайте руку, захват..."
    streak = 0
    start_t = time.monotonic()
    last_t = start_t
    fps_ema = 0.0

    # Stage 1: wait for stable condition (N=15 consecutive frames) or Space key
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            return [], None
        now = time.monotonic()
        dt = max(1e-4, now - last_t)
        last_t = now
        fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = detector.detect(rgb, ts_ref[0])
        ts_ref[0] += 33
        matched = (box is not None) if want_hand else (box is None)
        streak = (streak + 1) if matched else 0

        remaining = max(0, int(timeout_sec - (now - start_t)))
        sub = (
            f"Подготовка: {streak}/{stable_needed} кадров | Space — старт вручную | Q/Esc — пропустить ({remaining} с)"
        )
        vis = _draw_preview_overlay(
            frame, box, detector.last_landmarks, title=phase_title, subtitle=sub, preview_fps=fps_ema
        )
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            print(f"[benchmark] Фаза {'«с рукой»' if want_hand else '«без руки»'} пропущена пользователем.")
            return [], None
        if key == 32 or streak >= stable_needed:
            break
        if (now - start_t) >= timeout_sec:
            print(
                f"[benchmark] Таймаут {int(timeout_sec)} с: фаза {'«с рукой»' if want_hand else '«без руки»'} "
                "пропущена (пометка «не измерено»)."
            )
            return [], None

    # Stage 2: 3-2-1 countdown (~0.85 s per digit)
    countdown_start = time.monotonic()
    step_sec = 0.85
    while True:
        elapsed = time.monotonic() - countdown_start
        if elapsed >= 3.0 * step_sec:
            break
        digit = max(1, 3 - int(elapsed // step_sec))
        ok, frame = cap.read()
        if not ok or frame is None:
            return [], None
        now = time.monotonic()
        dt = max(1e-4, now - last_t)
        last_t = now
        fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = detector.detect(rgb, ts_ref[0])
        ts_ref[0] += 33
        vis = _draw_preview_overlay(
            frame, box, detector.last_landmarks, title=countdown_title,
            subtitle="Приготовьтесь — скоро начнётся захват кадров в память (Q/Esc — отмена)",
            preview_fps=fps_ema, countdown=digit,
        )
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return [], None

    # Stage 3: capture num_frames clean BGR frames into memory
    captured: list[np.ndarray] = []
    sample_annotated: np.ndarray | None = None
    while len(captured) < num_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        captured.append(frame.copy())
        now = time.monotonic()
        dt = max(1e-4, now - last_t)
        last_t = now
        fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = detector.detect(rgb, ts_ref[0])
        ts_ref[0] += 33
        if sample_annotated is None and ((want_hand and box is not None) or (not want_hand and box is None)):
            sample_annotated = _annotate_sample_frame(frame, box, detector.last_landmarks)
        vis = _draw_preview_overlay(
            frame, box, detector.last_landmarks, title=countdown_title,
            subtitle="Идёт запись кадров в память (предпросмотр не входит в замер стадий)",
            preview_fps=fps_ema, progress=(len(captured), num_frames),
        )
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
    if sample_annotated is None and captured:
        sample_annotated = captured[0].copy()
    return captured, sample_annotated


def _capture_camera_frames(
    num_frames: int,
    *,
    preview: bool,
    bench_frames_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], str | None, dict[str, str]]:
    """Capture camera frames (with interactive preview or headless --no-preview) and release camera/UI."""
    cap = cv2.VideoCapture(0)
    saved_samples: dict[str, str] = {}
    with_hand_frames: list[np.ndarray] = []
    without_hand_frames: list[np.ndarray] = []
    resolution: str | None = None
    use_gui = preview and _has_display()
    window_open = False
    window_name = "Benchmark Capture Preview"

    try:
        if not cap.isOpened():
            print("[benchmark] Камера недоступна, замер «кадры с камеры» пропущен.")
            return [], [], None, {}

        ok, probe = cap.read()
        if not ok or probe is None:
            print("[benchmark] Не удалось прочитать кадр с камеры, замер «кадры с камеры» пропущен.")
            return [], [], None, {}
        h, w = probe.shape[:2]
        resolution = f"{w}x{h}"
        print(f"[benchmark] Camera resolution: {resolution}")

        if use_gui:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                window_open = True
                ts_ref = [1]
                with MediaPipeHandDetector(DETECTOR_PATH, mode="video") as detector:
                    with_hand_frames, sample_wh = _capture_phase_with_preview(
                        cap, detector, ts_ref, want_hand=True, num_frames=num_frames, window_name=window_name
                    )
                    without_hand_frames, sample_nh = _capture_phase_with_preview(
                        cap, detector, ts_ref, want_hand=False, num_frames=num_frames, window_name=window_name
                    )
                bench_frames_dir.mkdir(parents=True, exist_ok=True)
                if sample_wh is not None:
                    p_wh = bench_frames_dir / "camera_with_hand.png"
                    cv2.imwrite(str(p_wh), sample_wh)
                    saved_samples["with_hand"] = str(p_wh.as_posix())
                    print(f"[benchmark] Saved with-hand sample: {p_wh}")
                if sample_nh is not None:
                    p_nh = bench_frames_dir / "camera_without_hand.png"
                    cv2.imwrite(str(p_nh), sample_nh)
                    saved_samples["without_hand"] = str(p_nh.as_posix())
                    print(f"[benchmark] Saved without-hand sample: {p_nh}")
            except cv2.error as exc:
                print(f"[benchmark] Предпросмотр OpenCV недоступен ({exc}), переключение на режим --no-preview.")
                use_gui = False

        if not use_gui:
            raw_frames = [probe.copy()]
            for _ in range(num_frames - 1):
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                raw_frames.append(fr)
            with_hand_frames = raw_frames
            without_hand_frames = []
    finally:
        cap.release()
        if window_open:
            cv2.destroyAllWindows()
            for _ in range(4):
                cv2.waitKey(1)

    return with_hand_frames, without_hand_frames, resolution, saved_samples


def run_smoke_pipeline(
    checkpoint_path: Path = MODELS_DIR / "fusion_final" / "best.pt",
    root: Path = PROCESSED_DATA_DIR,
    out_dir: Path = OUTPUTS_DIR / "week8",
    device_name: str = "auto",
) -> dict[str, Any]:
    """Run full detector -> crop -> classifier pipeline on 1 test photo per class (15 total)."""
    predictor = GesturePredictor(checkpoint_path, device_name=device_name)
    rows = []
    with MediaPipeHandDetector(DETECTOR_PATH, mode="video") as detector:
        proc = FrameProcessor(predictor, detector, confidence_threshold=0.7)
        for idx, label in enumerate(EXTENDED_GESTURE_CLASSES):
            img_path = sorted((root / "test" / label).glob("*.png"))[0]
            rgb = np.asarray(load_rgb(img_path), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            proc.smoother.reset()
            res, _ = proc.process(bgr, (idx + 1) * 33)
            rows.append({
                "true_class": label,
                "image": img_path.relative_to(root).as_posix(),
                "status": res["status"],
                "predicted_class": res["predicted_class"],
                "confidence": round(float(res["confidence"]), 4) if res["confidence"] is not None else None,
                "landmark_status": res["landmark_status"],
                "correct": res["predicted_class"] == label,
            })
    detected = sum(1 for r in rows if r["status"] != "NO_HAND")
    correct = sum(1 for r in rows if r["correct"])
    mismatches = [r for r in rows if not r["correct"]]
    mismatch_summary = (
        "; ".join(
            f"`{r['true_class']}` → `{r['predicted_class']}` ({r['status']}, "
            f"{r['confidence']:.2%})" if r["confidence"] is not None
            else f"`{r['true_class']}` → `{r['predicted_class']}` ({r['status']})"
            for r in mismatches
        )
        if mismatches else "нет"
    )
    report = {
        "checkpoint": str(checkpoint_path.as_posix()),
        "device": str(predictor.device),
        "caveat": (
            "Это проверка работоспособности конвейера «детектор → crop → классификатор», "
            "а не оценка точности классификации: тестовые снимки в data/processed15/test уже "
            "являются обрезанными кропами рук (по 1 снимку на класс)."
        ),
        "total": len(rows),
        "detector_found": detected,
        "detector_missed": len(rows) - detected,
        "correct": correct,
        "mismatches": [
            {
                "true_class": r["true_class"],
                "predicted_class": r["predicted_class"],
                "status": r["status"],
                "confidence": r["confidence"],
            }
            for r in mismatches
        ],
        "per_class": rows,
    }
    (out_dir / "smoke_detector_pipeline.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [
        "# Проверка работоспособности конвейера «детектор → crop → классификатор» (15 классов)",
        "",
        f"> **Назначение таблицы:** {report['caveat']}",
        "",
        f"- **Итого:** детектор нашёл руку на **{detected}/{len(rows)}** снимках (пропусков: **{len(rows) - detected}**), классификатор совпал с меткой на **{correct}/{len(rows)}** снимках.",
        f"- **Неверно классифицированные классы ({len(mismatches)} из {len(rows)}):** {mismatch_summary}.",
        "",
        "*Таблица: проверка прохождения конвейера на 15 тестовых снимках (не является оценкой точности в живом режиме).*",
        "",
        "| Истинный класс | Статус | Предсказание | Уверенность | Landmarks | Совпадение |",
        "|---|---|---|---:|---|---|",
    ]
    for r in rows:
        conf_s = f"{r['confidence']:.2%}" if r["confidence"] is not None else "—"
        md.append(f"| `{r['true_class']}` | {r['status']} | `{r['predicted_class']}` | {conf_s} | {r['landmark_status']} | {'да' if r['correct'] else 'нет'} |")
    (out_dir / "smoke_detector_pipeline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def _stage_stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _group_summary(det: list[float], crop: list[float], cls: list[float], tot: list[float]) -> dict[str, Any] | None:
    if not tot:
        return None
    t_stats = _stage_stats(tot)
    assert t_stats is not None
    return {
        "frames": len(tot),
        "detector": _stage_stats(det),
        "crop": _stage_stats(crop),
        "classifier": _stage_stats(cls),
        "total": t_stats,
        "throughput_frames_per_sec": round(1000.0 / t_stats["median_ms"], 1) if t_stats["median_ms"] > 0 else 0.0,
    }


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _benchmark_single_repeat(
    frames_bgr: list[np.ndarray],
    checkpoint_path: Path,
    device_name: str,
    warmup_frames: int = 30,
) -> dict[str, Any]:
    predictor = GesturePredictor(checkpoint_path, device_name=device_name)
    wh_det, wh_crop, wh_cls, wh_tot = [], [], [], []
    nh_det, nh_crop, nh_cls, nh_tot = [], [], [], []
    with MediaPipeHandDetector(DETECTOR_PATH, mode="video") as detector:
        ts = 1
        for i in range(warmup_frames):
            frame = frames_bgr[i % len(frames_bgr)]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            box = detector.detect(rgb, ts)
            ts += 33
            if box is not None:
                crop = Image.fromarray(rgb).crop(box).resize((256, 256), Image.Resampling.LANCZOS)
                lm = detector.last_landmarks
                lm_px = scale_landmarks_to_pixels(lm, frame.shape[1], frame.shape[0]) if lm is not None else None
                predictor.predict(crop, landmarks=lm_px)
        _sync_device(predictor.device)

        for frame in frames_bgr:
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()
            box = detector.detect(rgb, ts)
            ts += 33
            t2 = time.perf_counter()
            crop = None
            if box is not None:
                crop = Image.fromarray(rgb).crop(box).resize((256, 256), Image.Resampling.LANCZOS)
            t3 = time.perf_counter()
            if crop is not None:
                lm = detector.last_landmarks
                lm_px = scale_landmarks_to_pixels(lm, frame.shape[1], frame.shape[0]) if lm is not None else None
                predictor.predict(crop, landmarks=lm_px)
                _sync_device(predictor.device)
            t4 = time.perf_counter()
            d_ms, c_ms, k_ms, a_ms = (t2 - t1) * 1000.0, (t3 - t2) * 1000.0, (t4 - t3) * 1000.0, (t4 - t0) * 1000.0
            if box is not None:
                wh_det.append(d_ms); wh_crop.append(c_ms); wh_cls.append(k_ms); wh_tot.append(a_ms)
            else:
                nh_det.append(d_ms); nh_crop.append(c_ms); nh_cls.append(k_ms); nh_tot.append(a_ms)

    h, w = frames_bgr[0].shape[:2]
    return {
        "classifier_device": str(predictor.device),
        "detector_delegate": detector.delegate_name,
        "frame_resolution": f"{w}x{h}",
        "frames": len(frames_bgr),
        "with_hand": _group_summary(wh_det, wh_crop, wh_cls, wh_tot),
        "without_hand": _group_summary(nh_det, nh_crop, nh_cls, nh_tot),
    }


def _aggregate_group(group_runs: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    valid = [g for g in group_runs if g is not None]
    if not valid:
        return None
    agg_stages: dict[str, dict[str, float]] = {}
    for stage in ("detector", "crop", "classifier", "total"):
        meds = [g[stage]["median_ms"] for g in valid]
        p95s = [g[stage]["p95_ms"] for g in valid]
        agg_stages[stage] = {
            "median_ms": round(float(np.median(meds)), 2),
            "median_min_ms": round(float(min(meds)), 2),
            "median_max_ms": round(float(max(meds)), 2),
            "p95_ms": round(float(np.median(p95s)), 2),
        }
    thr = [g["throughput_frames_per_sec"] for g in valid]
    return {
        "frames_per_repeat": valid[0]["frames"],
        **agg_stages,
        "throughput_min_frames_per_sec": round(float(min(thr)), 1),
        "throughput_max_frames_per_sec": round(float(max(thr)), 1),
    }


def _aggregate_repeats(
    frames_bgr: list[np.ndarray],
    checkpoint_path: Path,
    device_name: str,
    repeats: int = 3,
    warmup_frames: int = 30,
) -> dict[str, Any]:
    runs = [
        _benchmark_single_repeat(frames_bgr, checkpoint_path, device_name, warmup_frames=warmup_frames)
        for _ in range(repeats)
    ]
    return {
        "classifier_device": runs[0]["classifier_device"],
        "detector_delegate": runs[0]["detector_delegate"],
        "frame_resolution": runs[0]["frame_resolution"],
        "repeats": repeats,
        "warmup_frames": warmup_frames,
        "total_frames_per_repeat": runs[0]["frames"],
        "with_hand": _aggregate_group([r["with_hand"] for r in runs]),
        "without_hand": _aggregate_group([r["without_hand"] for r in runs]),
        "per_repeat": runs,
    }


def _fmt_stage(s: dict[str, float]) -> str:
    return f"{s['median_ms']:.2f} ({s['median_min_ms']:.2f}–{s['median_max_ms']:.2f}) / {s['p95_ms']:.2f}"


def _md_group_row(
    source: str,
    row: dict[str, Any],
    group_label: str,
    g: dict[str, Any] | None,
    measured_at: str,
    env_s: str,
    empty_note: str = "не измерено",
) -> str:
    if g is None:
        return (
            f"| {source} ({row['frame_resolution']}) | {group_label} | `{row['classifier_device']}` | {row['detector_delegate']} | "
            f"0/{row['total_frames_per_repeat']} | {empty_note} | — | — | — | — | {measured_at} | {env_s} |"
        )
    thr_range = f"**{g['throughput_min_frames_per_sec']:.1f}–{g['throughput_max_frames_per_sec']:.1f}**"
    return (
        f"| {source} ({row['frame_resolution']}) | {group_label} | `{row['classifier_device']}` | {row['detector_delegate']} | "
        f"{g['frames_per_repeat']}/{row['total_frames_per_repeat']} | "
        f"{_fmt_stage(g['detector'])} | {_fmt_stage(g['crop'])} | "
        f"{_fmt_stage(g['classifier'])} | {_fmt_stage(g['total'])} | "
        f"{thr_range} | {measured_at} | {env_s} |"
    )


def render_benchmark_markdown(results: dict[str, Any]) -> str:
    """Render benchmark_live.md deterministically from benchmark_live.json payload."""
    cpu_brand = results.get("cpu_brand", results["platform"])
    plat = results["platform"]
    measured_at = results["measured_at_utc"]
    proto = results["protocol"]
    env_label = f"{cpu_brand} ({plat}); Python {results['python_version']}, PyTorch {results['torch_version']}, MediaPipe {results['mediapipe_version']}"
    md = [
        f"# Замеры пропускной способности конвейера ({cpu_brand}, {plat})",
        "",
        f"- **Протокол:** прогрев {proto['warmup_frames']} кадров (не входят в статистику), затем **{proto['repeats']} независимых повтора по {proto['frames_per_repeat']} кадров** без параллельных нагрузок; статистика разделена на кадры с найденной рукой (детектор + crop + классификатор) и без руки (только детектор).",
        f"- **Ограничение веб-камеры:** {results['camera_rate_note']}",
        f"- **Разрешение кропов test-фото:** {results['crop_resolution_note']}",
        f"- **Замер «кадры с камеры»:** {results['live_camera_capture_note']}",
        "- **Разделение групп:** серии «с рукой» и «без руки» замеряются независимо (по 200 кадров каждая), группировка выполняется по фактическому результату детектора на каждом кадре — кадры с рукой из серии «без руки» не смешиваются с группой «с рукой».",
        f"- **Детектор MediaPipe:** {results['detector_delegate_note']}",
        "",
        "Формат ячеек стадий: `медиана (min–max медиан по 3 повторам) / p95` в миллисекундах.",
        "",
        "| Источник | Группа кадров | Классификатор | Детектор (делегат) | Кадров | Детектор (мс) | Crop (мс) | Классификатор (мс) | Всего (мс) | Пропускная способность конвейера (кадров/с) | Дата замера | Платформа и версии |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for dev, row in results["test_frames_benchmark"].items():
        if row["with_hand"]:
            md.append(_md_group_row("test-фото", row, "с рукой", row["with_hand"], measured_at, env_label))
        if row["without_hand"]:
            md.append(_md_group_row("test-фото", row, "без руки", row["without_hand"], measured_at, env_label))
    if results["live_camera_benchmark"]:
        row = results["live_camera_benchmark"]
        md.append(_md_group_row(
            "кадры с камеры", row, "с рукой", row["with_hand"], measured_at, env_label,
            empty_note="рука не появлялась, не измерено",
        ))
        md.append(_md_group_row(
            "кадры с камеры", row, "без руки", row["without_hand"], measured_at, env_label,
            empty_note="кадры без руки не встречались",
        ))
        wh = row.get("with_hand")
        if wh is not None and wh["frames_per_repeat"] < 100:
            md.append("")
            md.append(
                f"> **Внимание:** в серии «кадры с камеры (с рукой)» детектор нашёл руку менее чем на половине кадров "
                f"({wh['frames_per_repeat']}/{row['total_frames_per_repeat']})."
            )
    return "\n".join(md) + "\n"


def run_live_benchmark(
    checkpoint_path: Path = MODELS_DIR / "fusion_final" / "best.pt",
    root: Path = PROCESSED_DATA_DIR,
    out_dir: Path = OUTPUTS_DIR / "week8",
    num_frames: int = 200,
    repeats: int = 3,
    warmup_frames: int = 30,
    with_camera: bool = True,
    preview: bool = True,
) -> dict[str, Any]:
    """Benchmark pipeline stages separately for frames with hand and without hand (3x200 frames)."""
    test_images = sorted((root / "test").rglob("*.png"))
    frames = [cv2.cvtColor(np.asarray(load_rgb(test_images[i % len(test_images)]), dtype=np.uint8), cv2.COLOR_RGB2BGR)
              for i in range(num_frames)]

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.insert(0, "mps")
    elif torch.cuda.is_available():
        devices.insert(0, "cuda")

    # Capture camera frames first (with optional interactive preview), then close camera & window before timing
    cam_wh_frames: list[np.ndarray] = []
    cam_nh_frames: list[np.ndarray] = []
    cam_res: str | None = None
    saved_samples: dict[str, str] = {}
    if with_camera:
        cam_wh_frames, cam_nh_frames, cam_res, saved_samples = _capture_camera_frames(
            num_frames=num_frames, preview=preview, bench_frames_dir=out_dir / "bench_frames"
        )

    measured_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    torch_ver = str(torch.__version__)
    mp_ver = str(getattr(mp, "__version__", "unknown"))
    plat = f"{platform.system()} {platform.machine()}"
    cpu_brand = _detect_cpu_brand()

    results: dict[str, Any] = {
        "measured_at_utc": measured_at,
        "platform": plat,
        "cpu_brand": cpu_brand,
        "python_version": py_ver,
        "torch_version": torch_ver,
        "mediapipe_version": mp_ver,
        "checkpoint": str(checkpoint_path.as_posix()),
        "protocol": {
            "warmup_frames": warmup_frames,
            "repeats": repeats,
            "frames_per_repeat": num_frames,
            "live_camera_includes_capture_wait": False,
            "interactive_preview_used": bool(with_camera and preview and _has_display()),
        },
        "camera_rate_note": (
            "Фактическая частота захвата веб-камеры обычно ограничена ~30 кадр/с; таблица показывает "
            "пропускную способность программного конвейера (кадров/с) раздельно для кадров с рукой и без руки."
        ),
        "crop_resolution_note": (
            "Строка «test-фото» измеряется на заранее обрезанных кропах 256×256 (детектор работает быстрее, "
            "чем на полном кадре веб-камеры 640×480 и выше), поэтому её нельзя считать оценкой скорости живой камеры."
        ),
        "live_camera_capture_note": (
            "Для строк «кадры с камеры» 200 кадров предварительно считываются с веб-камеры в память, поэтому "
            "замер НЕ включает ожидание нового кадра от камеры — это чистая скорость обработки."
        ),
        "detector_delegate_note": (
            "На macOS детектор MediaPipe всегда работает на GPU/Metal, поэтому строка с устройством классификатора "
            "`cpu` отражает перевод на CPU только классификатора, а не всего конвейера."
        ),
        "bench_frames": saved_samples,
        "test_frames_benchmark": {},
        "live_camera_benchmark": None,
    }
    for dev in devices:
        results["test_frames_benchmark"][dev] = _aggregate_repeats(
            frames, checkpoint_path, dev, repeats=repeats, warmup_frames=warmup_frames
        )

    # Silent in-memory benchmarking of captured camera frames (no imshow, no camera I/O)
    cam_dev = devices[0]
    if len(cam_wh_frames) >= 20 or len(cam_nh_frames) >= 20:
        if cam_wh_frames and cam_nh_frames:
            res_wh = _aggregate_repeats(cam_wh_frames, checkpoint_path, cam_dev, repeats=repeats, warmup_frames=warmup_frames)
            res_nh = _aggregate_repeats(cam_nh_frames, checkpoint_path, cam_dev, repeats=repeats, warmup_frames=warmup_frames)
            wh_group = res_wh["with_hand"]
            nh_group = res_nh["without_hand"]
            results["live_camera_benchmark"] = {
                "classifier_device": res_wh["classifier_device"],
                "detector_delegate": res_wh["detector_delegate"],
                "frame_resolution": cam_res or res_wh["frame_resolution"],
                "repeats": repeats,
                "warmup_frames": warmup_frames,
                "total_frames_per_repeat": num_frames,
                "with_hand": wh_group,
                "without_hand": nh_group,
                "low_hand_coverage_warning": bool(wh_group is not None and wh_group["frames_per_repeat"] < 100),
                "per_repeat_with_hand_series": res_wh["per_repeat"],
                "per_repeat_without_hand_series": res_nh["per_repeat"],
            }
        else:
            single_frames = cam_wh_frames if len(cam_wh_frames) >= 20 else cam_nh_frames
            res_single = _aggregate_repeats(single_frames, checkpoint_path, cam_dev, repeats=repeats, warmup_frames=warmup_frames)
            wh_group = res_single["with_hand"]
            res_single["low_hand_coverage_warning"] = bool(wh_group is not None and wh_group["frames_per_repeat"] < 100)
            results["live_camera_benchmark"] = res_single

    _write_text_atomic(out_dir / "benchmark_live.json", json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write_text_atomic(out_dir / "benchmark_live.md", render_benchmark_markdown(results))
    return results
