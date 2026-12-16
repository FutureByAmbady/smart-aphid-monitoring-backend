"""OpenCV candidate-guided YOLO and classical-only detection helpers."""
from __future__ import annotations

import os
import sys
import time
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from image_preprocessing import crop_yellow_sheet
from insect_crop_classifier import (
    crop_classifier_enabled,
    extract_candidate_crop_and_features,
    score_candidate_crops,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DETECTOR_DIRECTORY = _PROJECT_ROOT / "aphid_pixel_yellow_detector_v2"
_CROP_CONTEXT_SCALE = 3.0
_MIN_CROP_SIDE = 96
_MAX_CROP_SIDE = 768
_YOLO_CROP_SIDE = 640
_CROP_BATCH_SIZE = 16
_CROSS_CROP_NMS_IOU = 0.3
_CLASSICAL_CONFIG: dict[str, Any] = {
    "median_blur_kernel": 51,
    "difference_threshold": 24,
    "min_peak_difference": 42,
    "left_margin": 0.01,
    "right_margin": 0.01,
    "top_margin": 0.028,
    "bottom_margin": 0.015,
    "candidate_close_kernel": 5,
    "candidate_dilate_kernel": 11,
    "connected_component_connectivity": 8,
    "minimum_area_px": 18,
    "debris_right_fraction": 0.968,
    "large_area_px": 400,
    "large_min_width": 32,
    "large_min_height": 30,
    "debris_aspect_ratio": 3.8,
    "debris_min_width": 28,
    "crease_min_width": 50,
    "crease_aspect_ratio": 2.0,
    "crease_max_fill": 0.28,
    "small_area_px": 40,
    "crop_classifier_threshold": 0.30,
    "draw_tiny": False,
    "large_color": (0, 0, 255),
    "small_color": (255, 120, 0),
    "tiny_color": (255, 0, 255),
    "large_padding": 18,
    "other_padding": 10,
    "large_box_thickness": 3,
    "other_box_thickness": 2,
    "large_font_scale": 0.8,
    "other_font_scale": 0.6,
    "font_thickness": 2,
    "font_face": cv2.FONT_HERSHEY_SIMPLEX,
    "line_type": cv2.LINE_AA,
}
_LOGGER = logging.getLogger(__name__)


def opencv_candidate_detection_enabled() -> bool:
    """Keep the geometry-calibrated pass opt-in until field results are reviewed."""
    return os.getenv("OPENCV_CANDIDATE_DETECTION", "false").strip().lower() == "true"


def _load_detector_modules() -> tuple[Any, Any]:
    if not _DETECTOR_DIRECTORY.is_dir():
        raise FileNotFoundError(
            f"OpenCV detector project is missing: {_DETECTOR_DIRECTORY}"
        )
    project_root = str(_PROJECT_ROOT)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        from aphid_pixel_yellow_detector_v2 import classifier_v1, run_simple_detector
    except ImportError as exc:
        raise RuntimeError("Could not import the existing OpenCV candidate detector") from exc
    return run_simple_detector, classifier_v1


def _validate_camera_geometry(image: np.ndarray, detector: Any) -> None:
    height, width = image.shape[:2]
    reference_ratio = detector.REFERENCE_WIDTH / detector.REFERENCE_HEIGHT
    if abs(width / height - reference_ratio) > 0.02:
        raise ValueError(
            f"Image aspect ratio {width / height:.4f} does not match the "
            "calibrated sticky-sheet camera"
        )


def _yellow_sheet_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(
        hsv,
        np.array([15, 120, 50], dtype=np.uint8),
        np.array([45, 255, 255], dtype=np.uint8),
    )


def _trim_sheet_side_background(sheet: np.ndarray) -> np.ndarray:
    yellow = _yellow_sheet_mask(sheet)
    height, width = yellow.shape
    if height < 2 or width < 2:
        raise ValueError("Sticky-sheet crop is too small to detect its boundaries")
    middle = yellow[int(height * 0.1):int(height * 0.9)]
    column_support = np.mean(middle > 0, axis=0)
    yellow_columns = np.flatnonzero(column_support >= 0.9)
    if yellow_columns.size == 0:
        raise ValueError("Could not isolate yellow-sheet side boundaries")

    edge_pad = max(8, int(width * 0.015))
    left = min(width - 1, int(yellow_columns[0]) + edge_pad)
    right = max(left + 1, int(yellow_columns[-1]) + 1 - edge_pad)
    max_trim = int(width * 0.05) + edge_pad
    if (
        left > max_trim
        or width - right > max_trim
        or right - left < width * 0.8
    ):
        raise ValueError("Yellow-sheet side boundaries are outside calibrated limits")
    return sheet[:, left:right].copy()


def _validate_sheet_crop(sheet: np.ndarray) -> None:
    yellow = _yellow_sheet_mask(sheet)
    coverage = cv2.countNonZero(yellow) / float(sheet.shape[0] * sheet.shape[1])
    if coverage < 0.45:
        raise ValueError(
            f"Calibrated crop has insufficient yellow-sheet coverage: {coverage:.3f}"
        )


def _make_context_crop(
    sheet: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int], float, float]:
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    target_side = min(
        _MAX_CROP_SIDE,
        max(_MIN_CROP_SIDE, int(np.ceil(max(box_width, box_height) * _CROP_CONTEXT_SCALE))),
    )
    pad_x = max(0, (target_side - box_width) // 2)
    pad_y = max(0, (target_side - box_height) // 2)
    left, top = max(0, x1 - pad_x), max(0, y1 - pad_y)
    right = min(sheet.shape[1], x2 + pad_x)
    bottom = min(sheet.shape[0], y2 + pad_y)
    if right <= left or bottom <= top:
        raise ValueError(f"Invalid candidate crop bounds: {box}")

    raw_crop = sheet[top:bottom, left:right].copy()
    scale = _YOLO_CROP_SIDE / max(raw_crop.shape[:2])
    if abs(scale - 1.0) > 1e-6:
        resized = cv2.resize(
            raw_crop,
            (
                max(1, round(raw_crop.shape[1] * scale)),
                max(1, round(raw_crop.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )
    else:
        resized = raw_crop
    return (
        resized,
        (left, top, right, bottom),
        resized.shape[1] / raw_crop.shape[1],
        resized.shape[0] / raw_crop.shape[0],
    )


def _prediction_detections(result: Any) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    detections = []
    for box in boxes:
        detections.append({
            "xyxy": [float(value) for value in box.xyxy[0].tolist()],
            "confidence": float(box.conf.item()),
            "class_id": int(box.cls.item()),
        })
    return detections


def _box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(1e-12, left_area + right_area - intersection)


def _map_crop_box_to_sheet(
    box: list[float],
    crop_bounds: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    sheet_shape: tuple[int, ...],
) -> list[float]:
    if scale_x <= 0.0 or scale_y <= 0.0:
        raise ValueError("Crop resize scales must be positive")
    left, top, _, _ = crop_bounds
    x1, y1, x2, y2 = box
    mapped = [
        left + x1 / scale_x,
        top + y1 / scale_y,
        left + x2 / scale_x,
        top + y2 / scale_y,
    ]
    mapped[0] = max(0.0, min(float(sheet_shape[1]), mapped[0]))
    mapped[2] = max(0.0, min(float(sheet_shape[1]), mapped[2]))
    mapped[1] = max(0.0, min(float(sheet_shape[0]), mapped[1]))
    mapped[3] = max(0.0, min(float(sheet_shape[0]), mapped[3]))
    return mapped


def _merge_candidate_detections(
    sheet_detections: list[dict[str, Any]],
    crop_detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep sheet-level YOLO detections and discard cross-crop duplicates."""
    additions: list[dict[str, Any]] = []
    for detection in sorted(
        crop_detections,
        key=lambda item: float(item["confidence"]),
        reverse=True,
    ):
        prior_detections = sheet_detections + additions
        if any(
            detection["class_id"] == prior["class_id"]
            and _box_iou(detection["xyxy"], prior["xyxy"]) >= _CROSS_CROP_NMS_IOU
            for prior in prior_detections
        ):
            continue
        additions.append(detection)
    return sheet_detections + additions, additions


def _draw_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    names: Any,
    color: tuple[int, int, int],
) -> None:
    for detection in detections:
        x1, y1, x2, y2 = [
            int(round(value))
            for value in detection["xyxy"]
        ]
        x1 = max(0, min(image.shape[1] - 1, x1))
        y1 = max(0, min(image.shape[0] - 1, y1))
        x2 = max(0, min(image.shape[1] - 1, x2))
        y2 = max(0, min(image.shape[0] - 1, y2))
        class_id = detection["class_id"]
        name = names.get(class_id, str(class_id)) if hasattr(names, "get") else names[class_id]
        label = f"{name} {detection['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        cv2.putText(
            image,
            label,
            (x1, max(22, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )


def detect_candidates(
    img: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Find dark connected components, measuring area on the undilated mask."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, cfg["median_blur_kernel"])
    difference = cv2.subtract(background, gray)
    mask = cv2.threshold(
        difference,
        cfg["difference_threshold"],
        255,
        cv2.THRESH_BINARY,
    )[1]

    height, width = mask.shape
    left = int(width * cfg["left_margin"])
    right = int(width * cfg.get("right_margin", 0.0))
    top = int(height * cfg["top_margin"])
    bottom = int(height * cfg["bottom_margin"])
    mask[:, :left] = 0
    if right:
        mask[:, width - right:] = 0
    mask[:top, :] = 0
    if bottom:
        mask[height - bottom:, :] = 0

    close_kernel = np.ones(
        (cfg["candidate_close_kernel"], cfg["candidate_close_kernel"]),
        dtype=np.uint8,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    dilation_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (cfg["candidate_dilate_kernel"], cfg["candidate_dilate_kernel"]),
    )
    merged = cv2.dilate(mask, dilation_kernel, iterations=1)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        merged,
        connectivity=cfg["connected_component_connectivity"],
    )

    min_peak_diff = cfg.get("min_peak_difference", 0)
    detections: list[dict[str, Any]] = []
    for label in range(1, component_count):
        bx, by, box_width, box_height, _ = stats[label]
        component_labels = labels[by:by + box_height, bx:bx + box_width]
        original_mask = mask[by:by + box_height, bx:bx + box_width]
        selected = (component_labels == label) & (original_mask > 0)
        ys, xs = np.nonzero(selected)
        area = int(xs.size)
        if area < cfg["minimum_area_px"]:
            continue
        if min_peak_diff > 0:
            peak_diff = int(difference[by:by + box_height, bx:bx + box_width][selected].max())
            if peak_diff < min_peak_diff:
                continue
        x0, x1 = int(bx + xs.min()), int(bx + xs.max())
        y0, y1 = int(by + ys.min()), int(by + ys.max())
        detections.append({
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "width": x1 - x0 + 1,
            "height": y1 - y0 + 1,
            "area_px": area,
        })
    return detections, mask


def classify(
    dets: list[dict[str, Any]],
    cfg: dict[str, Any],
    Wc: int,
) -> list[dict[str, Any]]:
    """Apply the tested ordered pixel-size/debris rules; categories are not species."""
    for detection in dets:
        x0 = detection["x0"]
        width = detection["width"]
        height = detection["height"]
        area = detection["area_px"]
        max_dim = max(width, height)
        min_dim = max(1, min(width, height))
        aspect_ratio = max_dim / min_dim
        fill_ratio = area / float(max(1, width * height))

        if x0 > cfg["debris_right_fraction"] * Wc:
            category = "debris"
        elif (
            aspect_ratio > cfg["debris_aspect_ratio"]
            and max_dim > cfg["debris_min_width"]
        ):
            category = "debris"
        elif (
            width > cfg.get("crease_min_width", 50)
            and (width / max(height, 1)) >= cfg.get("crease_aspect_ratio", 2.0)
            and fill_ratio < cfg.get("crease_max_fill", 0.28)
        ):
            category = "debris"
        elif area >= cfg["large_area_px"] or (
            width >= cfg["large_min_width"] and height >= cfg["large_min_height"]
        ):
            category = "large"
        elif area >= cfg["small_area_px"]:
            category = "small"
        else:
            category = "tiny"
        detection["category"] = category
        detection["id"] = ""
    return sorted(dets, key=lambda detection: (detection["y0"], detection["x0"]))


def _draw_classical_legend(image: np.ndarray, cfg: dict[str, Any]) -> None:
    x0, y0 = 8, 8
    draw_tiny = bool(cfg.get("draw_tiny", False))
    rows = [
        (cfg["small_color"], "Aphid / small (counted)"),
        (cfg["large_color"], "Large insect (ignored)"),
    ]
    if draw_tiny:
        rows.append((cfg["tiny_color"], "Tiny / unverified"))
    legend_h = 18 + 25 * len(rows)
    width, height = min(265, image.shape[1] - x0 - 1), min(legend_h, image.shape[0] - y0 - 1)
    if width <= 0 or height <= 0:
        return
    cv2.rectangle(image, (x0, y0), (x0 + width, y0 + height), (255, 255, 255), -1)
    for index, (color, label) in enumerate(rows):
        y = y0 + 22 + index * 25
        cv2.rectangle(image, (x0 + 8, y - 10), (x0 + 25, y + 3), color, -1)
        cv2.putText(
            image,
            label,
            (x0 + 34, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def draw(
    img: np.ndarray,
    dets: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Draw numbered blue aphid boxes and uncounted red large-insect boxes (skipping debris/tiny)."""
    annotated = img.copy()
    _draw_classical_legend(annotated, cfg)
    height, width = img.shape[:2]
    draw_tiny = bool(cfg.get("draw_tiny", False))
    next_id = 1
    for detection in dets:
        category = detection["category"]
        if category == "debris" or (category == "tiny" and not draw_tiny):
            detection["id"] = ""
            continue
        large = category == "large"
        if large:
            detection["id"] = ""
            label_text = "Large (ignored)"
        else:
            detection["id"] = next_id
            label_text = str(next_id)
            next_id += 1
        padding = cfg["large_padding"] if large else cfg["other_padding"]
        box_x0 = max(0, detection["x0"] - padding)
        box_y0 = max(0, detection["y0"] - padding)
        box_x1 = min(width - 1, detection["x1"] + padding)
        box_y1 = min(height - 1, detection["y1"] + padding)
        color = cfg[f"{category}_color"]
        cv2.rectangle(
            annotated,
            (box_x0, box_y0),
            (box_x1, box_y1),
            color,
            cfg["large_box_thickness"] if large else cfg["other_box_thickness"],
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label_text,
            (box_x0, max(box_y0 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if large else cfg["other_font_scale"],
            color,
            cfg["font_thickness"],
            cv2.LINE_AA,
        )
    return annotated


def normalize_sheet_illumination(
    sheet_bgr: np.ndarray,
    target_bg_gray: float = 175.0,
) -> np.ndarray:
    """Smoothly flat-field uneven/dim sticky-sheet lighting toward canonical brightness."""
    gray = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = cv2.medianBlur(
        gray.astype(np.uint8),
        _CLASSICAL_CONFIG["median_blur_kernel"],
    ).astype(np.float32)
    # Smoothly ramp gain from 1.0 in very dark border regions (<=40) to avoid creating step edges.
    weight = np.clip((bg_gray - 40.0) / 30.0, 0.0, 1.0)
    raw_gain = np.clip(target_bg_gray / np.maximum(bg_gray, 40.0), 0.75, 2.4)
    gain = 1.0 + weight * (raw_gain - 1.0)
    return np.clip(sheet_bgr.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)


def run_classical_opencv_detection(
    input_path: str | Path,
    output_path: str | Path,
    started_at: float | None = None,
) -> dict[str, int | float]:
    """Run the tested classical detector without importing or calling YOLO."""
    started = time.time() if started_at is None else started_at
    source = Path(input_path)
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read input image for OpenCV detection: {source}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image channel layout: {source}")

    sheet = crop_yellow_sheet(image)
    raw_gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    raw_bg = cv2.medianBlur(raw_gray, _CLASSICAL_CONFIG["median_blur_kernel"])
    raw_diff = cv2.subtract(raw_bg, raw_gray)

    normalized_sheet = normalize_sheet_illumination(sheet)
    detections, mask = detect_candidates(normalized_sheet, _CLASSICAL_CONFIG)
    detections = classify(detections, _CLASSICAL_CONFIG, normalized_sheet.shape[1])

    for det in detections:
        if det["category"] in ("large", "small"):
            raw_peak = int(raw_diff[det["y0"] : det["y1"] + 1, det["x0"] : det["x1"] + 1].max())
            det["raw_peak_diff"] = raw_peak
            if raw_peak < 14:
                det["category"] = "debris"

    avg_confidence = 0.0
    if crop_classifier_enabled():
        confirmed = [
            d for d in detections
            if d["category"] in ("large", "small")
            or (d["category"] == "tiny" and d["area_px"] >= 30)
        ]
        if confirmed:
            gray = cv2.cvtColor(normalized_sheet, cv2.COLOR_BGR2GRAY)
            bg = cv2.medianBlur(gray, _CLASSICAL_CONFIG["median_blur_kernel"])
            diff_map = cv2.subtract(bg, gray)
            probs = score_candidate_crops(normalized_sheet, diff_map, mask, confirmed)
            if probs is not None:
                thresh = float(_CLASSICAL_CONFIG.get("crop_classifier_threshold", 0.30))
                kept_probs = []
                for det, prob in zip(confirmed, probs):
                    det["insect_probability"] = round(prob, 3)
                    if det["category"] == "tiny":
                        if prob >= 0.85:
                            det["category"] = "small"
                            kept_probs.append(prob)
                        continue
                    raw_peak = det.get("raw_peak_diff", 0)
                    norm_peak = int(diff_map[det["y0"] : det["y1"] + 1, det["x0"] : det["x1"] + 1].max())
                    strong_compact = False
                    if prob < thresh and (raw_peak >= 46 or norm_peak >= 56):
                        _, geo = extract_candidate_crop_and_features(normalized_sheet, diff_map, mask, det)
                        if det["category"] == "small":
                            strong_compact = (
                                (geo[1] >= 0.45 and geo[2] >= 0.70 and geo[5] >= 0.14)
                                or (norm_peak >= 56 and raw_peak >= 35 and geo[1] >= 0.45 and geo[3] >= 0.22)
                            )
                        elif det["category"] == "large" and raw_peak >= 55:
                            strong_compact = (geo[1] >= 0.35 and geo[5] >= 0.20)
                    if prob < thresh and not strong_compact:
                        det["category"] = "debris"
                    elif det["category"] == "small":
                        kept_probs.append(max(prob, thresh) if strong_compact else prob)
                avg_confidence = sum(kept_probs) / len(kept_probs) if kept_probs else 0.0

    annotated = draw(sheet, detections, _CLASSICAL_CONFIG)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), annotated):
        raise OSError(f"Could not write result image: {destination}")

    counts = {
        category: sum(item["category"] == category for item in detections)
        for category in ("large", "small", "tiny", "debris")
    }
    return {
        "count": counts["small"],
        "confidence": round(avg_confidence, 3),
        "processing_time_ms": round((time.time() - started) * 1000, 2),
        "large_count": counts["large"],
        "small_count": counts["small"],
        "unverified_candidate_count": counts["tiny"],
        "debris_count": counts["debris"],
    }


def run_opencv_candidate_detection(
    input_path: str | Path,
    output_path: str | Path,
    model: Any,
    confidence: float,
    started_at: float | None = None,
) -> dict[str, int | float]:
    """Run detection on the sheet only and save an annotated sheet crop."""
    started = time.time() if started_at is None else started_at
    detector, classifier = _load_detector_modules()
    source = Path(input_path)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read input image for OpenCV detection: {source}")

    sheet = detector.crop_sticky_sheet(image)
    if sheet is None or sheet.size == 0:
        raise ValueError("OpenCV sticky-sheet crop is empty")
    _validate_camera_geometry(image, detector)
    sheet = _trim_sheet_side_background(sheet)
    _validate_sheet_crop(sheet)
    candidates = detector.find_candidates(sheet, classifier, source.name)

    full_results = model.predict(
        source=sheet,
        conf=confidence,
        save=False,
        verbose=False,
    )
    if len(full_results) != 1:
        raise RuntimeError(
            f"YOLO returned {len(full_results)} results for the sticky-sheet crop"
        )
    sheet_detections = _prediction_detections(full_results[0])

    crop_detections: list[dict[str, Any]] = []
    for start in range(0, len(candidates), _CROP_BATCH_SIZE):
        candidate_batch = candidates[start:start + _CROP_BATCH_SIZE]
        crop_specs = []
        crop_images = []
        for candidate in candidate_batch:
            crop, bounds, scale_x, scale_y = _make_context_crop(sheet, candidate)
            crop_images.append(crop)
            crop_specs.append((bounds, scale_x, scale_y))
        if not crop_images:
            continue

        crop_results = model.predict(
            source=crop_images,
            imgsz=_YOLO_CROP_SIDE,
            conf=confidence,
            batch=len(crop_images),
            save=False,
            verbose=False,
        )
        if len(crop_results) != len(crop_images):
            raise RuntimeError(
                f"YOLO returned {len(crop_results)} results for "
                f"{len(crop_images)} candidate crops"
            )

        for (bounds, scale_x, scale_y), result in zip(crop_specs, crop_results):
            for detection in _prediction_detections(result):
                mapped = _map_crop_box_to_sheet(
                    detection["xyxy"],
                    bounds,
                    scale_x,
                    scale_y,
                    sheet.shape,
                )
                if mapped[2] > mapped[0] and mapped[3] > mapped[1]:
                    crop_detections.append({
                        "xyxy": mapped,
                        "confidence": detection["confidence"],
                        "class_id": detection["class_id"],
                    })

    final_detections, additions = _merge_candidate_detections(
        sheet_detections,
        crop_detections,
    )
    annotated = sheet.copy()
    names = getattr(model, "names", {})
    _draw_detections(annotated, sheet_detections, names, (0, 220, 0))
    _draw_detections(annotated, additions, names, (255, 0, 255))

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), annotated):
        raise OSError(f"Could not write result image: {destination}")

    confidences = [detection["confidence"] for detection in final_detections]
    detection = {
        "count": len(final_detections),
        "confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
        "processing_time_ms": round((time.time() - started) * 1000, 2),
    }
    print(
        "OpenCV candidates:",
        len(candidates),
        "| YOLO sheet detections:",
        len(sheet_detections),
        "| unique crop detections:",
        len(additions),
    )
    return detection
