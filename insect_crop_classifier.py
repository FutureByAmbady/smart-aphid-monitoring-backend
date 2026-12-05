"""Lightweight crop classifier (`insect` vs `not_insect`) for OpenCV candidates.

Supports ONNX Runtime (`insect_crop_classifier.onnx`, no PyTorch needed for cloud
deployments) as well as PyTorch (`insect_crop_classifier.pt`) for training/local use.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional when PyTorch runtime is used
    ort = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - intentionally omitted in lean cloud images
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "insect_crop_classifier.pt"
DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "insect_crop_classifier.onnx"
CROP_SIZE = 64
NUM_GEO_FEATURES = 7

_cached_pt_model: tuple[Path, Any] | None = None
_cached_onnx_session: tuple[Path, Any] | None = None


if nn is not None:

    class TinyInsectCropNet(nn.Module):
        """Compact CNN + geometric/contrast feature fusion for 64x64 insect candidate crops."""

        def __init__(self, num_geo_features: int = NUM_GEO_FEATURES) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 32x32
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 16x16
                nn.Conv2d(32, 48, kernel_size=3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 8x8
                nn.Conv2d(48, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Sequential(
                nn.Linear(64 + num_geo_features, 32),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(32, 1),
            )

        def forward(self, img_tensor: torch.Tensor, geo_tensor: torch.Tensor) -> torch.Tensor:
            vis = self.features(img_tensor).flatten(1)
            combined = torch.cat([vis, geo_tensor], dim=1)
            return self.head(combined).squeeze(1)

else:

    class TinyInsectCropNet:  # pragma: no cover - PyTorch not installed in cloud image
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required to instantiate TinyInsectCropNet directly.")


def extract_candidate_crop_and_features(
    sheet_bgr: np.ndarray,
    difference_map: np.ndarray,
    mask: np.ndarray,
    detection: dict[str, Any],
    crop_size: int = CROP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract a normalized 64x64 BGR crop centered on a candidate plus 7 invariant features:
    [aspect_ratio, fill_ratio, solidity, peak_diff_norm, b_star_drop_norm, edge_grad_norm, edge_density].
    """
    sh, sw = sheet_bgr.shape[:2]
    x0, y0, x1, y1 = detection["x0"], detection["y0"], detection["x1"], detection["y1"]
    w, h, area = detection["width"], detection["height"], detection["area_px"]

    pad = max(6, int(round(max(w, h) * 0.55)))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(sw, x1 + pad + 1)
    cy1 = min(sh, y1 + pad + 1)

    patch = sheet_bgr[cy0:cy1, cx0:cx1]
    interp = cv2.INTER_AREA if max(patch.shape[:2]) > crop_size else cv2.INTER_CUBIC
    resized = cv2.resize(patch, (crop_size, crop_size), interpolation=interp)

    # Geometric & colour features (scale-invariant so 1-2 mm Pi aphids match dataset aphids)
    ar = min(8.0, float(max(w, h)) / float(max(1, min(w, h)))) / 8.0
    fill = float(area) / float(max(1, w * h))

    sub_mask = (mask[y0 : y1 + 1, x0 : x1 + 1] > 0).astype(np.uint8)
    contours, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 1.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(largest))
        if hull_area > 0:
            solidity = float(np.clip(cv2.contourArea(largest) / hull_area, 0.0, 1.0))

    diff_patch = difference_map[y0 : y1 + 1, x0 : x1 + 1]
    sel = sub_mask > 0
    peak_diff = float(diff_patch[sel].max()) / 255.0 if np.any(sel) else 0.0

    # Colour contrast in Lab b* (drop in yellowness compared to surrounding patch)
    lab_patch = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_center = float(np.percentile(lab_patch[20:44, 20:44, 2], 15))
    b_outer = float(np.median(lab_patch[:, :, 2]))
    b_drop = float(np.clip((b_outer - b_center) / 60.0, -0.5, 1.5))

    # Local edge strength & edge density in the 64x64 patch
    gray_patch = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_patch, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray_patch, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad_mag = np.sqrt(gx * gx + gy * gy)
    edge_grad = float(np.clip(np.percentile(grad_mag, 95) / 50.0, 0.0, 2.0))
    edge_density = float(np.mean(grad_mag > 10.0))

    geo = np.array(
        [ar, fill, solidity, peak_diff, b_drop, edge_grad, edge_density],
        dtype=np.float32,
    )
    return resized, geo


def _load_onnx_session(onnx_path: Path = DEFAULT_ONNX_PATH) -> Any | None:
    global _cached_onnx_session
    if ort is None or not onnx_path.is_file():
        return None
    if _cached_onnx_session is not None and _cached_onnx_session[0] == onnx_path:
        return _cached_onnx_session[1]
    try:
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        _cached_onnx_session = (onnx_path, session)
        return session
    except Exception:
        _LOGGER.warning("Failed to load ONNX crop classifier from %s", onnx_path, exc_info=True)
        return None


def _load_crop_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any | None:
    global _cached_pt_model
    if torch is None or not model_path.is_file():
        return None
    if _cached_pt_model is not None and _cached_pt_model[0] == model_path:
        return _cached_pt_model[1]
    try:
        state = torch.load(str(model_path), map_location="cpu", weights_only=True)
        model = TinyInsectCropNet()
        model.load_state_dict(state["model_state"])
        model.eval()
        _cached_pt_model = (model_path, model)
        return model
    except Exception:
        _LOGGER.warning("Failed to load PyTorch crop classifier from %s", model_path, exc_info=True)
        return None


def crop_classifier_enabled() -> bool:
    flag = os.getenv("OPENCV_CROP_CLASSIFIER", "auto").strip().lower()
    if flag in {"false", "0", "off", "no"}:
        return False
    if flag in {"true", "1", "on", "yes"}:
        return True
    return (ort is not None and DEFAULT_ONNX_PATH.is_file()) or (
        torch is not None and DEFAULT_MODEL_PATH.is_file()
    )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def score_candidate_crops(
    sheet_bgr: np.ndarray,
    difference_map: np.ndarray,
    mask: np.ndarray,
    detections: list[dict[str, Any]],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[float] | None:
    """Return insect probabilities [0..1] for each candidate, or None if classifier unavailable."""
    if not detections:
        return None

    img_batch = []
    geo_batch = []
    for det in detections:
        crop, geo = extract_candidate_crop_and_features(
            sheet_bgr, difference_map, mask, det
        )
        # BGR uint8 -> CHW float32 in [-1, 1]
        tensor_img = (crop.astype(np.float32) / 127.5) - 1.0
        img_batch.append(np.transpose(tensor_img, (2, 0, 1)))
        geo_batch.append(geo)

    imgs_np = np.stack(img_batch, axis=0).astype(np.float32)
    geos_np = np.stack(geo_batch, axis=0).astype(np.float32)

    onnx_target = model_path if model_path.suffix.lower() == ".onnx" else model_path.with_suffix(".onnx")
    if model_path == DEFAULT_MODEL_PATH and DEFAULT_ONNX_PATH.is_file():
        onnx_target = DEFAULT_ONNX_PATH

    if model_path.suffix.lower() == ".onnx" or torch is None or model_path == DEFAULT_MODEL_PATH:
        session = _load_onnx_session(onnx_target)
        if session is not None:
            logits = session.run(["logits"], {"image": imgs_np, "features": geos_np})[0]
            return [float(p) for p in _sigmoid(logits).tolist()]
        if model_path.suffix.lower() == ".onnx":
            return None

    model = _load_crop_model(model_path)
    if model is None:
        return None

    with torch.no_grad():
        logits = model(torch.from_numpy(imgs_np), torch.from_numpy(geos_np))
        probs = torch.sigmoid(logits).cpu().numpy().tolist()
    return [float(p) for p in probs]
