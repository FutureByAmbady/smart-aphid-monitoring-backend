"""Optional sticky-sheet preprocessing; no model, network, or startup side effects.

Annotations must be drawn on the selected inference image, not the original.
No yellow region or any preprocessing failure returns the original path.
"""
import logging
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


def preprocessing_enabled():
    """Explicit opt-in only. Read after app.py loads its environment."""
    return os.getenv("YELLOW_SHEET_PREPROCESSING", "false").strip().lower() == "true"


def validate_image(image):
    if (image is None or image.ndim != 3 or image.shape[2] != 3
            or min(image.shape[:2]) < 2 or image.dtype != np.uint8):
        raise ValueError("Image must decode to a nonempty uint8 BGR image")
    return image


def order_points(points):
    points = np.array(points, dtype="float32")
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite corners")
    result = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    result[0] = points[np.argmin(sums)]
    result[2] = points[np.argmax(sums)]
    result[1] = points[np.argmin(diffs)]
    result[3] = points[np.argmax(diffs)]
    # Symmetric/diamond shapes can select the same point twice.
    if len(np.unique(result, axis=0)) != 4:
        raise ValueError("Ambiguous corner ordering")
    return result


def _dominant_band(values, fraction):
    """Select the longest supported band, not disconnected yellow hardware.

    A short 3% gap close tolerates narrow reflections. Larger missing bands are
    intentionally not bridged. None signals insufficient colour evidence.
    """
    if values.size == 0 or float(values.max()) < 0.1:
        return None
    supported = (values >= max(0.1, float(values.max()) * fraction))
    width = max(1, int(values.size * 0.03)) | 1
    joined = cv2.morphologyEx(supported.astype(np.uint8)[None, :],
                             cv2.MORPH_CLOSE, np.ones((1, width), np.uint8))
    edges = np.diff(np.r_[False, joined.ravel() > 0, False].astype(np.int8))
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    return max(runs, key=lambda pair: pair[1] - pair[0]) if runs else None


def _fit_trapezoid_corners(support, x1, x2, y1, y2, width, height, sw, sh):
    """Fit slanted left/right yellow edges across rows when approxPolyDP has >4 vertices."""
    span_y = y2 - y1
    span_x = x2 - x1
    if span_y < 20 or span_x < 20:
        return None
    pad_y = max(1, int(span_y * 0.08))
    ys_fit, lx_fit, rx_fit = [], [], []
    for y in range(y1 + pad_y, y2 - pad_y):
        xs = np.flatnonzero(support[y, x1:x2])
        if xs.size >= span_x * 0.5:
            ys_fit.append(y)
            lx_fit.append(x1 + int(xs[0]))
            rx_fit.append(x1 + int(xs[-1]))
    if len(ys_fit) < 10:
        return None
    ys_arr = np.array(ys_fit, dtype=np.float32)
    l_slope, l_int = np.polyfit(ys_arr, np.array(lx_fit, dtype=np.float32), 1)
    r_slope, r_int = np.polyfit(ys_arr, np.array(rx_fit, dtype=np.float32), 1)
    # Only perspective-warp when side edges are genuinely slanted (trapezoidal).
    if abs(l_slope) < 0.015 and abs(r_slope) < 0.015:
        return None
    inset_x = span_x * 0.012
    tl = [l_slope * y1 + l_int + inset_x, float(y1)]
    bl = [l_slope * y2 + l_int + inset_x, float(y2)]
    tr = [r_slope * y1 + r_int - inset_x, float(y1)]
    br = [r_slope * y2 + r_int - inset_x, float(y2)]
    if min(tr[0] - tl[0], br[0] - bl[0]) < span_x * 0.5:
        return None
    corners = np.array([tl, tr, br, bl], dtype=np.float32)
    if np.any(corners[:, 0] < -sw * 0.05) or np.any(corners[:, 0] > sw * 1.05):
        return None
    corners *= np.array([width / sw, height / sh], dtype=np.float32)
    return corners


def _warp_sheet_corners(image, corners):
    """Warp four ordered sheet corners into an axis-aligned BGR sheet image."""
    tl, tr, br, bl = corners
    out_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    out_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    height, width = image.shape[:2]
    if out_w <= 1 or out_h <= 1 or out_w * out_h >= width * height * 0.95:
        return None
    dest = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners, dest)
    if not (np.isfinite(transform).all() and abs(np.linalg.det(transform)) > 1e-12):
        return None
    LOGGER.info("Yellow-sheet perspective crop: %sx%s", out_w, out_h)
    return validate_image(cv2.warpPerspective(image, transform, (out_w, out_h)))


def crop_yellow_sheet(image):
    """Find a coherent sheet; never infer from a resized output image.

    Only boundary estimation uses a <=1000px preview. Bounds/corners are mapped
    back to original pixels before slicing or perspective correction. This
    assumes one dominant sheet, not arbitrary multiple-sheet segmentation.
    """
    validate_image(image)
    height, width = image.shape[:2]
    scale = min(1.0, 1000.0 / max(height, width))
    small = (cv2.resize(image, (round(width * scale), round(height * scale)),
                        interpolation=cv2.INTER_AREA) if scale < 1 else image)
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Higher saturation separates the sheet from yellow-cast metal/background.
    # These are segmentation parameters, not YOLO detection thresholds.
    mask = cv2.inRange(hsv, np.array([15, 120, 75], dtype=np.uint8),
                       np.array([45, 255, 255], dtype=np.uint8))
    if cv2.countNonZero(mask) < sh * sw * 0.05:
        LOGGER.warning("Insufficient yellow-sheet evidence; using original image")
        return image
    support = mask > 0
    x1, x2, y1, y2 = 0, sw, 0, sh
    for _ in range(2):
        columns = _dominant_band(support[y1:y2].mean(axis=0), 0.5)
        if columns is None:
            LOGGER.warning("No coherent yellow-sheet columns; using original image")
            return image
        x1, x2 = map(int, columns)
        rows = _dominant_band(support[:, x1:x2].mean(axis=1), 0.65)
        if rows is None:
            LOGGER.warning("No coherent yellow-sheet rows; using original image")
            return image
        y1, y2 = map(int, rows)
    area = (x2 - x1) * (y2 - y1)
    coverage = float(support[y1:y2, x1:x2].mean())
    if (area < sh * sw * 0.05 or min(x2 - x1, y2 - y1) < 2
            or coverage < 0.45):
        LOGGER.warning("Ambiguous yellow-sheet band; using original image")
        return image

    # Preserve four-corner correction for clean planar sheets. A candidate must
    # agree with the spatial band; a hardware-connected contour cannot qualify
    # merely because its outer bounding box happens to be rectangular.
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        bx, by, bw, bh = cv2.boundingRect(contour)
        tolerance_x, tolerance_y = sw * 0.18, sh * 0.18
        agrees = (abs(bx - x1) <= tolerance_x and abs(by - y1) <= tolerance_y
                  and abs(bx + bw - x2) <= tolerance_x
                  and abs(by + bh - y2) <= tolerance_y)
        if (len(approx) == 4 and cv2.isContourConvex(approx) and agrees
                and cv2.contourArea(contour) >= bw * bh * 0.45):
            # Retain outer corners even if their ordering is ambiguous.
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
            try:
                corners = order_points(approx.reshape(4, 2))
                corners *= np.array([width / sw, height / sh], dtype=np.float32)
                warped = _warp_sheet_corners(image, corners)
                if warped is not None:
                    return warped
            except (ValueError, cv2.error):
                LOGGER.warning("Invalid perspective corners; using sheet-band crop", exc_info=True)

    # Fit slanted trapezoid side edges when roller curvature breaks 4-vertex approxPolyDP.
    try:
        trap_corners = _fit_trapezoid_corners(support, x1, x2, y1, y2, width, height, sw, sh)
        if trap_corners is not None:
            warped = _warp_sheet_corners(image, trap_corners)
            if warped is not None:
                return warped
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        LOGGER.warning("Invalid trapezoid corners; using sheet-band crop", exc_info=True)

    # Small safety margin avoids shaving off boundary insects. No nonuniform
    # resizing or masking is applied to the original pixels in this path.
    margin_x, margin_y = max(1, round(sw * 0.01)), max(1, round(sh * 0.01))
    left = max(0, int(np.floor((x1 - margin_x) * width / sw)))
    right = min(width, int(np.ceil((x2 + margin_x) * width / sw)))
    top = max(0, int(np.floor((y1 - margin_y) * height / sh)))
    bottom = min(height, int(np.ceil((y2 + margin_y) * height / sh)))
    if (right - left) * (bottom - top) >= width * height * 0.95:
        LOGGER.warning("Yellow-sheet crop would retain >=95% of frame; using original image")
        return image
    LOGGER.info("Yellow-sheet band crop xyxy=(%s,%s,%s,%s)", left, top, right, bottom)
    return validate_image(image[top:bottom, left:right])


def enhance_image(image):
    validate_image(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    luminance = l_channel.astype(np.float32)
    background = cv2.GaussianBlur(luminance, (0, 0), sigmaX=45, sigmaY=45)
    background = np.maximum(background, 1.0)
    target = np.median(background)
    corrected = luminance * (target / background)
    corrected = 0.65 * luminance + 0.35 * corrected
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    corrected = cv2.fastNlMeansDenoising(corrected, None, h=3,
                                        templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(12, 12))
    enhanced_l = clahe.apply(corrected)
    enhanced_l = cv2.addWeighted(corrected, 0.65, enhanced_l, 0.35, 0)
    enhanced = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=0.8)
    result = cv2.addWeighted(enhanced, 1.10, blurred, -0.10, 0)
    return np.clip(result, 0, 255).astype(np.uint8)


def prepare_inference_image(input_path, processed_dir, *, enabled=None):
    """Return original or a unique lossless PNG; never modify/delete the source.

    Unique output avoids stale reuse and concurrent output collisions. Caller owns
    retention of successful processed files. Failed temporary files are removed.
    Corrupt originals deliberately fall back; existing model error handling then
    handles unreadable input rather than fabricating a successful detection.
    """
    source = Path(input_path)
    if enabled is None:
        enabled = preprocessing_enabled()
    if not enabled:
        return source
    temporary = None
    final = None
    try:
        image = validate_image(cv2.imread(str(source)))
        cropped = crop_yellow_sheet(image)
        if cropped is image:
            return source  # No sheet: do not enhance the entire original.
        enhanced = validate_image(enhance_image(cropped))
        directory = Path(processed_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".sheet-", suffix=".png", delete=False) as handle:
            temporary = Path(handle.name)
        final = temporary.with_name(temporary.stem.removeprefix(".") + "_processed.png")
        if final.resolve() == source.resolve():
            raise ValueError("Processed output must differ from original")
        if not cv2.imwrite(str(temporary), enhanced):
            raise OSError("Could not write processed image")
        decoded = validate_image(cv2.imread(str(temporary)))
        if decoded.shape != enhanced.shape or not np.array_equal(decoded, enhanced):
            raise ValueError("Processed PNG failed integrity verification")
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, final)
        LOGGER.info("Preprocessed inference image %s -> %s", source, final)
        return final
    except Exception:
        LOGGER.exception("Yellow-sheet preprocessing failed for %s; using original image", source)
        return source
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                LOGGER.exception("Could not remove preprocessing temporary file %s", temporary)
