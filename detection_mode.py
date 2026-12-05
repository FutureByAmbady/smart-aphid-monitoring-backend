"""Strict, mutually exclusive detection-mode configuration."""
from collections.abc import Mapping
import os


def _read_flag(name: str, default: str, environ: Mapping[str, str]) -> bool:
    value = environ.get(name, default).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise RuntimeError(
        f"Invalid {name} value {value!r}; use 'true' or 'false'."
    )


def load_detection_flags(
    environ: Mapping[str, str] | None = None,
) -> tuple[bool, bool]:
    """Return YOLO/OpenCV flags, rejecting ambiguous configurations."""
    values = os.environ if environ is None else environ
    enable_yolo = _read_flag("ENABLE_YOLO_DETECTION", "true", values)
    enable_opencv = _read_flag("ENABLE_OPENCV_DETECTION", "false", values)
    if enable_yolo == enable_opencv:
        raise RuntimeError(
            "Invalid detection configuration: enable exactly one of "
            "ENABLE_YOLO_DETECTION and ENABLE_OPENCV_DETECTION."
        )
    return enable_yolo, enable_opencv
