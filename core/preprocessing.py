"""
Frame pre-processing utilities.
Resize, convert color space, and normalize frames before detection.
"""

from typing import Optional, Tuple

import cv2
import numpy as np


def resize_frame(
    frame: np.ndarray,
    target_width: Optional[int] = 640,
    target_height: Optional[int] = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Resize a frame while preserving aspect ratio when only one dimension
    is specified.

    Parameters
    ----------
    frame:
        BGR image array from OpenCV.
    target_width:
        Desired width in pixels.  If None, derived from target_height.
    target_height:
        Desired height in pixels.  If None, derived from target_width.
    interpolation:
        OpenCV interpolation flag.

    Returns
    -------
    Resized frame (new array; original unchanged).
    """
    h, w = frame.shape[:2]
    if target_width is None and target_height is None:
        return frame.copy()

    if target_width is not None and target_height is not None:
        return cv2.resize(frame, (target_width, target_height), interpolation=interpolation)

    if target_width is not None:
        scale = target_width / w
        new_h = int(h * scale)
        return cv2.resize(frame, (target_width, new_h), interpolation=interpolation)

    scale = target_height / h  # type: ignore[operator]
    new_w = int(w * scale)
    return cv2.resize(frame, (new_w, target_height), interpolation=interpolation)


def to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame (OpenCV default) to RGB."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame to single-channel grayscale."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(
    frame: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)
) -> np.ndarray:
    """Smooth a frame with a Gaussian kernel — useful before motion detection."""
    return cv2.GaussianBlur(frame, kernel_size, 0)


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> Optional[bytes]:
    """
    JPEG-encode a BGR frame for HTTP streaming.

    Returns bytes on success, None on failure.
    """
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None
