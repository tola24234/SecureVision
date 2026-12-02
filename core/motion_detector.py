"""
MotionDetector — identifies significant pixel changes between frames.

Uses background subtraction (MOG2) and optional frame differencing.
Motion results are used as a supporting signal alongside person detection;
they are not used alone to generate security alerts.
"""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class MotionDetector:
    """
    Background-subtraction based motion detector.

    Parameters
    ----------
    min_area:
        Contour area threshold in pixels.  Smaller contours are ignored.
    history:
        Number of frames the background model uses.
    var_threshold:
        Sensitivity of the MOG2 background subtractor.
    blur_kernel:
        Gaussian blur kernel size applied before subtraction.
    """

    def __init__(
        self,
        min_area: int = 500,
        history: int = 300,
        var_threshold: int = 40,
        blur_kernel: Tuple[int, int] = (5, 5),
    ):
        self.min_area = min_area
        self.blur_kernel = blur_kernel
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=False,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Analyse a BGR frame for motion.

        Returns
        -------
        (motion_detected, motion_mask)
            motion_detected: True if at least one contour exceeds min_area.
            motion_mask:     8-bit single-channel foreground mask (or None).
        """
        blurred = cv2.GaussianBlur(frame, self.blur_kernel, 0)
        fg_mask = self._subtractor.apply(blurred)

        # Remove small noise with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.dilate(clean_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        significant = any(cv2.contourArea(c) >= self.min_area for c in contours)
        return significant, clean_mask

    def draw_motion_mask(
        self,
        frame: np.ndarray,
        mask: Optional[np.ndarray],
        alpha: float = 0.3,
    ) -> np.ndarray:
        """Overlay the motion mask on the frame with transparency."""
        if mask is None:
            return frame.copy()
        overlay = frame.copy()
        overlay[mask > 0] = (0, 165, 255)  # orange
        return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    def reset(self) -> None:
        """Reset the background model (useful after a camera switch)."""
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        logger.info("Motion detector background model reset.")
