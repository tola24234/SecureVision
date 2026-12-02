"""
VideoManager — opens and reads frames from a webcam, video file,
or supported network stream.  Handles reconnection and clean release.
"""

import logging
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoManager:
    """Thread-safe wrapper around cv2.VideoCapture."""

    def __init__(
        self,
        source,
        reconnect_attempts: int = 3,
        reconnect_delay: float = 2.0,
    ):
        """
        Parameters
        ----------
        source:
            Integer (webcam index), file path string, or RTSP URL string.
        reconnect_attempts:
            How many times to try reopening after a read failure.
        reconnect_delay:
            Seconds to wait between reconnect attempts.
        """
        self.source = source
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures: int = 0
        self._open()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def fps(self) -> float:
        if not self.is_open:
            return 0.0
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 25.0

    @property
    def frame_width(self) -> int:
        if not self.is_open:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def frame_height(self) -> int:
        if not self.is_open:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (success, frame).  Attempts reconnection on failure."""
        if not self.is_open:
            if not self._reconnect():
                return False, None

        ok, frame = self._cap.read()
        if ok:
            self._consecutive_failures = 0
            return True, frame

        self._consecutive_failures += 1
        logger.warning(
            "Frame read failed for source '%s' (failure #%d).",
            self.source,
            self._consecutive_failures,
        )
        if self._consecutive_failures <= self.reconnect_attempts:
            if self._reconnect():
                ok, frame = self._cap.read()
                if ok:
                    self._consecutive_failures = 0
                    return True, frame
        return False, None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("VideoManager released source '%s'.", self.source)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open(self) -> bool:
        try:
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                self._cap = cap
                logger.info(
                    "Opened video source '%s'  (%dx%d @ %.1f fps).",
                    self.source,
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    cap.get(cv2.CAP_PROP_FPS),
                )
                return True
            cap.release()
            logger.error("Could not open video source '%s'.", self.source)
        except Exception as exc:
            logger.error("Exception opening source '%s': %s", self.source, exc)
        return False

    def _reconnect(self) -> bool:
        logger.info(
            "Attempting to reconnect to source '%s' (attempt %d/%d)…",
            self.source,
            self._consecutive_failures,
            self.reconnect_attempts,
        )
        self.release()
        time.sleep(self.reconnect_delay)
        return self._open()
