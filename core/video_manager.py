"""
VideoManager — opens and reads frames from a webcam, video file,
or supported network stream.  Handles reconnection and clean release.

Windows note
------------
On local Windows machines the default MSMF backend frequently opens a
webcam but then fails every frame grab (cap_msmf OnReadSample error
-1072875772) in long-running read loops, which starves the detection
pipeline.  For integer webcam sources on Windows we therefore prefer the
DirectShow (CAP_DSHOW) backend and verify at open time that at least one
frame can actually be read.  MSMF and the default backend remain as
fallbacks, and CAMERA_BACKEND=MSMF|DSHOW|ANY forces a specific one.
"""

import logging
import os
import platform
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _candidate_backends(source) -> list:
    """Return backend flags to try for this source, best-first."""
    forced = os.environ.get("CAMERA_BACKEND", "").strip().upper()
    is_win_int = (
        platform.system() == "Windows"
        and isinstance(source, int)
    )
    if forced == "DSHOW":
        return [cv2.CAP_DSHOW]
    if forced == "MSMF":
        return [cv2.CAP_MSMF]
    if forced == "ANY":
        return []
    if is_win_int:
        # DirectShow is far more reliable than MSMF for local webcams.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    return []


def open_capture(source) -> cv2.VideoCapture:
    """
    Open a VideoCapture for `source` using the most reliable local backend.

    For Windows webcams the capture is validated with a probe read; if the
    backend cannot deliver a frame, the next candidate backend is tried.
    """
    candidates = _candidate_backends(source)
    last_cap: Optional[cv2.VideoCapture] = None

    for flag in candidates:
        cap = cv2.VideoCapture(source, flag)
        if not cap.isOpened():
            cap.release()
            continue
        # Probe: MSMF can report isOpened()==True yet fail every grab.
        ok, frame = cap.read()
        if ok and frame is not None:
            logger.info(
                "Opened video source '%s' via backend flag %s (probe read OK).",
                source, flag,
            )
            return cap
        logger.warning(
            "Backend flag %s opened source '%s' but could not read a frame; "
            "trying next backend.", flag, source,
        )
        cap.release()

    cap = cv2.VideoCapture(source)
    last_cap = cap
    if cap.isOpened():
        logger.info("Opened video source '%s' via default backend.", source)
    return last_cap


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
            cap = open_capture(self.source)
            if cap is not None and cap.isOpened():
                self._cap = cap
                logger.info(
                    "Opened video source '%s'  (%dx%d @ %.1f fps).",
                    self.source,
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    cap.get(cv2.CAP_PROP_FPS),
                )
                return True
            if cap is not None:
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
