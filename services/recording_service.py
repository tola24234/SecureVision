"""
RecordingService — writes video frames to an MP4 file using OpenCV VideoWriter.

Design constraints:
  - Receives raw (pre-annotation) frames from MonitoringService.  It never
    opens a VideoCapture itself, so the physical webcam is opened exactly once.
  - Runs the VideoWriter in the same background thread that calls feed_frame(),
    which is the MonitoringService processing loop, so no second thread needed.
  - Supports manual start/stop and event-triggered auto-recording with a
    configurable pre-/post-event buffer.
  - After a recording finishes it generates a JPEG thumbnail from the first
    frame, then calls a callback so the caller can persist metadata to the DB.
"""

import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# MP4V codec is cross-platform and widely supported
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")

# How many seconds of "pre-event" frames to keep in the ring buffer
DEFAULT_PRE_BUFFER_SEC = 5
# How many seconds to record after the last event trigger
DEFAULT_POST_EVENT_SEC = 10


class RecordingService:
    """
    Manages recording for one camera.

    Usage
    -----
    Call ``feed_frame(raw_frame)`` on every frame from the monitoring loop.
    Call ``start_manual()`` / ``stop()`` for operator-initiated recording.
    Call ``trigger_event(event_type)`` when an alert fires; the service
    will start (or extend) a recording that includes the pre-event buffer.

    When a recording finishes, ``on_recording_complete`` is called with
    ``(recording_id, ended_at, duration_sec, thumbnail_relpath, file_size)``.
    """

    RECORDINGS_DIR = Path(__file__).parent.parent / "recordings"
    THUMBNAILS_DIR = RECORDINGS_DIR / "thumbnails"

    def __init__(
        self,
        camera_id: int,
        camera_name: str,
        fps: float,
        frame_width: int,
        frame_height: int,
        pre_buffer_sec: int = DEFAULT_PRE_BUFFER_SEC,
        post_event_sec: int = DEFAULT_POST_EVENT_SEC,
        on_recording_start: Optional[Callable] = None,
        on_recording_complete: Optional[Callable] = None,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.fps = max(1.0, fps)
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.pre_buffer_sec = pre_buffer_sec
        self.post_event_sec = post_event_sec
        self.on_recording_start = on_recording_start
        self.on_recording_complete = on_recording_complete

        self.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        self.THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)

        # Ring buffer for pre-event frames  (maxlen = fps * pre_buffer_sec).
        # Hard-cap at 60 frames so a high FPS limit can't balloon this buffer
        # into hundreds of MB of numpy arrays.  60 frames at 15 fps = 4 s.
        buf_size = min(60, max(1, int(self.fps * self.pre_buffer_sec)))
        self._pre_buffer: Deque[np.ndarray] = deque(maxlen=buf_size)

        # Active writer state
        self._writer: Optional[cv2.VideoWriter] = None
        self._recording_id: Optional[int] = None
        self._started_at: Optional[datetime] = None
        self._trigger_type: str = "manual"
        self._event_type: str = ""
        self._current_path: Optional[Path] = None
        self._frame_count_rec: int = 0
        self._thumbnail_saved: bool = False
        self._thumbnail_path: str = ""

        # For post-event auto-stop
        self._post_event_deadline: float = 0.0   # epoch seconds
        self._auto_stop: bool = False             # True = stop after deadline

        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API (called from MonitoringService thread)
    # ------------------------------------------------------------------

    def feed_frame(self, raw_frame: np.ndarray) -> None:
        """Must be called once per frame from the processing loop."""
        # Always maintain the pre-event buffer with resized frames
        frame = self._ensure_size(raw_frame)
        self._pre_buffer.append(frame.copy())

        with self._lock:
            if self._writer is None:
                return

            # Write the frame
            self._writer.write(frame)
            self._frame_count_rec += 1

            # Grab first frame as thumbnail
            if not self._thumbnail_saved and self._frame_count_rec == 1:
                self._save_thumbnail(frame)

            # Auto-stop after post-event deadline
            if self._auto_stop and time.time() >= self._post_event_deadline:
                self._finalize()

    def start_manual(self, recording_id: int) -> bool:
        """Start a manual operator recording.  Returns False if already recording."""
        with self._lock:
            if self._writer is not None:
                return False
            self._trigger_type = "manual"
            self._event_type = ""
            self._auto_stop = False
            return self._open_writer(recording_id)

    def trigger_event(self, event_type: str, recording_id: int) -> None:
        """
        Start or extend an event-triggered recording.
        If already recording, just extends the post-event deadline.
        """
        with self._lock:
            self._auto_stop = True
            self._post_event_deadline = time.time() + self.post_event_sec
            if self._writer is not None:
                # Already recording — only extend the deadline
                return
            self._trigger_type = "event"
            self._event_type = event_type
            if self._open_writer(recording_id):
                # Flush the pre-event buffer first
                for f in list(self._pre_buffer):
                    self._writer.write(f)
                    self._frame_count_rec += 1

    def stop(self) -> None:
        """Stop the current recording immediately (manual or auto)."""
        with self._lock:
            self._finalize()

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._writer is not None

    @property
    def recording_id(self) -> Optional[int]:
        with self._lock:
            return self._recording_id

    @property
    def trigger_type(self) -> str:
        with self._lock:
            return self._trigger_type

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if self._started_at is None:
                return 0.0
            return (datetime.now() - self._started_at).total_seconds()

    # ------------------------------------------------------------------
    # Internal helpers (must only be called under self._lock)
    # ------------------------------------------------------------------

    def _make_filename(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"cam{self.camera_id}_{ts}.mp4"

    def _open_writer(self, recording_id: int) -> bool:
        filename = self._make_filename()
        path = self.RECORDINGS_DIR / filename
        writer = cv2.VideoWriter(
            str(path),
            FOURCC,
            self.fps,
            (self.frame_width, self.frame_height),
        )
        if not writer.isOpened():
            logger.error(
                "RecordingService: could not open VideoWriter at %s", path
            )
            writer.release()
            return False

        self._writer = writer
        self._recording_id = recording_id
        self._started_at = datetime.now()
        self._current_path = path
        self._frame_count_rec = 0
        self._thumbnail_saved = False
        self._thumbnail_path = ""
        logger.info(
            "Recording started: cam=%d  file=%s", self.camera_id, filename
        )
        return True

    def _finalize(self) -> None:
        """Release the writer and fire the completion callback. Called under lock."""
        if self._writer is None:
            return

        self._writer.release()
        self._writer = None
        ended_at = datetime.now()
        duration = (ended_at - self._started_at).total_seconds() if self._started_at else 0.0
        file_size = 0
        if self._current_path and self._current_path.exists():
            file_size = self._current_path.stat().st_size

        rec_id = self._recording_id
        thumb = self._thumbnail_path

        self._recording_id = None
        self._auto_stop = False

        logger.info(
            "Recording finished: cam=%d  id=%s  duration=%.1fs  size=%d bytes",
            self.camera_id, rec_id, duration, file_size,
        )

        if rec_id is not None and self.on_recording_complete:
            try:
                self.on_recording_complete(rec_id, ended_at, duration, thumb, file_size)
            except Exception as exc:
                logger.error("on_recording_complete callback failed: %s", exc)

    def _save_thumbnail(self, frame: np.ndarray) -> None:
        """Save the first frame as a JPEG thumbnail. Called under lock."""
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            thumb_name = f"cam{self.camera_id}_{ts}_thumb.jpg"
            thumb_path = self.THUMBNAILS_DIR / thumb_name
            small = cv2.resize(frame, (320, 180))
            cv2.imwrite(str(thumb_path), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self._thumbnail_path = f"thumbnails/{thumb_name}"
            self._thumbnail_saved = True
        except Exception as exc:
            logger.warning("Thumbnail save failed: %s", exc)

    def _ensure_size(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to match the writer dimensions if necessary."""
        h, w = frame.shape[:2]
        if w == self.frame_width and h == self.frame_height:
            return frame
        return cv2.resize(frame, (self.frame_width, self.frame_height))
