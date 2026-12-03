"""
PersonDetector — wraps a YOLO model and returns person bounding boxes.

COCO class 0 is 'person' for all standard Ultralytics pretrained weights.

Memory notes
------------
- The model is loaded lazily on first use so the import of this module does
  not allocate GPU/CPU tensors during the build phase or unused workers.
- ``device='cpu'`` is forced so Render (no CUDA) does not try to allocate a
  CUDA context, which would fail and may leave partially-initialised tensors.
- ``imgsz=416`` keeps the inference grid smaller than the default 640, cutting
  peak activation memory by ~40 % with minimal accuracy loss for person detection.
"""

import logging
import os
import threading
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0  # COCO dataset index for 'person'

# Inference image size fed to the YOLO backbone.
# 416 gives ~40 % less memory than 640 with acceptable accuracy for people.
# Override via YOLO_IMGSZ env-var if you need full 640 locally.
_IMGSZ = int(os.environ.get("YOLO_IMGSZ", "416"))

# Force CPU on Render; CUDA is unavailable and trying it wastes startup time.
_DEVICE = os.environ.get("YOLO_DEVICE", "cpu")


@dataclass
class Detection:
    """A single person detection result."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self):
        """(cx, cy) center of the bounding box."""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def foot_point(self):
        """
        Bottom-center of the bounding box.
        Used as the person's ground contact point for zone checks.
        """
        return ((self.x1 + self.x2) // 2, self.y2)


class PersonDetector:
    """
    Loads a YOLO model and detects people in BGR frames.

    Parameters
    ----------
    model_path:
        Path to a YOLO weights file (e.g. 'yolo11n.pt').
        Ultralytics will download it automatically on first use if the name
        matches a known model.
    confidence_threshold:
        Minimum confidence score (0–1) to accept a detection.
    """

    def __init__(self, model_path: str = "yolo11n.pt", confidence_threshold: float = 0.45):
        self.confidence_threshold = confidence_threshold
        self._model = None
        self._model_path = model_path
        # Defer heavy model load to first inference call (_ensure_model).
        # This avoids allocating ~150-200 MB at import/startup time for
        # processes that may never actually run inference (e.g. Gunicorn
        # master process before forking).
        self._model_loaded = False
        # Lock prevents two threads from both seeing _model_loaded=False
        # and each triggering a full YOLO load simultaneously (race condition
        # under gthread worker-class with --threads > 1).
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run the detector on a BGR frame and return a list of Detection objects
        for all people found above the confidence threshold.
        """
        self._ensure_model()
        if self._model is None:
            logger.error("Model is not loaded; returning empty detections.")
            return []

        try:
            results = self._model(
                frame,
                verbose=False,
                device=_DEVICE,
                imgsz=_IMGSZ,
            )
        except Exception as exc:
            logger.error("Detection inference failed: %s", exc)
            return []

        detections: List[Detection] = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id != PERSON_CLASS_ID:
                    continue
                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(Detection(x1, y1, x2, y2, confidence))

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        color=(0, 200, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes and confidence labels onto a copy of the frame.
        Returns the annotated frame; the original is not modified.
        """
        annotated = frame.copy()
        for det in detections:
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, thickness)
            label = f"Person {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (det.x1, max(20, det.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                thickness,
            )
            # Draw foot point marker
            cv2.circle(annotated, det.foot_point, 5, (0, 0, 255), -1)
        return annotated

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """Load the YOLO model on first call.

        Thread-safe: uses a double-checked lock so that under concurrent
        requests (gthread worker-class with --threads 4) only one thread
        ever calls _load_model(). Subsequent callers wait for the lock,
        then see _model_loaded=True and return immediately.
        """
        if self._model_loaded:
            return
        with self._load_lock:
            # Second check inside the lock — another thread may have finished
            # loading while we were waiting to acquire.
            if self._model_loaded:
                return
            self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(self._model_path)
            self._model_loaded = True
            logger.info(
                "YOLO model loaded from '%s' (device=%s, imgsz=%d).",
                self._model_path, _DEVICE, _IMGSZ,
            )
        except ImportError:
            logger.error(
                "ultralytics package not found.  Run: pip install ultralytics"
            )
            self._model_loaded = True  # don't retry on every frame
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", self._model_path, exc)
            self._model_loaded = True  # don't retry on every frame
