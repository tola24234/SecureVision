"""
StudyObjectDetector — wraps the custom-trained YOLO11n study-object model.

Model file:  models/best (3).pt  (YOLO11n, 22 classes)
Classes:     Apple-Pencil, Bag, Calculator, Charging-cable, Earphones,
             Glasses, Keyboard, Keys, Laptop, Lecture-notes, Markers,
             Mobile phone, Mouse, PC, Pen, Screen, StudentID_card,
             Wallet, Watch, Water bottle, iPad-Air, iPad-Pro.

IMPORTANT: this model does NOT contain a 'person' class.  Person and
vehicle detection stay with the base detector (yolo11n.pt or models/
best.pt).  This component only contributes study-related object boxes.

Design mirrors the YOLO-World side of HybridDetector:
  - weights are loaded exactly once (lazily, under a lock);
  - inference runs every ``interval``-th detect() call and the last
    result set is reused for the in-between frames so streaming stays
    smooth on CPU;
  - every failure (missing file, load error, inference error) degrades
    gracefully to "no study detections" instead of killing a camera.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Dict, List

import numpy as np

from .detector import Detection

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_IMGSZ: int = int(os.environ.get("YOLO_IMGSZ", "416"))
_DEVICE: str = os.environ.get("YOLO_DEVICE", "cpu")

# Auto-select CUDA when available unless YOLO_DEVICE forces something.
if os.environ.get("YOLO_DEVICE") in (None, "", "auto"):
    try:
        import torch

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch import guarded
        _DEVICE = "cpu"


class StudyObjectDetector:
    """Loads the 22-class study-object YOLO model and returns Detections."""

    SOURCE_MODEL = "study"

    def __init__(
        self,
        model_path: str = "models/best (3).pt",
        confidence_threshold: float = 0.35,
        interval: int = 5,
        enabled: bool = True,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = float(confidence_threshold)
        self.interval = max(1, int(interval))
        self.enabled = bool(enabled)

        self._model = None
        self._model_names: Dict[int, str] = {}
        self._loaded = False
        self._failed = False
        self._load_lock = threading.Lock()

        # Interval bookkeeping (shared counter across cameras).
        self._tick = 0
        self._cache: List[Detection] = []
        self._error_logged = 0

    # ------------------------------------------------------------------
    # Status / tuning
    # ------------------------------------------------------------------

    @property
    def model_info(self) -> dict:
        return {
            "enabled": self.enabled,
            "loaded": self._loaded and self._model is not None,
            "available": not self._failed,
            "path": self.model_path,
            "classes": dict(self._model_names),
            "num_classes": len(self._model_names),
            "confidence": self.confidence_threshold,
            "interval": self.interval,
        }

    def set_tuning(self, confidence=None, interval=None, enabled=None) -> None:
        if confidence is not None:
            self.confidence_threshold = float(confidence)
        if interval is not None:
            self.interval = max(1, int(interval))
        if enabled is not None:
            self.enabled = bool(enabled)

    def unload(self) -> None:
        with self._load_lock:
            self._model = None
            self._model_names = {}
            self._loaded = False
            self._cache = []

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return study-object detections (cached between intervals)."""
        if not self.enabled:
            return []
        self._tick += 1
        # Run real inference on ticks 1, 1+interval, 1+2*interval, … and
        # reuse the cached boxes in between (interval == 1 → every frame).
        if (self._tick - 1) % self.interval != 0:
            return list(self._cache)
        dets = self._run_inference(frame)
        self._cache = dets
        return list(dets)

    def _run_inference(self, frame: np.ndarray) -> List[Detection]:
        self._ensure_model()
        model = self._model
        if model is None:
            return []
        try:
            results = model.predict(
                frame,
                conf=self.confidence_threshold,
                imgsz=_IMGSZ,
                verbose=False,
                device=_DEVICE,
            )
        except Exception as exc:
            self._error_logged += 1
            if self._error_logged % 20 == 1:
                logger.warning("Study model inference failed: %s", exc)
            return list(self._cache)

        out: List[Detection] = []
        try:
            for result in results:
                for box in result.boxes:
                    cid = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cname = self._model_names.get(cid, f"class_{cid}")
                    out.append(Detection(
                        x1, y1, x2, y2, conf, cid, cname,
                        source_model=self.SOURCE_MODEL,
                    ))
        except Exception as exc:
            logger.warning("Study model box conversion failed: %s", exc)
            return list(self._cache)
        return out

    # ------------------------------------------------------------------
    # Model loading (exactly once)
    # ------------------------------------------------------------------

    def _resolve_path(self) -> str:
        p = Path(self.model_path)
        if p.is_absolute():
            return str(p)
        return str(_PROJECT_ROOT / p)

    def _ensure_model(self) -> None:
        # Skip loading entirely while disabled so the optional study model
        # costs no memory on hosts that run with STUDY_MODEL_ENABLED=false.
        if not self.enabled:
            return
        if self._loaded or self._failed:
            return
        with self._load_lock:
            if self._loaded or self._failed:
                return
            resolved = self._resolve_path()
            try:
                if not Path(resolved).exists():
                    raise FileNotFoundError(resolved)
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(resolved)
                self._model_names = dict(getattr(self._model, "names", {}))
                self._loaded = True
                logger.info(
                    "Study-object model loaded: %s (%d classes, conf=%.2f, interval=%d, device=%s)",
                    resolved, len(self._model_names),
                    self.confidence_threshold, self.interval, _DEVICE,
                )
            except FileNotFoundError:
                self._failed = True
                logger.error(
                    "Study-object model file not found: '%s'. "
                    "Study-object detection disabled (base detection continues).",
                    resolved,
                )
            except Exception as exc:
                self._failed = True
                logger.error(
                    "Failed to load study-object model '%s': %s — "
                    "study-object detection disabled.", resolved, exc,
                )
