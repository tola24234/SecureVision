"""
ObjectDetector — wraps a YOLO model and returns object bounding boxes.

Both supported models detect ALL their trained classes by default:

  Custom model  (models/best.pt, 11 classes)
      person, car, motorcycle, bus, truck, bicycle, train, boat,
      backpack, handbag, suitcase.

  Pretrained model  (yolo11n.pt, 80 COCO classes)
      All standard COCO objects including phones, laptops, bottles, etc.

classes_to_detect=None (the default) keeps every class the loaded model returns.
Pass an explicit set like {0} only when you need a hard person-only restriction.

person_count and zone-entry alerts use d.is_person, which resolves person
identity by CLASS NAME (see Detection.is_person), so they remain accurate
even when additional models (YOLO-World, the 22-class study model) contribute
detections whose class ids mean different things.

Memory notes
------------
- One model is loaded at a time.  Switching calls unload() then _load_model().
- device='cpu' is forced — Render has no CUDA.
- imgsz=416 cuts peak activation memory ~40 % vs 640.

Model selection
---------------
Config.active_model_path() returns the path controlled by USE_CUSTOM_MODEL.
The ObjectDetector.switch_model() method handles safe hot-switching.
"""

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Class 0 = 'person' for COCO (yolo11n.pt) and the 11-class custom model
# (models/best.pt).  It is NOT 'person' for the 22-class study model
# (models/best (3).pt), where class 0 is 'Apple-Pencil'.  Person identity
# is therefore resolved by CLASS NAME everywhere (see Detection.is_person).
PERSON_CLASS_ID: int = 0

# Canonical class-name tokens treated as "a person", so person counting
# and zone-entry alerts keep working regardless of which model produced
# the detection.
_PERSON_CLASS_NAMES = {"person", "people", "pedestrian"}

# Project root: one level above this file (core/detector.py → project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_IMGSZ: int = int(os.environ.get("YOLO_IMGSZ", "416"))
_DEVICE: str = os.environ.get("YOLO_DEVICE", "cpu")

# Sentinel so switch_model() can distinguish "not provided" from None.
# None on classes_to_detect means "detect all classes".
_SENTINEL = object()


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single object detection result."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    # Which model produced this detection ("yolo11n", "custom",
    # "yolo-world", …).  HybridDetector merges results from two models and
    # stamps the origin here so the API/UI/DB can show the source.
    source_model: str = "yolo11n"

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def foot_point(self):
        """Bottom-centre of the box — ground-contact point for zone checks."""
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def is_person(self) -> bool:
        """
        True when this detection represents a person.

        Resolved by CLASS NAME (not class id): class 0 is 'person' in
        COCO / models/best.pt but 'Apple-Pencil' in the 22-class study
        model, so an id-based test would mis-count study objects as
        people.  The id check remains as a fallback for detections that
        carry no class name.
        """
        name = str(self.class_name or "").strip().lower()
        if name:
            return name in _PERSON_CLASS_NAMES
        return self.class_id == PERSON_CLASS_ID


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class ObjectDetector:
    """
    Loads a YOLO model and returns object detections.

    Parameters
    ----------
    model_path:
        Path to YOLO weights.  Relative paths are resolved from the project root.
        A bare filename like 'yolo11n.pt' is passed through so Ultralytics can
        auto-download it.
    confidence_threshold:
        Minimum score (0–1) to keep a detection.
    classes_to_detect:
        Set of integer class IDs to keep, or None to keep every class the model returns.
        Default None = all classes (the model's full capability is used).
        Pass {0} explicitly only if you want to restrict to person-only for a specific use-case.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.45,
        classes_to_detect: Optional[Set[int]] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        # None means "no filter — keep every class the model returns".
        # An explicit set like {0} restricts to those class IDs only.
        self.classes_to_detect: Optional[Set[int]] = classes_to_detect
        self._model = None
        self._model_path = model_path
        self.source_name = Path(model_path).stem or "yolo11n"
        self._model_names: Dict[int, str] = {}
        self._model_loaded = False
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def model_info(self) -> dict:
        """Return a dict describing the loaded model for API / template use."""
        if not self._model_loaded or self._model is None:
            return {
                "loaded": False,
                "path": self._model_path,
                "classes": {},
                "num_classes": 0,
                "mode": "unknown",
                "person_class_id": PERSON_CLASS_ID,
            }
        mode = (
            "person-only"
            if self.classes_to_detect and self.classes_to_detect == {PERSON_CLASS_ID}
            else "all-classes"
        )
        return {
            "loaded": True,
            "path": self._model_path,
            "classes": self._model_names,
            "num_classes": len(self._model_names),
            "mode": mode,
            "person_class_id": PERSON_CLASS_ID,
        }

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run the model on a BGR frame and return matching Detection objects.
        """
        self._ensure_model()
        if self._model is None:
            return []

        try:
            results = self._model(
                frame,
                verbose=False,
                device=_DEVICE,
                imgsz=_IMGSZ,
            )
        except Exception as exc:
            logger.error("Inference failed: %s", exc)
            return []

        detections: List[Detection] = []
        raw_names: List[str] = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                raw_name = self._model_names.get(class_id, f"class_{class_id}")
                raw_names.append(f"{raw_name}({confidence:.2f})")

                # Apply class filter
                if self.classes_to_detect and class_id not in self.classes_to_detect:
                    continue
                if confidence < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_name = self._model_names.get(class_id, f"class_{class_id}")
                detections.append(
                    Detection(x1, y1, x2, y2, confidence, class_id, class_name,
                              source_model=self.source_name)
                )

        # Diagnostic logging — logs every ~10th call to avoid log spam.
        # Remove or set level to DEBUG once multiclass is confirmed working.
        if not hasattr(self, "_diag_counter"):
            self._diag_counter = 0
        self._diag_counter += 1
        if self._diag_counter % 10 == 1:
            filtered_names = [f"{d.class_name}({d.confidence:.2f})" for d in detections]
            logger.info(
                "[DIAG] model=%s  raw=%d %s  →  filtered=%d %s  (class_filter=%s)",
                self._model_path,
                len(raw_names), raw_names,
                len(filtered_names), filtered_names,
                self.classes_to_detect,
            )

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        color=(0, 200, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes, class names, and confidence scores.
        People are drawn green; other classes are drawn cyan.
        """
        annotated = frame.copy()
        for det in detections:
            box_color = color if det.is_person else (255, 200, 0)
            cv2.rectangle(
                annotated, (det.x1, det.y1), (det.x2, det.y2), box_color, thickness
            )
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (det.x1, max(20, det.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                thickness,
            )
            if det.is_person:
                cv2.circle(annotated, det.foot_point, 5, (0, 0, 255), -1)
        return annotated

    def switch_model(
        self,
        new_path: str,
        classes_to_detect=_SENTINEL,
    ) -> bool:
        """
        Unload the current model and load a new one.
        Thread-safe — holds the load lock for the full swap duration.

        classes_to_detect:
            {0}  → person-only (custom model)
            None → all classes (pretrained model)
            omitted → keep the current setting

        Returns True on success, False if the new model failed to load.
        """
        with self._load_lock:
            self._unload_model()
            self._model_path = new_path
            self.source_name = Path(new_path).stem or "yolo11n"
            if classes_to_detect is not _SENTINEL:
                self.classes_to_detect = classes_to_detect
            self._load_model()
        return self._model is not None

    def unload(self) -> None:
        """Explicitly unload the model to free memory."""
        with self._load_lock:
            self._unload_model()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        if self._model_loaded:
            return
        with self._load_lock:
            if self._model_loaded:
                return
            self._load_model()

    def _unload_model(self) -> None:
        """Release model tensors.  Must be called while holding _load_lock."""
        self._model = None
        self._model_names = {}
        self._model_loaded = False
        import gc
        gc.collect()
        logger.info("Model unloaded from memory.")

    def _resolve_path(self, model_path: str) -> str:
        p = Path(model_path)
        if p.is_absolute():
            return str(p)
        # Bare name with no directory component that doesn't exist locally →
        # let Ultralytics auto-download/cache it.
        if p.parent == Path(".") and not (_PROJECT_ROOT / p).exists():
            return model_path
        return str(_PROJECT_ROOT / p)

    def _load_model(self) -> None:
        resolved = self._resolve_path(self._model_path)
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(resolved)
            self._model_names = dict(getattr(self._model, "names", {}))
            self._model_loaded = True

            person_name = self._model_names.get(PERSON_CLASS_ID, "<unknown>")
            filter_desc = (
                f"class {PERSON_CLASS_ID} ('{person_name}') only"
                if self.classes_to_detect == {PERSON_CLASS_ID}
                else f"all {len(self._model_names)} classes"
            )
            logger.info(
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            )
            logger.info("YOLO model loaded: %s", resolved)
            logger.info(
                "  device=%-4s  imgsz=%-4d  classes=%d  filter=%s",
                _DEVICE, _IMGSZ, len(self._model_names), filter_desc,
            )
            logger.info("  class map: %s", self._model_names)
            logger.info(
                "  person detection: class %d → '%s'  ✓",
                PERSON_CLASS_ID, person_name,
            )
            logger.info(
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
            )
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            self._model_loaded = True
        except FileNotFoundError:
            logger.error(
                "Model file not found: '%s'. "
                "Check YOLO_MODEL_PATH / YOLO_CUSTOM_MODEL_PATH in your .env.",
                resolved,
            )
            self._model_loaded = True
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", resolved, exc)
            self._model_loaded = True


# ---------------------------------------------------------------------------
# Backward-compatibility alias
# ---------------------------------------------------------------------------
# Code that imports PersonDetector by name (e.g. older service code or tests)
# continues to work without modification.
PersonDetector = ObjectDetector
