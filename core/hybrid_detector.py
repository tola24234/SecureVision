"""
HybridDetector — YOLO11n + YOLO-World open-vocabulary fusion
(+ optional 22-class study-object model).

Composition, not replacement: it wraps the existing ``ObjectDetector``
(YOLO11n / custom YOLO) unchanged and adds two optional, lazily-loaded
secondary models:
YOLO-World model that contributes an *additional* vocabulary
(pen, pencil, toothbrush, stone, water bottle, book, cup, chair,
shirt, jacket, trousers, …) on top of the 80 COCO classes, and a
StudyObjectDetector (models/best (3).pt) contributing 22 study-related
object classes (laptop, pen, water bottle, iPad, …).  All secondary
models run every N-th frame with their own thresholds; duplicates
against base detections are suppressed via IoU with base-model
preference.

Contract — HybridDetector exposes the same surface the rest of the app
already uses for ``ObjectDetector`` (``detect``, ``draw_detections``,
``switch_model``, ``model_info``, ``confidence_threshold``,
``classes_to_detect``, ``unload``), so ``MonitoringService``, ``app.py``
and the browser-frame upload route work without modification.

Frame budget
------------
YOLO11n runs on every frame (person detection, zones, counting).
YOLO-World runs every ``world_interval``-th detect() call — heavier on
CPU — and its last result set is reused for the in-between frames, so
streaming stays smooth.  Both models are loaded exactly once; nothing
loads inside the frame loop.

Duplicate suppression (IoU)
---------------------------
``_merge_detections`` compares base and world boxes with IoU:
  * shared/aliased class + IoU >= 0.50  → drop the WORLD box, keep YOLO11n
  * any class + IoU >= 0.85             → same physical object → keep YOLO11n
  * different class, different box     → both kept (never merged)
Aliases map world vocabulary onto COCO names ("water bottle" → "bottle",
"rock" → "stone") so overlaps are recognised across vocabularies.
"""

import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .detector import Detection, ObjectDetector, _SENTINEL as _BASE_SENTINEL

logger = logging.getLogger(__name__)

# World-vocabulary token → canonical COCO/base token.  Extend when adding
# vocabulary words that name an object YOLO11n can already detect; the
# merge step uses these aliases so a world prompt never double-labels an
# object the base model already reports under its COCO name.
_CLASS_ALIASES: Dict[str, str] = {
    "water bottle": "bottle",
    "rock": "stone",
    # ── electronics synonyms ─────────────────────────────────────────
    "mobile phone": "cell phone",
    "computer mouse": "mouse",
    "television": "tv",
    "computer monitor": "tv",
    # ── personal-item synonyms ───────────────────────────────────────
    "sandals": "shoes",
    # ── university-object synonyms ───────────────────────────────────
    "classroom chair": "chair",
    "school bag": "backpack",
    "notebook": "book",
    "textbook": "book",
    # ── study-model (models/best (3).pt) synonyms ──────────────────
    # Canonical study-class names onto base/world tokens so a study box
    # is recognised as a duplicate of an object another model already
    # reported under a different name.
    "bag": "backpack",
    "earphones": "headphones",
    "glasses": "eyeglasses",
    "markers": "pen",
    "apple-pencil": "pencil",
    "pc": "desktop computer",
    "lecture-notes": "notebook",
    "ipad-air": "tablet",
    "ipad-pro": "tablet",
}

# Full default vocabulary (existing 11 + university-expansion 34 = 45
# prompts).  Order only affects world class-id numbering, not behaviour.
DEFAULT_WORLD_VOCAB: tuple = (
    # ── existing vocabulary (preserved verbatim) ────────────────────
    "pen", "pencil", "toothbrush", "stone", "water bottle",
    "book", "cup", "chair", "shirt", "jacket", "trousers",
    # ── electronics ─────────────────────────────────────────────────
    "mobile phone", "laptop", "desktop computer", "computer monitor",
    "keyboard", "computer mouse", "headphones", "television",
    "printer", "projector", "calculator",
    # ── university objects ───────────────────────────────────────────
    "desk", "whiteboard", "backpack", "notebook", "textbook",
    "paper", "clock", "classroom chair", "school bag",
    # ── personal items ─────────────────────────────────────────────
    "umbrella", "shoes", "sandals", "wallet", "keys", "eyeglasses",
    "plate", "spoon", "fork",
    # ── other objects ───────────────────────────────────────────────
    "electric fan", "scissors", "bicycle", "motorcycle", "car",
)


def _norm_class(name: str) -> str:
    """Canonical comparable form of a class name."""
    n = " ".join(str(name or "").lower().split())
    return _CLASS_ALIASES.get(n, n)


def iou(a: Detection, b: Detection) -> float:
    """Intersection-over-union of two Detection boxes."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a.x2 - a.x1)) * max(1, (a.y2 - a.y1))
    area_b = max(1, (b.x2 - b.x1)) * max(1, (b.y2 - b.y1))
    return inter / float(area_a + area_b - inter)


class HybridDetector:
    """YOLO11n (every frame) + YOLO-World (every N frames) fusion."""

    def __init__(
        self,
        base_detector: ObjectDetector,
        world_model_path: str = "yolov8s-worldv2.pt",
        world_classes: Optional[Sequence[str]] = None,
        world_confidence: float = 0.20,
        world_interval: int = 5,
        world_enabled: bool = True,
        world_imgsz: int = 640,
        device: str = "cpu",
        study_detector=None,
    ) -> None:
        self.base = base_detector
        self.world_model_path = world_model_path
        self.world_confidence = float(world_confidence)
        self.world_interval = max(1, int(world_interval))
        self.world_enabled = bool(world_enabled)
        self.world_imgsz = int(world_imgsz)
        self.device = device

        self.vocabulary: List[str] = [
            c.strip() for c in (world_classes or DEFAULT_WORLD_VOCAB) if c and c.strip()
        ]

        # YOLO-World state — loaded once, lazily, under this lock.
        self._world_model = None
        self._world_loaded = False
        self._world_failed = False
        self._world_lock = threading.Lock()

        # Study-object model (models/best (3).pt, 22 classes) — optional
        # third detection source.  None keeps every existing construction
        # site behaviour-identical.  The detector manages its own lazy
        # load, interval throttling and error degradation.
        self.study = study_detector

        # Detection-loop bookkeeping (shared counter across cameras).
        self._tick = 0
        self._world_cache: List[Detection] = []
        self._world_last_run = 0.0
        self._world_last_conf = float("nan")

        # Diagnostics
        self._diag_counter = 0
        self._world_error_logged = 0

    # ------------------------------------------------------------------
    # ObjectDetector-compatible surface
    # ------------------------------------------------------------------

    @property
    def confidence_threshold(self) -> float:
        return self.base.confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        self.base.confidence_threshold = float(value)

    @property
    def classes_to_detect(self):
        return self.base.classes_to_detect

    @property
    def model_info(self) -> dict:
        info = dict(self.base.model_info)
        info["hybrid"] = True
        info["world"] = {
            "enabled": self.world_enabled,
            "loaded": self._world_loaded and self._world_model is not None,
            "path": self.world_model_path,
            "vocabulary": list(self.vocabulary),
            "confidence": self.world_confidence,
            "interval": self.world_interval,
            "available": not self._world_failed,
        }
        if self.study is not None:
            info["study"] = self.study.model_info
        return info

    def switch_model(self, new_path: str, classes_to_detect=_BASE_SENTINEL) -> bool:
        """Hot-swap the BASE model; the YOLO-World side is untouched."""
        if classes_to_detect is _BASE_SENTINEL:
            return self.base.switch_model(new_path)
        return self.base.switch_model(new_path, classes_to_detect=classes_to_detect)

    def unload(self) -> None:
        self.base.unload()
        if self.study is not None:
            self.study.unload()
        with self._world_lock:
            self._world_model = None
            self._world_loaded = False
            self._world_cache = []

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Merged detections: base (every frame) + world (every N frames)."""
        base_dets = self.base.detect(frame)

        world_dets: List[Detection] = []
        self._tick += 1
        run_world = (
            self.world_enabled
            and not self._world_failed
            and (self._tick % self.world_interval == 1)
        )
        if run_world:
            world_dets = self._world_detect(frame)
            self._world_cache = world_dets
            self._world_last_run = time.time()
        elif self.world_enabled and not self._world_failed:
            # Reuse the most recent world result between inferences.
            world_dets = self._world_cache

        merged = self._merge_detections(base_dets, world_dets)

        # Third source: the custom 22-class study-object model.  It is
        # merged with the same duplicate-suppression rules (base/world
        # boxes win; genuinely new study boxes are appended).
        study_dets: List[Detection] = []
        if self.study is not None:
            try:
                study_dets = self.study.detect(frame)
            except Exception as exc:
                logger.warning("Study detector failed: %s", exc)
                study_dets = []
            if study_dets:
                merged = self._merge_detections(merged, study_dets)

        self._diag_counter += 1
        if self._diag_counter % 20 == 1:
            logger.info(
                "[HYBRID] base=%d world=%d study=%d merged=%d tick=%d vocab=%d",
                len(base_dets), len(world_dets), len(study_dets), len(merged),
                self._tick, len(self.vocabulary),
            )
        return merged

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------

    def draw_detections(self, frame, detections, color=(0, 200, 0), thickness=2):
        """Same style as ObjectDetector; world-sourced boxes add a 'W' tag."""
        annotated = frame.copy()
        for det in detections:
            from_world = det.source_model == "yolo-world"
            from_study = det.source_model == "study"
            box_color = color if det.is_person else (255, 200, 0)
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2),
                          box_color, thickness)
            tag = " ·W" if from_world else (" ·S" if from_study else "")
            label = f"{det.class_name} {det.confidence:.2f}{tag}"
            cv2.putText(annotated, label,
                        (det.x1, max(20, det.y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, thickness)
            if det.is_person:
                cv2.circle(annotated, det.foot_point, 5, (0, 0, 255), -1)
        return annotated

    # ------------------------------------------------------------------
    # Duplicate suppression
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_detections(
        base_dets: List[Detection],
        world_dets: List[Detection],
        same_class_iou: float = 0.50,
        any_class_iou: float = 0.85,
    ) -> List[Detection]:
        """Keep base results, add world results that are genuinely new."""
        merged = list(base_dets)
        base_norm_classes = {_norm_class(d.class_name) for d in base_dets}

        # ── Intra-world suppression (additive) ─────────────────────────
        # Two world prompts can fire on the SAME physical object when their
        # meanings are near-synonyms ("shoes" vs "sandals", "book" vs
        # "notebook").  Keep only the highest-confidence world box per
        # overlapping (IoU >= world_self_iou) alias-canonical-equal or
        # identically-named group.  Base-vs-world suppression below is
        # unchanged.
        world_self_iou = 0.60
        kept_world: List[Detection] = []
        for w in sorted(world_dets, key=lambda d: -d.confidence):
            wn = _norm_class(w.class_name)
            duplicate = False
            for k in kept_world:
                if (iou(w, k) >= world_self_iou
                        and (wn == _norm_class(k.class_name))):
                    duplicate = True
                    break
            if not duplicate:
                kept_world.append(w)

        for w in kept_world:
            wn = _norm_class(w.class_name)
            duplicate = False
            for b in base_dets:
                ov = iou(w, b)
                if ov >= any_class_iou:          # same physical object
                    duplicate = True
                    break
                if (ov >= same_class_iou
                        and wn == _norm_class(b.class_name)
                        and wn in base_norm_classes):
                    duplicate = True             # shared COCO class
                    break
            if not duplicate:
                merged.append(w)
        return merged

    # ------------------------------------------------------------------
    # Vocabulary / tuning (used by the Settings page)
    # ------------------------------------------------------------------

    def set_vocabulary(self, classes: Sequence[str]) -> None:
        """Replace the YOLO-World vocabulary (re-embeds text prompts once)."""
        vocab = [c.strip() for c in classes if c and c.strip()]
        if not vocab:
            return
        with self._world_lock:
            self.vocabulary = vocab
            if self._world_model is not None:
                try:
                    self._world_model.set_classes(vocab)
                    logger.info("YOLO-World vocabulary updated: %s", vocab)
                except Exception as exc:
                    logger.error("set_classes failed for new vocabulary: %s", exc)
            else:
                self._world_loaded = False  # force embed on next lazy load

    def set_world_tuning(self, confidence=None, interval=None, enabled=None) -> None:
        if confidence is not None:
            self.world_confidence = float(confidence)
        if interval is not None:
            self.world_interval = max(1, int(interval))
        if enabled is not None:
            self.world_enabled = bool(enabled)

    def set_study_tuning(self, confidence=None, interval=None, enabled=None) -> None:
        """Live tuning for the 22-class study-object model side."""
        if self.study is None:
            return
        self.study.set_tuning(confidence=confidence, interval=interval,
                              enabled=enabled)

    # ------------------------------------------------------------------
    # YOLO-World internals (loaded exactly once)
    # ------------------------------------------------------------------

    def _ensure_world(self) -> None:
        if self._world_loaded or self._world_failed:
            return
        with self._world_lock:
            if self._world_loaded or self._world_failed:
                return
            try:
                from ultralytics import YOLOWorld  # type: ignore

                model = YOLOWorld(self.world_model_path)
                model.set_classes(list(self.vocabulary))
                self._world_model = model
                self._world_loaded = True
                logger.info(
                    "YOLO-World loaded: %s vocab=%d interval=%d conf=%.2f",
                    self.world_model_path, len(self.vocabulary),
                    self.world_interval, self.world_confidence,
                )
            except Exception as exc:
                self._world_failed = True
                logger.error(
                    "YOLO-World unavailable (%s) — continuing with YOLO11n only.",
                    exc,
                )

    def _world_detect(self, frame: np.ndarray) -> List[Detection]:
        self._ensure_world()
        model = self._world_model
        if model is None:
            return []
        try:
            results = model.predict(
                frame,
                conf=self.world_confidence,
                imgsz=self.world_imgsz,
                verbose=False,
                device=self.device,
            )
        except Exception as exc:
            self._world_error_logged += 1
            if self._world_error_logged % 20 == 1:
                logger.warning("YOLO-World inference failed: %s", exc)
            return list(self._world_cache)  # keep last good set

        names = getattr(model, "names", {}) or {}
        out: List[Detection] = []
        try:
            for result in results:
                for box in result.boxes:
                    cid = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cname = names.get(cid, str(cid))
                    out.append(Detection(
                        x1, y1, x2, y2, conf, cid, cname,
                        source_model="yolo-world",
                    ))
        except Exception as exc:
            logger.warning("YOLO-World box conversion failed: %s", exc)
            return list(self._world_cache)
        return out


# Backwards-compatible alias for callers that refer to a "PersonDetector".
PersonDetector = HybridDetector
