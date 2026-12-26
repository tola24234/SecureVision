"""
MonitoringService — background thread that drives the video processing loop
for a single camera.

Flask request handlers must not block on video reads.  Each active camera
runs in its own MonitoringService daemon thread.  The service writes the
latest annotated JPEG to a lock-protected slot that the MJPEG stream reads.

RecordingService is owned here and receives every raw frame; it never opens
a second VideoCapture instance.
"""

import logging
import threading
import time
from datetime import datetime
from typing import Callable, List, Optional

import cv2
import numpy as np

from core.alerts import AlertManager
from core.behavior_classifier import BehaviorClassifier
from core.detector import PersonDetector
from core.event_engine import EventEngine, Event
from core.motion_detector import MotionDetector
from core.preprocessing import encode_jpeg, resize_frame
from core.video_manager import VideoManager
from core.zones import Zone, ZoneManager
from services.recording_service import RecordingService

logger = logging.getLogger(__name__)

# Recording dimensions — fixed so VideoWriter size never changes mid-stream
REC_WIDTH  = 640
REC_HEIGHT = 360


class MonitoringService:
    """
    Manages a single camera feed:
      - reads frames from VideoManager (single VideoCapture instance)
      - runs PersonDetector and MotionDetector
      - evaluates EventEngine zone-entry rules
      - generates motion and disconnect events
      - stores the latest annotated JPEG for HTTP streaming
      - owns a RecordingService that receives every raw frame
      - calls save_event_callback to persist events to the database
    """

    def __init__(
        self,
        camera_id: int,
        camera_name: str,
        source,
        detector: PersonDetector,
        alert_manager: AlertManager,
        save_event_callback: Callable,
        fps_limit: int = 15,
        confidence_threshold: float = 0.45,
        cooldown_seconds: int = 10,
        jpeg_quality: int = 80,
        motion_sensitivity: int = 40,
        motion_events_enabled: bool = True,
        pre_buffer_sec: int = 5,
        post_event_sec: int = 10,
        on_recording_start: Optional[Callable] = None,
        on_recording_complete: Optional[Callable] = None,
        save_detections_callback: Optional[Callable] = None,
        detection_log_interval: float = 2.0,
        behavior_classifier: Optional[BehaviorClassifier] = None,
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.source = source
        self.detector = detector
        self.alert_manager = alert_manager
        self.save_event_callback = save_event_callback
        self.fps_limit = fps_limit
        self.confidence_threshold = confidence_threshold
        self.cooldown_seconds = cooldown_seconds
        self.jpeg_quality = jpeg_quality
        self.motion_events_enabled = motion_events_enabled

        # Optional hybrid-pipeline hook: persists detection snapshots to the
        # object_detections table at a throttled interval.  None disables it,
        # which keeps every existing construction site (and the test suite)
        # behaviour-identical.
        self.save_detections_callback = save_detections_callback
        self.detection_log_interval = max(0.5, float(detection_log_interval))
        self._last_detection_persist: float = 0.0

        # EXPERIMENTAL behavior classifier (ResNet18, display-only).
        # None keeps every existing construction site behaviour-identical.
        # Its predictions NEVER create events, alerts or recordings.
        self.behavior_classifier = behavior_classifier
        self._latest_behavior: Optional[dict] = None

        # Zone / event engine — swapped atomically under _zones_lock
        self._zones_lock = threading.Lock()
        self.zone_manager = ZoneManager()
        self.motion_detector = MotionDetector(var_threshold=motion_sensitivity)
        self.event_engine = EventEngine(self.zone_manager, cooldown_seconds)

        # Thread control
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Latest annotated JPEG for MJPEG stream
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None

        # State visible to the API
        self._status: str = "stopped"
        self._frame_count: int = 0
        self._person_count: int = 0
        self._motion_active: bool = False
        # Latest detections — read by /api/cameras/status to supply class names
        # to the frontend.  Replaced atomically each frame under _lock.
        self._latest_detections: List = []

        # Non-zone event cooldowns
        self._last_motion_event: float = 0.0
        self._disconnect_reported: bool = False

        # Recording service (owns no VideoCapture)
        self.recorder = RecordingService(
            camera_id=camera_id,
            camera_name=camera_name,
            fps=float(fps_limit),
            frame_width=REC_WIDTH,
            frame_height=REC_HEIGHT,
            pre_buffer_sec=pre_buffer_sec,
            post_event_sec=post_event_sec,
            on_recording_start=on_recording_start,
            on_recording_complete=on_recording_complete,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            logger.warning("MonitoringService for camera %d is already running.", self.camera_id)
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"monitor-cam{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("MonitoringService started for camera %d.", self.camera_id)

    def stop(self) -> None:
        # Stop any active recording first
        if self.recorder.is_recording:
            self.recorder.stop()
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._status = "stopped"
        with self._lock:
            self._latest_detections = []
            self._latest_behavior = None
        logger.info("MonitoringService stopped for camera %d.", self.camera_id)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def status(self) -> str:
        return self._status

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def person_count(self) -> int:
        return self._person_count

    @property
    def motion_active(self) -> bool:
        return self._motion_active

    @property
    def is_recording(self) -> bool:
        return self.recorder.is_recording

    @property
    def recording_elapsed(self) -> float:
        return self.recorder.elapsed_seconds

    @property
    def latest_detections(self) -> List:
        """Thread-safe snapshot of the most recent detection list."""
        with self._lock:
            return list(self._latest_detections)

    @property
    def latest_behavior_result(self) -> Optional[dict]:
        """
        Thread-safe snapshot of the latest EXPERIMENTAL behavior
        classification (or None when unavailable/disabled).
        """
        with self._lock:
            return dict(self._latest_behavior) if self._latest_behavior else None

    # ------------------------------------------------------------------
    # Zone management (thread-safe atomic swap)
    # ------------------------------------------------------------------

    def load_zones(self, zones) -> None:
        from core.zones import Zone as CoreZone
        new_manager = ZoneManager()
        for z in zones:
            poly = CoreZone.polygon_from_json(z.polygon_json)
            new_manager.add_zone(
                CoreZone(
                    zone_id=z.id,
                    name=z.name,
                    polygon=poly,
                    enabled=z.enabled,
                    camera_id=z.camera_id,
                )
            )
        with self._zones_lock:
            self.zone_manager = new_manager
            self.event_engine.zone_manager = new_manager
        logger.info("Loaded %d zones for camera %d.", len(zones), self.camera_id)

    # ------------------------------------------------------------------
    # Latest JPEG
    # ------------------------------------------------------------------

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def _set_jpeg(self, data: bytes) -> None:
        with self._lock:
            self._latest_jpeg = data

    # ------------------------------------------------------------------
    # Processing loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        self._status = "running"
        min_interval = 1.0 / max(1, self.fps_limit)
        consecutive_failures = 0
        MAX_FAILURES = 10

        try:
            with VideoManager(self.source) as vm:
                if not vm.is_open:
                    self._status = "error: could not open source"
                    self._report_disconnect_event()
                    return

                self._disconnect_reported = False

                while not self._stop_event.is_set():
                    t_start = time.time()

                    ok, frame = vm.read()
                    if not ok:
                        consecutive_failures += 1
                        logger.warning(
                            "Camera %d: frame read failed (%d/%d).",
                            self.camera_id, consecutive_failures, MAX_FAILURES,
                        )
                        if consecutive_failures >= MAX_FAILURES:
                            self._status = "error: source disconnected"
                            self._report_disconnect_event()
                            if self.recorder.is_recording:
                                self.recorder.stop()
                            break
                        time.sleep(1.0)
                        continue

                    consecutive_failures = 0
                    self._frame_count += 1

                    # Pass raw frame to recorder BEFORE annotation
                    self.recorder.feed_frame(frame)

                    annotated = self._process_frame(frame)

                    jpeg_data = encode_jpeg(annotated, self.jpeg_quality)
                    if jpeg_data:
                        self._set_jpeg(jpeg_data)

                    elapsed = time.time() - t_start
                    sleep_time = min_interval - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)

        except Exception as exc:
            logger.error(
                "MonitoringService camera %d crashed: %s",
                self.camera_id, exc, exc_info=True,
            )
            self._status = f"error: {exc}"
        finally:
            if self._status == "running":
                self._status = "stopped"

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Full detection + annotation pipeline on one frame."""
        frame_resized = resize_frame(frame, target_width=640)

        detections = self.detector.detect(frame_resized)
        self._person_count = sum(1 for d in detections if d.is_person)
        # Store for /api/cameras/status so the frontend gets class names.
        # List reference replacement is atomic under CPython's GIL, but we
        # also hold _lock here to keep this consistent with _set_jpeg so
        # a status-API reader always sees a coherent (jpeg, detections) pair.
        with self._lock:
            self._latest_detections = detections

        # ── Hybrid detection-history persistence (throttled, fail-safe) ──
        if self.save_detections_callback and detections:
            now_epoch = time.time()
            if (now_epoch - self._last_detection_persist) >= self.detection_log_interval:
                self._last_detection_persist = now_epoch
                try:
                    self.save_detections_callback(
                        camera_id=self.camera_id,
                        detections=detections,
                        timestamp=datetime.now(),
                    )
                except Exception as exc:
                    logger.error("Failed to persist detection snapshot: %s", exc)

        motion_detected, _ = self.motion_detector.detect(frame_resized)
        self._motion_active = motion_detected

        # ── EXPERIMENTAL behavior classification (display-only) ──────────
        # Runs on the interval set on the classifier (never every frame).
        # Results are stored for the status API / overlay only — they do
        # NOT create events, alerts or recordings.
        if self.behavior_classifier is not None:
            try:
                behavior = self.behavior_classifier.classify(frame_resized)
                if behavior is not None:
                    with self._lock:
                        self._latest_behavior = behavior
            except Exception as exc:
                logger.warning("Behavior classification failed: %s", exc)

        with self._zones_lock:
            zone_manager_ref = self.zone_manager
            event_engine_ref = self.event_engine

        now = datetime.now()
        zone_events = event_engine_ref.process(detections, self.camera_id, now)

        motion_events: List[Event] = []
        if motion_detected and self.motion_events_enabled:
            if (time.time() - self._last_motion_event) > self.cooldown_seconds:
                motion_ev = Event(
                    camera_id=self.camera_id,
                    event_type="motion_detected",
                    timestamp=now,
                    confidence=1.0,
                    zone_name="",
                    zone_id=0,
                    description=f"Motion detected on camera '{self.camera_name}'.",
                    point_x=0,
                    point_y=0,
                )
                motion_events.append(motion_ev)
                self._last_motion_event = time.time()

        all_events = zone_events + motion_events

        for event in all_events:
            try:
                self.save_event_callback(
                    camera_id=event.camera_id,
                    event_type=event.event_type,
                    timestamp=event.timestamp,
                    confidence=event.confidence,
                    zone_name=event.zone_name,
                    zone_id=event.zone_id,
                    description=event.description,
                )
            except Exception as exc:
                logger.error("Failed to save event: %s", exc)
            self.alert_manager.push(event)

        # Annotate
        annotated = self.detector.draw_detections(frame_resized, detections)
        annotated = zone_manager_ref.draw_zones(annotated, camera_id=self.camera_id)

        person_count = sum(1 for d in detections if d.is_person)
        total_count = len(detections)
        study_count = sum(1 for d in detections if getattr(d, "source_model", "") == "study")
        label = (
            f"People: {person_count}"
            if total_count == person_count
            else f"People: {person_count}  Objects: {total_count - study_count}  Study: {study_count}"
        )
        cv2.putText(
            annotated, label, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2,
        )
        if motion_detected:
            cv2.putText(
                annotated, "Motion", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
            )
        if self.recorder.is_recording:
            rec_secs = int(self.recorder.elapsed_seconds)
            mins, secs = divmod(rec_secs, 60)
            cv2.circle(annotated, (annotated.shape[1] - 20, 18), 8, (0, 0, 220), -1)
            cv2.putText(
                annotated, f"REC {mins:02d}:{secs:02d}",
                (annotated.shape[1] - 110, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2,
            )
        if zone_events:
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
            cv2.putText(
                annotated, "ZONE ALERT", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
            )

        # EXPERIMENTAL behavior-classification overlay — always labelled as
        # experimental so no viewer mistakes it for a confirmed aggression
        # alert.  Rendered last, bottom-left, in magenta.
        behavior = None
        with self._lock:
            behavior = dict(self._latest_behavior) if self._latest_behavior else None
        if behavior and behavior.get("available"):
            label = (
                f"BEHAVIOR (EXPERIMENTAL): {behavior.get('label', 'n/a')} "
                f"{behavior.get('confidence', 0):.2f}"
            )
            cv2.putText(
                annotated, label,
                (10, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2,
            )

        return annotated

    def _report_disconnect_event(self) -> None:
        if self._disconnect_reported:
            return
        self._disconnect_reported = True
        try:
            self.save_event_callback(
                camera_id=self.camera_id,
                event_type="camera_disconnect",
                timestamp=datetime.now(),
                confidence=0.0,
                zone_name="",
                zone_id=0,
                description=(
                    f"Camera '{self.camera_name}' disconnected or source unavailable."
                ),
            )
            from core.event_engine import Event as Ev
            ev = Ev(
                camera_id=self.camera_id,
                event_type="camera_disconnect",
                timestamp=datetime.now(),
                confidence=0.0,
                zone_name="",
                zone_id=0,
                description=f"Camera '{self.camera_name}' disconnected.",
                point_x=0,
                point_y=0,
            )
            self.alert_manager.push(ev)
        except Exception as exc:
            logger.error("Failed to record disconnect event: %s", exc)
