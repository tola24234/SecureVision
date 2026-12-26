"""
Integration tests for the trained-model pipeline.

Covers the three trained components plus their app integration:

  1. models/best.pt            — YOLO11n, 11 classes (person + vehicles/bags)
  2. models/best (3).pt        — YOLO11n, 22 study-object classes (no person)
  3. models/resnet18_behavior_classifier.pth — ResNet18, 2 classes,
     EXPERIMENTAL display-only classifier

Also verifies:
  - models/best (1).pt is a byte-identical duplicate of models/best.pt
    and is never referenced by configuration;
  - person identity is resolved by class NAME (not class id), so a
    22-class model whose class 0 is 'Apple-Pencil' cannot inflate the
    person counter;
  - duplicate suppression merges study boxes onto base boxes (IoU + alias);
  - the experimental classifier never produces events/alerts and is
    always flagged experimental;
  - missing model files degrade gracefully;
  - image, video and (when physically available) webcam inference work;
  - Flask API endpoints expose the new model information.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_IMAGE = PROJECT_ROOT / "diag_out" / "e2e_snapshot.jpg"

EXPECTED_STUDY_CLASSES = {
    "Apple-Pencil", "Bag", "Calculator", "Charging-cable", "Earphones",
    "Glasses", "Keyboard", "Keys", "Laptop", "Lecture-notes", "Markers",
    "Mobile phone", "Mouse", "PC", "Pen", "Screen", "StudentID_card",
    "Wallet", "Watch", "Water bottle", "iPad-Air", "iPad-Pro",
}
EXPECTED_CUSTOM_CLASSES = {
    "person", "car", "motorcycle", "bus", "truck", "bicycle", "train",
    "boat", "backpack", "handbag", "suitcase",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_image(path: Path = SAMPLE_IMAGE):
    if not path.exists():
        pytest.skip(f"sample image missing: {path}")
    img = cv2.imread(str(path))
    if img is None:
        pytest.skip(f"sample image unreadable: {path}")
    return img


# ---------------------------------------------------------------------------
# Module-scope fixtures — each model is loaded ONCE for the whole module.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def custom_base_detector():
    from core.detector import ObjectDetector

    det = ObjectDetector(
        model_path="models/best.pt",
        confidence_threshold=0.25,
        classes_to_detect=None,
    )
    det._ensure_model()
    return det


@pytest.fixture(scope="module")
def study_detector():
    from core.study_detector import StudyObjectDetector

    det = StudyObjectDetector(
        model_path="models/best (3).pt",
        confidence_threshold=0.25,
        interval=1,
        enabled=True,
    )
    det._ensure_model()
    return det


@pytest.fixture(scope="module")
def behavior_classifier():
    from core.behavior_classifier import BehaviorClassifier

    clf = BehaviorClassifier(
        model_path="models/resnet18_behavior_classifier.pth",
        enabled=True,
        interval=1,
    )
    clf._ensure_model()
    return clf


@pytest.fixture(scope="module")
def hybrid_detector(study_detector):
    from core.detector import ObjectDetector
    from core.hybrid_detector import HybridDetector

    base = ObjectDetector(
        model_path="models/best.pt",
        confidence_threshold=0.25,
        classes_to_detect=None,
    )
    base._ensure_model()
    hybrid = HybridDetector(
        base_detector=base,
        world_model_path="yolov8s-worldv2.pt",
        world_classes=["pen", "laptop"],
        world_confidence=0.20,
        world_interval=5,
        world_enabled=False,          # skip YOLO-World/CLIP load in tests
        study_detector=study_detector,
    )
    return hybrid


# ---------------------------------------------------------------------------
# 1. Duplicate model file handling
# ---------------------------------------------------------------------------

class TestDuplicateModelFiles:
    def test_best1_is_byte_duplicate_of_best(self):
        best = MODELS_DIR / "best.pt"
        best1 = MODELS_DIR / "best (1).pt"
        assert best.exists() and best1.exists()
        assert _sha256(best) == _sha256(best1)

    def test_config_never_references_the_duplicate(self):
        from config import Config

        paths = {
            Config.YOLO_MODEL_PATH,
            Config.YOLO_CUSTOM_MODEL_PATH,
            Config.STUDY_MODEL_PATH,
            Config.BEHAVIOR_MODEL_PATH,
        }
        assert "models/best (1).pt" not in paths


# ---------------------------------------------------------------------------
# 2. Base custom model (models/best.pt) — class verification
# ---------------------------------------------------------------------------

class TestCustomBaseModel:
    def test_loads_with_eleven_classes(self, custom_base_detector):
        assert custom_base_detector._model is not None
        names = custom_base_detector._model_names
        assert len(names) == 11
        assert set(names.values()) == EXPECTED_CUSTOM_CLASSES

    def test_person_identity_is_name_based(self):
        from core.detector import Detection

        # Study-model class id 0 is 'Apple-Pencil' — must NOT count as a person.
        study_det = Detection(10, 10, 60, 60, 0.9, 0, "Apple-Pencil",
                              source_model="study")
        assert study_det.is_person is False
        # A 'person' detection keeps counting regardless of id/source.
        person_det = Detection(10, 10, 60, 60, 0.9, 0, "person",
                                source_model="custom")
        assert person_det.is_person is True
        # Fallback: no name, COCO id 0 → person (legacy behaviour).
        fallback = Detection(10, 10, 60, 60, 0.9, 0, "")
        assert fallback.is_person is True

    def test_image_inference_runs(self, custom_base_detector):
        frame = _load_image()
        detections = custom_base_detector.detect(frame)
        assert isinstance(detections, list)
        for d in detections:
            assert d.class_name in EXPECTED_CUSTOM_CLASSES
            assert 0.0 <= d.confidence <= 1.0
            assert d.x2 > d.x1 and d.y2 > d.y1


# ---------------------------------------------------------------------------
# 3. Study-object model (models/best (3).pt)
# ---------------------------------------------------------------------------

class TestStudyObjectDetector:
    def test_loads_with_twenty_two_classes(self, study_detector):
        info = study_detector.model_info
        assert info["loaded"] is True
        assert info["available"] is True
        assert info["num_classes"] == 22
        assert set(info["classes"].values()) == EXPECTED_STUDY_CLASSES
        assert "person" not in EXPECTED_STUDY_CLASSES

    def test_image_inference_returns_study_tagged_detections(self, study_detector):
        frame = _load_image()
        study_detector._tick = 0
        detections = study_detector.detect(frame)
        # The throttling logic must have executed real inference on tick 1.
        assert study_detector._tick == 1
        assert isinstance(detections, list)
        valid = set(study_detector._model_names.values())
        for d in detections:
            assert d.source_model == "study"
            assert d.class_name in valid
            assert d.is_person is False

    def test_interval_caching_reuses_results(self):
        from core.study_detector import StudyObjectDetector

        det = StudyObjectDetector(
            model_path="models/best (3).pt",
            confidence_threshold=0.25,
            interval=3,
        )
        frame = _load_image()
        first = det.detect(frame)          # tick 1 → real inference
        second = det.detect(frame)         # tick 2 → cached
        third = det.detect(frame)           # tick 3 → cached
        assert first == second == third

    def test_disabled_detector_returns_nothing(self):
        from core.study_detector import StudyObjectDetector

        det = StudyObjectDetector(
            model_path="models/best (3).pt",
            enabled=False,
        )
        frame = _load_image()
        assert det.detect(frame) == []

    def test_missing_file_degrades_gracefully(self):
        from core.study_detector import StudyObjectDetector

        det = StudyObjectDetector(model_path="models/does-not-exist.pt")
        frame = _load_image()
        assert det.detect(frame) == []
        info = det.model_info
        assert info["loaded"] is False
        assert info["available"] is False


# ---------------------------------------------------------------------------
# 4. Experimental ResNet18 behavior classifier
# ---------------------------------------------------------------------------

class TestBehaviorClassifier:
    def test_checkpoint_loads_with_saved_class_mapping(self, behavior_classifier):
        info = behavior_classifier.model_info
        assert info["loaded"] is True
        assert info["available"] is True
        assert info["experimental"] is True
        assert info["num_classes"] == 2
        assert info["classes"] == {
            "aggressive": 0, "non_aggressive": 1,
        }

    def test_classifies_frame_with_experimental_flag(self, behavior_classifier):
        frame = _load_image()
        behavior_classifier.set_tuning(interval=1)
        result = behavior_classifier.classify(frame)
        assert result is not None
        assert result["available"] is True
        assert result["experimental"] is True
        assert result["label"] in {"aggressive", "non_aggressive"}
        assert 0.0 <= result["confidence"] <= 1.0
        assert set(result["probabilities"]) == {"aggressive", "non_aggressive"}
        total = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 1e-3

    def test_interval_caching(self, behavior_classifier):
        frame = _load_image()
        behavior_classifier.set_tuning(interval=5)
        behavior_classifier._tick = 0
        first = behavior_classifier.classify(frame)      # tick 1 → inference
        behavior_classifier.classify(frame)              # cached
        cached = behavior_classifier.classify(frame)     # cached
        assert first == cached

    def test_disabled_returns_none(self, behavior_classifier):
        frame = _load_image()
        behavior_classifier.set_tuning(enabled=False)
        try:
            assert behavior_classifier.classify(frame) is None
        finally:
            behavior_classifier.set_tuning(enabled=True)

    def test_missing_checkpoint_degrades_gracefully(self):
        from core.behavior_classifier import BehaviorClassifier

        clf = BehaviorClassifier(model_path="models/missing-behavior.pth")
        frame = _load_image()
        assert clf.classify(frame) is None
        info = clf.model_info
        assert info["loaded"] is False
        assert info["available"] is False


# ---------------------------------------------------------------------------
# 5. Hybrid merge — duplicate suppression for study boxes
# ---------------------------------------------------------------------------

class TestHybridStudyMerge:
    def test_same_object_suppressed_across_models(self):
        from core.detector import Detection
        from core.hybrid_detector import HybridDetector

        base = Detection(100, 100, 300, 300, 0.90, 8, "laptop",
                         source_model="custom")
        study_same = Detection(102, 102, 298, 298, 0.80, 8, "Laptop",
                               source_model="study")
        study_new = Detection(400, 400, 500, 500, 0.75, 14, "Pen",
                              source_model="study")

        merged = HybridDetector._merge_detections(
            [base], [study_same, study_new]
        )
        names = [d.class_name for d in merged]
        # Duplicate laptop box dropped; genuinely new Pen box kept.
        assert names.count("Laptop") + names.count("laptop") == 1
        assert "Pen" in names
        assert len(merged) == 2

    def test_hybrid_detect_merges_all_sources(self, hybrid_detector):
        frame = _load_image()
        detections = hybrid_detector.detect(frame)
        assert isinstance(detections, list)
        for d in detections:
            assert d.source_model in ("custom", "study", "yolo-world")
        # Any study-source box must use a study class name.
        study_names = set(hybrid_detector.study._model_names.values())
        for d in detections:
            if d.source_model == "study":
                assert d.class_name in study_names

    def test_model_info_reports_study_side(self, hybrid_detector):
        info = hybrid_detector.model_info
        assert info["hybrid"] is True
        assert info["study"]["num_classes"] == 22
        assert info["study"]["loaded"] is True


# ---------------------------------------------------------------------------
# 6. Video-file inference (synthesised clip) and webcam probe
# ---------------------------------------------------------------------------

class TestVideoAndWebcamInference:
    def _make_clip(self, tmp_path, frames=10):
        img = _load_image()
        h, w = 360, 640
        resized = cv2.resize(img, (w, h))
        path = tmp_path / "test_clip.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h)
        )
        assert writer.isOpened()
        for _ in range(frames):
            writer.write(resized)
        writer.release()
        return path

    def test_video_file_pipeline(self, tmp_path, study_detector,
                                 behavior_classifier):
        clip = self._make_clip(tmp_path)
        cap = cv2.VideoCapture(str(clip))
        assert cap.isOpened()
        study_detector.set_tuning(interval=1)
        behavior_classifier.set_tuning(enabled=True, interval=1)
        read = 0
        behaviours = 0
        while read < 10:
            ok, frame = cap.read()
            if not ok:
                break
            read += 1
            dets = study_detector.detect(frame)
            assert isinstance(dets, list)
            result = behavior_classifier.classify(frame)
            if result and result.get("available"):
                behaviours += 1
                assert result["experimental"] is True
        cap.release()
        assert read == 10
        assert behaviours >= 1

    def test_webcam_probe_and_detection(self, study_detector):
        caps = []
        for flag in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            cap = cv2.VideoCapture(0, flag)
            if cap.isOpened() and cap.read()[0]:
                caps.append(cap)
            else:
                cap.release()
        cap = caps[0] if caps else cv2.VideoCapture(0)
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                pytest.skip("No readable webcam available on this machine")
            study_detector.set_tuning(interval=1)
            dets = study_detector.detect(frame)
            assert isinstance(dets, list)
        finally:
            cap.release()
            for extra in caps[1:]:
                extra.release()


# ---------------------------------------------------------------------------
# 7. MonitoringService integration of the experimental classifier
# ---------------------------------------------------------------------------

class _FakeDetector:
    """Minimal ObjectDetector stand-in for MonitoringService unit tests."""

    source_name = "fake"

    def __init__(self, detections):
        self._detections = detections
        self.confidence_threshold = 0.45
        self.classes_to_detect = None

    def detect(self, frame):
        return list(self._detections)

    def draw_detections(self, frame, detections, color=(0, 200, 0), thickness=2):
        return frame.copy()

    @property
    def model_info(self):
        return {"loaded": True, "path": "fake", "classes": {},
                "num_classes": 0, "mode": "all-classes"}


class TestMonitoringServiceIntegration:
    def _make_service(self, detector, classifier):
        from core.alerts import AlertManager
        from services.monitoring_service import MonitoringService

        events = []

        def save_event(**kwargs):
            events.append(kwargs)

        svc = MonitoringService(
            camera_id=999,
            camera_name="unit-test-camera",
            source="0",
            detector=detector,
            alert_manager=AlertManager(),
            save_event_callback=save_event,
            fps_limit=5,
            motion_events_enabled=False,
            behavior_classifier=classifier,
        )
        return svc, events

    def test_behavior_result_displayed_and_not_evented(self, behavior_classifier):
        from core.detector import Detection

        behavior_classifier.set_tuning(enabled=True, interval=1)
        behavior_classifier._tick = 0
        dets = [
            Detection(10, 10, 80, 180, 0.9, 0, "person", source_model="custom"),
            Detection(200, 200, 320, 320, 0.7, 8, "Pen", source_model="study"),
        ]
        svc, events = self._make_service(_FakeDetector(dets), behavior_classifier)
        frame = _load_image()
        annotated = svc._process_frame(frame)

        # Experimental result stored for the API, flagged experimental.
        result = svc.latest_behavior_result
        assert result is not None
        assert result["experimental"] is True
        assert result["label"] in {"aggressive", "non_aggressive"}

        # Person counting: 1 person, study Pen not counted as a person.
        assert svc.person_count == 1

        # Annotated frame produced and behaviour overlay source data kept.
        assert annotated.shape[:2] == frame.shape[:2]

        # The experimental classifier must not create events by itself.
        assert events == []
        svc.recorder.stop()

    def test_no_classifier_keeps_legacy_behaviour(self):
        from core.detector import Detection

        dets = [Detection(10, 10, 80, 180, 0.9, 0, "person", source_model="custom")]
        svc, events = self._make_service(_FakeDetector(dets), None)
        frame = _load_image()
        svc._process_frame(frame)
        assert svc.latest_behavior_result is None
        assert events == []
        svc.recorder.stop()


# ---------------------------------------------------------------------------
# 8. Flask endpoints (dashboard / settings / model APIs)
# ---------------------------------------------------------------------------

class TestAppEndpoints:
    def test_model_info_includes_study_and_behavior(self, authenticated_client):
        resp = authenticated_client.get("/api/model/info")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["loaded"] is True
        assert data["study"]["num_classes"] == 22
        assert data["study"]["classes"] or data["study"]["loaded"] is True
        assert data["behavior"]["experimental"] is True
        assert data["behavior"]["num_classes"] == 2

    def test_stats_include_study_objects_and_behavior(self, authenticated_client):
        resp = authenticated_client.get("/api/stats")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "study_objects_detected" in data
        assert data["study_objects_detected"] >= 0
        assert data["behavior_classifier"]["experimental"] is True

    def test_settings_page_renders_new_sections(self, authenticated_client):
        resp = authenticated_client.get("/settings")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "Study-Object Detection" in html
        assert "Behavior Classification (ResNet18)" in html
        assert "EXPERIMENTAL" in html
        assert 'name="study_enabled"' in html
        assert 'name="behavior_enabled"' in html

    def test_settings_post_toggles_models(self, authenticated_client):
        form = {
            "confidence_threshold": "0.30",
            "fps_limit": "15",
            "cooldown_seconds": "10",
            "motion_sensitivity": "40",
            "event_retention_days": "0",
            "rec_pre_buffer_sec": "5",
            "rec_post_event_sec": "10",
            "rec_max_duration_sec": "300",
            "motion_events_enabled": "on",
            "world_confidence": "0.20",
            "world_interval": "5",
            "world_classes": "pen,laptop",
            "study_enabled": "on",
            "study_confidence": "0.35",
            "study_interval": "5",
            "behavior_enabled": "on",
            "behavior_interval": "25",
        }
        resp = authenticated_client.post("/settings", data=form,
                                        follow_redirects=True)
        assert resp.status_code == 200
        from app import detector as app_detector, behavior_classifier as app_clf
        assert app_detector.study.enabled is True
        assert app_detector.study.confidence_threshold == pytest.approx(0.35)
        assert app_clf.enabled is True
        assert app_clf.interval == 25

    def test_dashboard_renders(self, authenticated_client):
        resp = authenticated_client.get("/dashboard")
        assert resp.status_code == 200

    def test_cameras_status_shape(self, authenticated_client):
        resp = authenticated_client.get("/api/cameras/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data, dict)

    def test_detection_history_endpoint(self, authenticated_client):
        resp = authenticated_client.get("/api/detections/history?limit=5")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "detections" in data

    def test_camera_status_includes_behavior_field(self, authenticated_client):
        resp = authenticated_client.get("/cameras/999/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["behavior"]["experimental"] is True
        assert "result" in data["behavior"]
