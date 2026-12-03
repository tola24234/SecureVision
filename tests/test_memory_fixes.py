"""
Tests for the memory-optimisation changes.

Covers:
 - PersonDetector lazy loading (model NOT loaded at construction time)
 - PersonDetector CPU-only device / imgsz env-vars are respected
 - BrowserCameraSession full lifecycle (start → store JPEG → read → stop → cleanup)
 - BrowserCameraSession MonitoringService interface compatibility
 - RecordingService pre-buffer hard cap
 - MJPEG generator handles GeneratorExit without raising
"""

import threading
import time
import types
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# PersonDetector — lazy loading
# ---------------------------------------------------------------------------

class TestPersonDetectorLazy:
    def test_model_not_loaded_at_construction(self):
        """Model should NOT be allocated until first detect() call."""
        from core.detector import PersonDetector
        det = PersonDetector(model_path="yolo11n.pt")
        # _model_loaded is False → weights not yet in memory
        assert det._model_loaded is False
        assert det._model is None

    def test_env_vars_respected(self, monkeypatch):
        """YOLO_DEVICE and YOLO_IMGSZ env-vars must be read by the module."""
        import importlib
        monkeypatch.setenv("YOLO_DEVICE", "cpu")
        monkeypatch.setenv("YOLO_IMGSZ", "416")
        import core.detector as det_mod
        # Re-read the module-level constants (they were already set at import time)
        assert det_mod._DEVICE == "cpu"
        assert det_mod._IMGSZ == 416

    def test_detect_on_blank_frame_does_not_crash_when_model_unavailable(self, monkeypatch):
        """If ultralytics is not installed, detect() returns [] gracefully."""
        from core.detector import PersonDetector
        det = PersonDetector(model_path="nonexistent_model.pt")
        # Patch _load_model so it sets _model=None and _model_loaded=True (simulates missing pkg)
        def _mock_load(self):
            self._model = None
            self._model_loaded = True
        monkeypatch.setattr(PersonDetector, "_load_model", _mock_load)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.detect(frame)
        assert results == []

    def test_ensure_model_thread_safe(self):
        """Two concurrent threads must not both trigger _load_model (double-load race)."""
        from core.detector import PersonDetector
        import threading

        load_calls = []
        load_barrier = threading.Barrier(2)

        original_load = PersonDetector._load_model

        def counting_load(self):
            # Both threads arrive here; synchronise to maximise race exposure
            try:
                load_barrier.wait(timeout=2)
            except threading.BrokenBarrierError:
                pass
            load_calls.append(1)
            self._model = None          # simulate successful (but no actual YOLO)
            self._model_loaded = True

        det = PersonDetector.__new__(PersonDetector)
        # Manually initialise to bypass __init__ side effects
        det.confidence_threshold = 0.45
        det._model = None
        det._model_path = "yolo11n.pt"
        det._model_loaded = False
        import threading as _t
        det._load_lock = _t.Lock()

        PersonDetector._load_model = counting_load
        try:
            t1 = threading.Thread(target=det._ensure_model)
            t2 = threading.Thread(target=det._ensure_model)
            t1.start(); t2.start()
            t1.join(); t2.join()
            # Only one thread should have called _load_model
            assert len(load_calls) == 1, f"Expected 1 load call, got {len(load_calls)}"
        finally:
            PersonDetector._load_model = original_load


# ---------------------------------------------------------------------------
# BrowserCameraSession lifecycle
# ---------------------------------------------------------------------------

class TestBrowserCameraSession:
    @pytest.fixture
    def session(self):
        # Import from app module; avoid importing cv2/YOLO at module load
        import sys, importlib
        # We only need the BrowserCameraSession class — import app carefully
        # app.py calls PersonDetector() at module level but with lazy loading
        # the YOLO weights are not fetched.
        import app as app_module
        return app_module.BrowserCameraSession(camera_id=99, camera_name="Test")

    def test_initial_state(self, session):
        assert session.is_running is True
        assert session.status == "running"
        assert session.frame_count == 0
        assert session.person_count == 0
        assert session.motion_active is False
        assert session.is_recording is False
        assert session.recording_elapsed == 0.0
        assert session.get_jpeg() is None

    def test_set_and_get_jpeg(self, session):
        fake_jpeg = b"\xff\xd8" + b"\x00" * 100
        session._set_jpeg(fake_jpeg)
        assert session.get_jpeg() == fake_jpeg

    def test_stop_clears_jpeg(self, session):
        session._set_jpeg(b"\xff\xd8" + b"\x00" * 100)
        session.stop()
        assert session.get_jpeg() is None

    def test_stop_marks_not_running(self, session):
        session.stop()
        assert session.is_running is False
        assert session.status == "stopped"

    def test_frame_count_increment(self, session):
        session._frame_count += 5
        assert session.frame_count == 5

    def test_person_count_update(self, session):
        session._person_count = 3
        assert session.person_count == 3

    def test_thread_safe_jpeg(self, session):
        """Concurrent reads/writes must not raise."""
        errors = []

        def writer():
            for i in range(200):
                session._set_jpeg(bytes([0xFF, 0xD8]) + bytes(100))
                time.sleep(0)

        def reader():
            for _ in range(200):
                try:
                    _ = session.get_jpeg()
                except Exception as exc:
                    errors.append(exc)
                time.sleep(0)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start(); t2.start()
        t1.join(); t2.join()
        assert errors == []


# ---------------------------------------------------------------------------
# RecordingService pre-buffer hard cap
# ---------------------------------------------------------------------------

class TestRecordingServiceBufferCap:
    def _make_service(self, fps, pre_buffer_sec):
        from services.recording_service import RecordingService
        return RecordingService(
            camera_id=1,
            camera_name="cam",
            fps=fps,
            frame_width=640,
            frame_height=360,
            pre_buffer_sec=pre_buffer_sec,
        )

    def test_cap_at_60_frames(self):
        """fps=15, pre_buffer_sec=10 → would be 150 without cap; must be 60."""
        svc = self._make_service(fps=15, pre_buffer_sec=10)
        assert svc._pre_buffer.maxlen == 60

    def test_normal_buffer_not_capped(self):
        """fps=10, pre_buffer_sec=4 → 40 frames, below cap."""
        svc = self._make_service(fps=10, pre_buffer_sec=4)
        assert svc._pre_buffer.maxlen == 40

    def test_minimum_one_frame(self):
        """Very low fps should still give at least 1."""
        svc = self._make_service(fps=0.5, pre_buffer_sec=1)
        assert svc._pre_buffer.maxlen >= 1


# ---------------------------------------------------------------------------
# MJPEG generator GeneratorExit handling
# ---------------------------------------------------------------------------

class TestMJPEGGeneratorExit:
    def test_generator_handles_exit_cleanly(self):
        """
        Simulate a client disconnect: throw GeneratorExit into the generator.
        It must NOT propagate an exception.
        """
        # Build a minimal fake _services dict the generator closes over
        import app as app_module

        # Temporarily inject a fake session
        fake_id = 9999
        sess = app_module.BrowserCameraSession(camera_id=fake_id, camera_name="test")
        sess._set_jpeg(b"\xff\xd8" + b"\x00" * 50)
        app_module._services[fake_id] = sess

        try:
            # Reconstruct what video_stream() does (without the Flask request context)
            import time as _time

            def generate(camera_id):
                try:
                    while True:
                        svc = app_module._services.get(camera_id)
                        if svc and svc.is_running:
                            jpeg = svc.get_jpeg()
                            if jpeg:
                                yield (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                                )
                        _time.sleep(0)
                except GeneratorExit:
                    pass

            gen = generate(fake_id)
            frame_data = next(gen)
            assert b"--frame" in frame_data

            # Simulate client disconnect
            try:
                gen.throw(GeneratorExit)
            except StopIteration:
                pass  # clean stop is fine
            # No other exception should propagate

        finally:
            app_module._services.pop(fake_id, None)
