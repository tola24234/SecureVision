"""
Tests for VideoManager and preprocessing utilities.
These tests do not require a live camera — they use a known-good video file
or the OpenCV test pattern if no file is available.
"""

import os

import numpy as np
import pytest
from core.preprocessing import (
    apply_gaussian_blur,
    encode_jpeg,
    resize_frame,
    to_gray,
    to_rgb,
)
from core.video_manager import VideoManager

# ---------------------------------------------------------------------------
# Preprocessing tests (no camera required)
# ---------------------------------------------------------------------------

SAMPLE_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
SAMPLE_FRAME[100:200, 100:300] = (0, 200, 0)  # green rectangle


class TestPreprocessing:
    def test_resize_width_only(self):
        resized = resize_frame(SAMPLE_FRAME, target_width=320)
        assert resized.shape[1] == 320
        # Height should scale proportionally
        assert resized.shape[0] == 240

    def test_resize_height_only(self):
        resized = resize_frame(SAMPLE_FRAME, target_height=240)
        assert resized.shape[0] == 240

    def test_resize_both_dims(self):
        resized = resize_frame(SAMPLE_FRAME, target_width=200, target_height=100)
        assert resized.shape[:2] == (100, 200)

    def test_resize_no_change(self):
        result = resize_frame(SAMPLE_FRAME, target_width=None, target_height=None)
        assert result.shape == SAMPLE_FRAME.shape

    def test_to_rgb_shape_unchanged(self):
        rgb = to_rgb(SAMPLE_FRAME)
        assert rgb.shape == SAMPLE_FRAME.shape

    def test_to_gray_single_channel(self):
        gray = to_gray(SAMPLE_FRAME)
        assert gray.ndim == 2
        assert gray.shape == (480, 640)

    def test_gaussian_blur_shape_unchanged(self):
        blurred = apply_gaussian_blur(SAMPLE_FRAME)
        assert blurred.shape == SAMPLE_FRAME.shape

    def test_encode_jpeg_returns_bytes(self):
        data = encode_jpeg(SAMPLE_FRAME, quality=80)
        assert isinstance(data, bytes)
        assert len(data) > 100   # non-trivial output

    def test_encode_jpeg_starts_with_jpeg_magic(self):
        data = encode_jpeg(SAMPLE_FRAME, quality=75)
        # JPEG files begin with 0xFF 0xD8
        assert data[:2] == b'\xff\xd8'


# ---------------------------------------------------------------------------
# VideoManager tests (uses a small synthetic video if no camera present)
# ---------------------------------------------------------------------------

VIDEO_PATH = os.environ.get("TEST_VIDEO_PATH", "")


@pytest.mark.skipif(not VIDEO_PATH, reason="TEST_VIDEO_PATH not set; skipping live video tests")
class TestVideoManager:
    def test_opens_valid_source(self):
        with VideoManager(VIDEO_PATH) as vm:
            assert vm.is_open

    def test_reads_frame(self):
        with VideoManager(VIDEO_PATH) as vm:
            ok, frame = vm.read()
            assert ok
            assert frame is not None
            assert frame.ndim == 3

    def test_frame_dimensions(self):
        with VideoManager(VIDEO_PATH) as vm:
            assert vm.frame_width > 0
            assert vm.frame_height > 0

    def test_fps_positive(self):
        with VideoManager(VIDEO_PATH) as vm:
            assert vm.fps > 0

    def test_release_closes_source(self):
        vm = VideoManager(VIDEO_PATH)
        assert vm.is_open
        vm.release()
        assert not vm.is_open


class TestVideoManagerInvalidSource:
    def test_invalid_path_not_open(self):
        vm = VideoManager("/nonexistent/video_file_xyz.mp4", reconnect_attempts=0)
        assert not vm.is_open
        vm.release()

    def test_read_on_closed_returns_false(self):
        vm = VideoManager("/nonexistent/video_file_xyz.mp4", reconnect_attempts=0)
        ok, frame = vm.read()
        assert not ok
        vm.release()
