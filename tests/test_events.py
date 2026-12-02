"""
Tests for EventEngine: cooldown, zone-entry events, and de-duplication.
"""

import time
from datetime import datetime

import pytest
from core.detector import Detection
from core.event_engine import EventEngine
from core.zones import Zone, ZoneManager

RECT_ZONE = [(100, 100), (500, 100), (500, 400), (100, 400)]

CAMERA_ID = 1


@pytest.fixture
def engine():
    zm = ZoneManager()
    zm.add_zone(Zone(zone_id=1, name="Restricted", polygon=RECT_ZONE, camera_id=CAMERA_ID))
    return EventEngine(zm, cooldown_seconds=5)


def make_detection(x1=200, y1=100, x2=300, y2=350, conf=0.8):
    """Create a Detection whose foot point (250, 350) is inside the rectangle."""
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf)


class TestEventEngine:
    def test_zone_entry_creates_event(self, engine):
        det = make_detection()
        events = engine.process([det], CAMERA_ID)
        assert len(events) == 1
        event = events[0]
        assert event.event_type == "zone_entry"
        assert event.camera_id == CAMERA_ID
        assert event.zone_name == "Restricted"
        assert 0.7 < event.confidence <= 1.0

    def test_outside_zone_no_event(self, engine):
        # foot point at (50, 400) is outside the rectangle
        det = Detection(x1=0, y1=100, x2=100, y2=400, confidence=0.9)
        events = engine.process([det], CAMERA_ID)
        assert events == []

    def test_cooldown_prevents_duplicate(self, engine):
        det = make_detection()
        events1 = engine.process([det], CAMERA_ID)
        events2 = engine.process([det], CAMERA_ID)
        assert len(events1) == 1
        assert len(events2) == 0  # suppressed by cooldown

    def test_cooldown_resets_after_expiry(self, engine):
        engine.cooldown_seconds = 0   # effectively no cooldown
        det = make_detection()
        events1 = engine.process([det], CAMERA_ID)
        # Let the cooldown expire (0 seconds)
        time.sleep(0.05)
        events2 = engine.process([det], CAMERA_ID)
        assert len(events1) == 1
        assert len(events2) == 1

    def test_reset_cooldown_allows_immediate_event(self, engine):
        det = make_detection()
        engine.process([det], CAMERA_ID)
        engine.reset_cooldown(CAMERA_ID, 1)
        events = engine.process([det], CAMERA_ID)
        assert len(events) == 1

    def test_no_detections_no_events(self, engine):
        assert engine.process([], CAMERA_ID) == []

    def test_event_description_contains_zone_name(self, engine):
        det = make_detection()
        events = engine.process([det], CAMERA_ID)
        assert "Restricted" in events[0].description

    def test_event_timestamp_is_set(self, engine):
        now = datetime(2026, 1, 15, 12, 0, 0)
        det = make_detection()
        events = engine.process([det], CAMERA_ID, frame_time=now)
        assert events[0].timestamp == now
