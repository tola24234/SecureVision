"""
Tests for zone geometry logic (ZoneManager and point_in_polygon).
No OpenCV video capture or model loading is required.
"""

import pytest
from core.zones import Zone, ZoneManager

# A simple rectangular zone for all tests
RECT_ZONE = [(100, 100), (500, 100), (500, 400), (100, 400)]


@pytest.fixture
def manager():
    zm = ZoneManager()
    zm.add_zone(Zone(zone_id=1, name="Test Zone", polygon=RECT_ZONE, camera_id=1))
    return zm


class TestPointInPolygon:
    def test_inside_center(self):
        assert ZoneManager.point_in_polygon((300, 250), RECT_ZONE) is True

    def test_outside_left(self):
        assert ZoneManager.point_in_polygon((50, 250), RECT_ZONE) is False

    def test_outside_above(self):
        assert ZoneManager.point_in_polygon((300, 50), RECT_ZONE) is False

    def test_outside_right(self):
        assert ZoneManager.point_in_polygon((600, 250), RECT_ZONE) is False

    def test_outside_below(self):
        assert ZoneManager.point_in_polygon((300, 450), RECT_ZONE) is False

    def test_on_top_edge(self):
        # On the boundary: should return True (>= 0 from pointPolygonTest)
        assert ZoneManager.point_in_polygon((300, 100), RECT_ZONE) is True

    def test_on_corner(self):
        assert ZoneManager.point_in_polygon((100, 100), RECT_ZONE) is True

    def test_degenerate_polygon_too_few_points(self):
        # A "polygon" with only 2 points is invalid
        assert ZoneManager.point_in_polygon((100, 100), [(0, 0), (100, 100)]) is False


class TestZoneManager:
    def test_add_and_list(self, manager):
        zones = manager.list_zones()
        assert len(zones) == 1
        assert zones[0].name == "Test Zone"

    def test_list_by_camera(self, manager):
        assert len(manager.list_zones(camera_id=1)) == 1
        assert len(manager.list_zones(camera_id=99)) == 0

    def test_remove_zone(self, manager):
        manager.remove_zone(1)
        assert manager.list_zones() == []

    def test_check_point_inside_returns_zone(self, manager):
        triggered = manager.check_point_all_zones((300, 250), camera_id=1)
        assert len(triggered) == 1
        assert triggered[0].name == "Test Zone"

    def test_check_point_outside_returns_empty(self, manager):
        triggered = manager.check_point_all_zones((50, 50), camera_id=1)
        assert triggered == []

    def test_disabled_zone_not_triggered(self, manager):
        manager.get_zone(1).enabled = False
        triggered = manager.check_point_all_zones((300, 250), camera_id=1)
        assert triggered == []

    def test_zone_to_json_round_trip(self):
        zone = Zone(zone_id=2, name="JSON Zone", polygon=RECT_ZONE)
        json_str = zone.to_json()
        restored = Zone.polygon_from_json(json_str)
        assert restored == RECT_ZONE

    def test_multiple_zones(self):
        zm = ZoneManager()
        zm.add_zone(Zone(zone_id=1, name="Zone A", polygon=RECT_ZONE, camera_id=1))
        small_zone = [(200, 150), (300, 150), (300, 250), (200, 250)]
        zm.add_zone(Zone(zone_id=2, name="Zone B", polygon=small_zone, camera_id=1))
        # Point inside both zones
        triggered = zm.check_point_all_zones((250, 200), camera_id=1)
        names = {z.name for z in triggered}
        assert names == {"Zone A", "Zone B"}
