"""
ZoneManager — loads, stores, and tests restricted-area polygons.

Each zone is represented as a list of (x, y) integer coordinate pairs that
form a closed polygon in image space.  The manager checks whether a given
point falls inside any active zone.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Point = Tuple[int, int]
Polygon = List[Point]


@dataclass
class Zone:
    """A single restricted area polygon."""

    zone_id: int
    name: str
    polygon: Polygon  # list of (x, y) tuples
    enabled: bool = True
    camera_id: Optional[int] = None

    def to_numpy(self) -> np.ndarray:
        return np.array(self.polygon, dtype=np.int32)

    def to_json(self) -> str:
        return json.dumps(self.polygon)

    @staticmethod
    def polygon_from_json(json_str: str) -> Polygon:
        data = json.loads(json_str)
        return [(int(pt[0]), int(pt[1])) for pt in data]


class ZoneManager:
    """
    Manages a collection of Zone objects and answers point-in-polygon queries.
    """

    def __init__(self) -> None:
        self._zones: Dict[int, Zone] = {}

    # ------------------------------------------------------------------
    # Zone CRUD
    # ------------------------------------------------------------------

    def add_zone(self, zone: Zone) -> None:
        self._zones[zone.zone_id] = zone
        logger.info("Zone '%s' (id=%d) added.", zone.name, zone.zone_id)

    def remove_zone(self, zone_id: int) -> None:
        self._zones.pop(zone_id, None)

    def get_zone(self, zone_id: int) -> Optional[Zone]:
        return self._zones.get(zone_id)

    def list_zones(self, camera_id: Optional[int] = None) -> List[Zone]:
        zones = list(self._zones.values())
        if camera_id is not None:
            zones = [z for z in zones if z.camera_id == camera_id]
        return zones

    def clear(self) -> None:
        self._zones.clear()

    # ------------------------------------------------------------------
    # Point-in-polygon tests
    # ------------------------------------------------------------------

    @staticmethod
    def point_in_polygon(point: Point, polygon: Polygon) -> bool:
        """
        Return True if point (x, y) is inside the polygon.
        Uses cv2.pointPolygonTest (returns >= 0 for inside or on boundary).
        """
        if len(polygon) < 3:
            return False
        poly_arr = np.array(polygon, dtype=np.int32)
        result = cv2.pointPolygonTest(
            poly_arr, (float(point[0]), float(point[1])), False
        )
        return result >= 0

    def check_point_all_zones(
        self, point: Point, camera_id: Optional[int] = None
    ) -> List[Zone]:
        """
        Return every enabled zone that contains the given point.
        Optionally restrict to zones belonging to camera_id.
        """
        triggered: List[Zone] = []
        for zone in self.list_zones(camera_id=camera_id):
            if not zone.enabled:
                continue
            if self.point_in_polygon(point, zone.polygon):
                triggered.append(zone)
        return triggered

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def draw_zones(
        self,
        frame: np.ndarray,
        camera_id: Optional[int] = None,
        active_color=(0, 0, 255),
        inactive_color=(128, 128, 128),
        alpha: float = 0.25,
    ) -> np.ndarray:
        """
        Draw all zones as semi-transparent filled polygons on a copy of the frame.
        Active (enabled) zones use active_color; disabled zones use inactive_color.
        """
        overlay = frame.copy()
        for zone in self.list_zones(camera_id=camera_id):
            if len(zone.polygon) < 3:
                continue
            pts = zone.to_numpy().reshape((-1, 1, 2))
            color = active_color if zone.enabled else inactive_color
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
            # Label the zone near its centroid
            cx = int(np.mean([p[0] for p in zone.polygon]))
            cy = int(np.mean([p[1] for p in zone.polygon]))
            cv2.putText(
                overlay,
                zone.name,
                (cx - 30, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
