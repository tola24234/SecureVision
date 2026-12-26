"""
EventEngine — applies zone-entry rules, manages cooldown, and produces
structured event records.

The engine does not make security conclusions; it records observable
events (person detected inside configured restricted zone) for a human
operator to review.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .detector import Detection
from .zones import Zone, ZoneManager

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """An observable event produced by the event engine."""

    camera_id: int
    event_type: str          # e.g. "zone_entry"
    timestamp: datetime
    confidence: float
    zone_name: str
    zone_id: int
    description: str
    # Foot point that triggered the event
    point_x: int
    point_y: int


class EventEngine:
    """
    Applies event rules to a list of detections and returns new Event objects.

    Parameters
    ----------
    zone_manager:
        ZoneManager instance with loaded zones.
    cooldown_seconds:
        Minimum seconds between consecutive events for the same (camera, zone).
    """

    def __init__(
        self,
        zone_manager: ZoneManager,
        cooldown_seconds: int = 10,
    ) -> None:
        self.zone_manager = zone_manager
        self.cooldown_seconds = cooldown_seconds
        # Maps (camera_id, zone_id) -> last event timestamp (epoch seconds)
        self._last_event: Dict[Tuple[int, int], float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        detections: List[Detection],
        camera_id: int,
        frame_time: Optional[datetime] = None,
    ) -> List[Event]:
        """
        Evaluate all detections against configured zones.

        Returns a list of new Event objects (may be empty).
        """
        now = frame_time or datetime.now()
        new_events: List[Event] = []

        for det in detections:
            foot = det.foot_point
            triggered_zones = self.zone_manager.check_point_all_zones(
                foot, camera_id=camera_id
            )
            for zone in triggered_zones:
                if self._is_on_cooldown(camera_id, zone.zone_id):
                    continue
                event = Event(
                    camera_id=camera_id,
                    event_type="zone_entry",
                    timestamp=now,
                    confidence=det.confidence,
                    zone_name=zone.name,
                    zone_id=zone.zone_id,
                    description=(
                        f"{det.class_name.capitalize()} detected inside restricted zone "
                        f"'{zone.name}' (confidence {det.confidence:.2f})."
                    ),
                    point_x=foot[0],
                    point_y=foot[1],
                )
                new_events.append(event)
                self._record_event(camera_id, zone.zone_id)
                logger.info(
                    "Event: camera=%d zone='%s' confidence=%.2f",
                    camera_id,
                    zone.name,
                    det.confidence,
                )

        return new_events

    def reset_cooldown(self, camera_id: int, zone_id: int) -> None:
        self._last_event.pop((camera_id, zone_id), None)

    def reset_all_cooldowns(self) -> None:
        self._last_event.clear()

    # ------------------------------------------------------------------
    # Cooldown helpers
    # ------------------------------------------------------------------

    def _is_on_cooldown(self, camera_id: int, zone_id: int) -> bool:
        last = self._last_event.get((camera_id, zone_id))
        if last is None:
            return False
        return (time.time() - last) < self.cooldown_seconds

    def _record_event(self, camera_id: int, zone_id: int) -> None:
        self._last_event[(camera_id, zone_id)] = time.time()
