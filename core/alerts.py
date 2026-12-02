"""
AlertManager — maintains a bounded in-memory queue of recent alerts
so the dashboard can display them without a database round-trip.
"""

import logging
import threading
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List

from .event_engine import Event

logger = logging.getLogger(__name__)

MAX_ALERTS = 200  # keep at most this many alerts in memory


class AlertManager:
    """Thread-safe alert queue."""

    def __init__(self, max_alerts: int = MAX_ALERTS) -> None:
        self._alerts: Deque[Dict] = deque(maxlen=max_alerts)
        self._lock = threading.Lock()

    def push(self, event: Event) -> None:
        """Convert an Event to an alert dict and append it to the queue."""
        alert = {
            "id": id(event),  # lightweight identifier for display
            "camera_id": event.camera_id,
            "event_type": event.event_type,
            "timestamp": event.timestamp.isoformat(timespec="seconds"),
            "confidence": round(event.confidence, 3),
            "zone_name": event.zone_name,
            "zone_id": event.zone_id,
            "description": event.description,
        }
        with self._lock:
            self._alerts.appendleft(alert)
        logger.debug("Alert queued: %s", alert["description"])

    def recent(self, limit: int = 20) -> List[Dict]:
        """Return the most recent alerts (newest first)."""
        with self._lock:
            return list(self._alerts)[:limit]

    def clear(self) -> None:
        with self._lock:
            self._alerts.clear()
