"""
Database initialization and helper functions.
"""

import logging
from datetime import datetime
from typing import List, Optional

from .models import (
    Camera,
    EventRecord,
    ObjectDetectionRecord,
    Recording,
    RestrictedZone,
    SystemSetting,
    User,
    db,
)

logger = logging.getLogger(__name__)


def init_db(app) -> None:
    """Create all tables and seed default data if the database is empty."""
    db.init_app(app)
    with app.app_context():
        db.create_all()
        _seed_defaults()
        logger.info("Database initialised.")


def _seed_defaults() -> None:
    """Create a default admin account and sample camera if none exist."""
    if User.query.count() == 0:
        admin = User(username="admin", role="admin")
        admin.set_password("admin123")
        db.session.add(admin)
        logger.info("Default admin user created (username=admin, password=admin123).")

    if Camera.query.count() == 0:
        cam = Camera(
            name="Sample Camera",
            source="0",
            location_label="Default webcam",
            enabled=True,
        )
        db.session.add(cam)

    db.session.commit()


# ------------------------------------------------------------------
# Event helpers
# ------------------------------------------------------------------

def save_event(
    camera_id: int,
    event_type: str,
    timestamp: datetime,
    confidence: float,
    zone_name: str,
    zone_id: int,
    description: str,
) -> EventRecord:
    record = EventRecord(
        camera_id=camera_id,
        event_type=event_type,
        timestamp=timestamp,
        confidence=confidence,
        zone_name=zone_name,
        zone_id=zone_id,
        description=description,
    )
    db.session.add(record)
    db.session.commit()
    return record


def get_events(
    camera_id: Optional[int] = None,
    event_type: Optional[str] = None,
    reviewed: Optional[bool] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    limit: int = 25,
    offset: int = 0,
) -> List[EventRecord]:
    query = EventRecord.query.order_by(EventRecord.timestamp.desc())
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    if event_type:
        query = query.filter_by(event_type=event_type)
    if reviewed is not None:
        query = query.filter_by(reviewed_status=reviewed)
    if date_from is not None:
        query = query.filter(EventRecord.timestamp >= date_from)
    if date_to is not None:
        query = query.filter(EventRecord.timestamp <= date_to)
    return query.offset(offset).limit(limit).all()


def count_events(
    camera_id: Optional[int] = None,
    event_type: Optional[str] = None,
    reviewed: Optional[bool] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> int:
    query = EventRecord.query
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    if event_type:
        query = query.filter_by(event_type=event_type)
    if reviewed is not None:
        query = query.filter_by(reviewed_status=reviewed)
    if date_from is not None:
        query = query.filter(EventRecord.timestamp >= date_from)
    if date_to is not None:
        query = query.filter(EventRecord.timestamp <= date_to)
    return query.count()


def mark_reviewed(event_id: int, notes: str = "") -> Optional[EventRecord]:
    record = db.session.get(EventRecord, event_id)
    if record:
        record.reviewed_status = True
        record.notes = notes
        db.session.commit()
    return record


def delete_event(event_id: int) -> bool:
    record = db.session.get(EventRecord, event_id)
    if record:
        db.session.delete(record)
        db.session.commit()
        return True
    return False


def delete_events_before(cutoff: datetime) -> int:
    deleted = EventRecord.query.filter(EventRecord.timestamp < cutoff).delete()
    db.session.commit()
    return deleted


# ------------------------------------------------------------------
# Object detection history (hybrid pipeline)
# ------------------------------------------------------------------

def save_detection_rows(
    camera_id: int,
    detections,
    timestamp: Optional[datetime] = None,
) -> int:
    """
    Persist one row per Detection in a single commit.

    Called from the monitoring thread via the app-context callback; any
    failure is swallowed by the caller so camera sessions never crash.
    """
    ts = timestamp or datetime.utcnow()
    rows = []
    for d in detections:
        rows.append(ObjectDetectionRecord(
            camera_id=camera_id,
            class_name=str(getattr(d, "class_name", "object"))[:128],
            class_id=int(getattr(d, "class_id", 0) or 0),
            confidence=float(getattr(d, "confidence", 0.0) or 0.0),
            source_model=str(getattr(d, "source_model", "yolo11n"))[:32],
            bbox_x1=int(getattr(d, "x1", 0) or 0),
            bbox_y1=int(getattr(d, "y1", 0) or 0),
            bbox_x2=int(getattr(d, "x2", 0) or 0),
            bbox_y2=int(getattr(d, "y2", 0) or 0),
            timestamp=ts,
        ))
    if rows:
        db.session.add_all(rows)
        db.session.commit()
    return len(rows)


def get_recent_detections(
    camera_id: Optional[int] = None,
    limit: int = 100,
) -> List[ObjectDetectionRecord]:
    query = ObjectDetectionRecord.query.order_by(ObjectDetectionRecord.timestamp.desc())
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    return query.limit(max(1, min(limit, 500))).all()


def count_detection_rows(camera_id: Optional[int] = None) -> int:
    query = ObjectDetectionRecord.query
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    return query.count()


# ------------------------------------------------------------------
# Camera helpers
# ------------------------------------------------------------------

def get_all_cameras() -> List[Camera]:
    return Camera.query.filter_by(enabled=True).all()


def get_camera(camera_id: int) -> Optional[Camera]:
    return db.session.get(Camera, camera_id)


def create_camera(name: str, source: str, location_label: str = "") -> Camera:
    cam = Camera(name=name, source=source, location_label=location_label)
    db.session.add(cam)
    db.session.commit()
    return cam


def update_camera(camera_id: int, **kwargs) -> Optional[Camera]:
    cam = db.session.get(Camera, camera_id)
    if cam:
        for key, val in kwargs.items():
            if hasattr(cam, key):
                setattr(cam, key, val)
        db.session.commit()
    return cam


def disable_camera(camera_id: int) -> bool:
    cam = db.session.get(Camera, camera_id)
    if cam:
        cam.enabled = False
        db.session.commit()
        return True
    return False


# ------------------------------------------------------------------
# Zone helpers
# ------------------------------------------------------------------

def get_zones_for_camera(camera_id: int) -> List[RestrictedZone]:
    return RestrictedZone.query.filter_by(camera_id=camera_id, enabled=True).all()


def save_zone(camera_id: int, name: str, polygon_json: str) -> RestrictedZone:
    zone = RestrictedZone(camera_id=camera_id, name=name, polygon_json=polygon_json)
    db.session.add(zone)
    db.session.commit()
    return zone


def delete_zone(zone_id: int) -> bool:
    zone = db.session.get(RestrictedZone, zone_id)
    if zone:
        db.session.delete(zone)
        db.session.commit()
        return True
    return False


# ------------------------------------------------------------------
# Settings helpers
# ------------------------------------------------------------------

def get_setting(key: str, default: str = "") -> str:
    setting = SystemSetting.query.filter_by(setting_key=key).first()
    return setting.setting_value if setting else default


def set_setting(key: str, value: str) -> None:
    setting = SystemSetting.query.filter_by(setting_key=key).first()
    if setting:
        setting.setting_value = value
    else:
        setting = SystemSetting(setting_key=key, setting_value=value)
        db.session.add(setting)
    db.session.commit()


# ------------------------------------------------------------------
# Recording helpers
# ------------------------------------------------------------------

def save_recording(
    camera_id: int,
    trigger: str,
    event_type: str,
    filename: str,
    started_at: datetime,
) -> Recording:
    rec = Recording(
        camera_id=camera_id,
        trigger=trigger,
        event_type=event_type,
        filename=filename,
        started_at=started_at,
    )
    db.session.add(rec)
    db.session.commit()
    return rec


def finish_recording(
    recording_id: int,
    ended_at: datetime,
    duration_seconds: float,
    thumbnail: str,
    file_size_bytes: int,
) -> Optional[Recording]:
    rec = db.session.get(Recording, recording_id)
    if rec:
        rec.ended_at = ended_at
        rec.duration_seconds = duration_seconds
        rec.thumbnail = thumbnail
        rec.file_size_bytes = file_size_bytes
        db.session.commit()
    return rec


def get_recordings(
    camera_id: Optional[int] = None,
    trigger: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[Recording]:
    query = Recording.query.order_by(Recording.started_at.desc())
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    if trigger:
        query = query.filter_by(trigger=trigger)
    return query.offset(offset).limit(limit).all()


def count_recordings(
    camera_id: Optional[int] = None,
    trigger: Optional[str] = None,
) -> int:
    query = Recording.query
    if camera_id is not None:
        query = query.filter_by(camera_id=camera_id)
    if trigger:
        query = query.filter_by(trigger=trigger)
    return query.count()


def get_recording(recording_id: int) -> Optional[Recording]:
    return db.session.get(Recording, recording_id)


def delete_recording_record(recording_id: int) -> Optional[Recording]:
    """Remove the DB row; the caller must delete the file."""
    rec = db.session.get(Recording, recording_id)
    if rec:
        db.session.delete(rec)
        db.session.commit()
    return rec


# ------------------------------------------------------------------
# Database backup / restore helpers
# ------------------------------------------------------------------

import sqlite3
import shutil
from pathlib import Path as _Path

BACKUPS_DIR = _Path(__file__).parent.parent / "backups"
BACKUPS_DIR.mkdir(exist_ok=True)


def _db_file_path(app) -> _Path:
    """Return the absolute path to the SQLite file used by this Flask app."""
    uri = app.config.get("SQLALCHEMY_DATABASE_URI", "")
    # e.g. "sqlite:///security_monitoring.db"  (relative → instance folder)
    #      "sqlite:////abs/path/to/file.db"    (absolute)
    if uri.startswith("sqlite:///"):
        rel = uri[len("sqlite:///"):]
        if _Path(rel).is_absolute():
            return _Path(rel)
        # Flask puts the DB in the instance folder
        return _Path(app.instance_path) / rel
    return _Path(app.instance_path) / "security_monitoring.db"


def create_backup(app) -> dict:
    """
    Create a hot backup using SQLite's online backup API.
    Returns {"ok": True, "filename": "...", "size": N} or {"ok": False, "error": "..."}.
    """
    try:
        src_path = _db_file_path(app)
        if not src_path.exists():
            return {"ok": False, "error": f"Database file not found: {src_path}"}

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        dest_name = f"backup_{ts}.db"
        dest_path = BACKUPS_DIR / dest_name

        # Use SQLite's safe online backup API — works even with concurrent writes
        src_conn  = sqlite3.connect(str(src_path))
        dest_conn = sqlite3.connect(str(dest_path))
        with dest_conn:
            src_conn.backup(dest_conn)
        dest_conn.close()
        src_conn.close()

        size = dest_path.stat().st_size
        return {"ok": True, "filename": dest_name, "size": size}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def list_backups() -> list:
    """Return a list of backup dicts sorted newest-first."""
    result = []
    for f in sorted(BACKUPS_DIR.glob("backup_*.db"), reverse=True):
        try:
            stat = f.stat()
            # Quick integrity check
            conn = sqlite3.connect(str(f))
            conn.execute("PRAGMA integrity_check")
            conn.close()
            valid = True
        except Exception:
            valid = False
        result.append({
            "filename": f.name,
            "size":     stat.st_size,
            "created":  datetime.utcfromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "valid":    valid,
        })
    return result


def restore_backup(app, filename: str) -> dict:
    """
    Restore from a named backup file.
    1. Validates filename to prevent path traversal.
    2. Runs integrity_check on the backup.
    3. Creates a safety backup of the current DB first.
    4. Replaces the live DB file with the backup contents via SQLite backup API.
    Returns {"ok": True} or {"ok": False, "error": "..."}.
    """
    try:
        # Sanitise filename
        safe = _Path(filename).name
        if safe != filename or not safe.endswith(".db") or "/" in filename or "\\" in filename:
            return {"ok": False, "error": "Invalid backup filename."}

        backup_path = BACKUPS_DIR / safe
        if not backup_path.exists():
            return {"ok": False, "error": "Backup file not found."}

        # Integrity check on backup
        chk_conn = sqlite3.connect(str(backup_path))
        rows = chk_conn.execute("PRAGMA integrity_check").fetchall()
        chk_conn.close()
        if rows != [("ok",)]:
            return {"ok": False, "error": f"Backup failed integrity check: {rows[0][0]}"}

        # Safety backup of current DB before overwriting
        src_path = _db_file_path(app)
        if src_path.exists():
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            safety = BACKUPS_DIR / f"pre_restore_{ts}.db"
            conn_a = sqlite3.connect(str(src_path))
            conn_b = sqlite3.connect(str(safety))
            with conn_b:
                conn_a.backup(conn_b)
            conn_b.close()
            conn_a.close()

        # Restore: copy backup → live DB via SQLite API
        bk_conn   = sqlite3.connect(str(backup_path))
        live_conn = sqlite3.connect(str(src_path))
        with live_conn:
            bk_conn.backup(live_conn)
        live_conn.close()
        bk_conn.close()

        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def delete_backup(filename: str) -> dict:
    """Delete a named backup file. Returns {"ok": True/False}."""
    try:
        safe = _Path(filename).name
        if safe != filename or not safe.endswith(".db"):
            return {"ok": False, "error": "Invalid filename."}
        path = BACKUPS_DIR / safe
        if not path.exists():
            return {"ok": False, "error": "File not found."}
        path.unlink()
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
