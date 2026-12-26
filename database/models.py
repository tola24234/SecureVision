"""
SQLAlchemy ORM models for the security monitoring database.
"""

from datetime import datetime

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(32), nullable=False, default="operator")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def get_id(self):
        return str(self.id)

    @property
    def is_authenticated(self):
        return True

    @property
    def is_anonymous(self):
        return False

    def __repr__(self):
        return f"<User {self.username}>"


class Camera(db.Model):
    __tablename__ = "cameras"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(128), nullable=False)
    source = db.Column(db.String(512), nullable=False)
    location_label = db.Column(db.String(256), default="")
    enabled = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    zones = db.relationship("RestrictedZone", backref="camera", lazy="dynamic")
    events = db.relationship("EventRecord", backref="camera", lazy="dynamic")
    recordings = db.relationship("Recording", backref="camera", lazy="dynamic")
    detections = db.relationship("ObjectDetectionRecord", backref="camera", lazy="dynamic")

    def __repr__(self):
        return f"<Camera {self.name} source={self.source}>"


class RestrictedZone(db.Model):
    __tablename__ = "zones"

    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False)
    name = db.Column(db.String(128), nullable=False)
    polygon_json = db.Column(db.Text, nullable=False)
    enabled = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<Zone {self.name} camera_id={self.camera_id}>"


class EventRecord(db.Model):
    __tablename__ = "events"

    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False)
    event_type = db.Column(db.String(64), nullable=False, default="zone_entry")
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    zone_name = db.Column(db.String(128), default="")
    zone_id = db.Column(db.Integer, default=0)
    description = db.Column(db.Text, default="")
    reviewed_status = db.Column(db.Boolean, default=False)
    notes = db.Column(db.Text, default="")

    def to_dict(self):
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(timespec="seconds"),
            "confidence": round(self.confidence, 3),
            "zone_name": self.zone_name,
            "description": self.description,
            "reviewed_status": self.reviewed_status,
            "notes": self.notes,
        }

    def __repr__(self):
        return f"<Event {self.event_type} camera={self.camera_id} {self.timestamp}>"


class ObjectDetectionRecord(db.Model):
    """
    One persisted object detection snapshot row (hybrid pipeline).

    Additive table — existing events/recordings/zones tables are untouched.
    Rows are written by MonitoringService at a throttled interval (only when
    detections exist), so the history grows slowly and stays queryable.
    """
    __tablename__ = "object_detections"

    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False, index=True)
    class_name = db.Column(db.String(128), nullable=False)
    class_id = db.Column(db.Integer, default=0)
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    # "yolo11n" | "custom" | "yolo-world"
    source_model = db.Column(db.String(32), nullable=False, default="yolo11n")
    # Bounding box in processed-frame coordinates (640-px wide space)
    bbox_x1 = db.Column(db.Integer, default=0)
    bbox_y1 = db.Column(db.Integer, default=0)
    bbox_x2 = db.Column(db.Integer, default=0)
    bbox_y2 = db.Column(db.Integer, default=0)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        cam_name = self.camera.name if self.camera else ""
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "camera_name": cam_name,
            "class_name": self.class_name,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 3),
            "source_model": self.source_model,
            "bbox": [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
            "timestamp": self.timestamp.isoformat(timespec="seconds") if self.timestamp else "",
        }

    def __repr__(self):
        return (f"<ObjectDetection cam={self.camera_id} {self.class_name} "
                f"{self.source_model} {self.confidence:.2f}>")


class Recording(db.Model):
    """Metadata for a saved video clip."""
    __tablename__ = "recordings"

    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False)
    # "manual" | "event" | "scheduled"
    trigger = db.Column(db.String(32), nullable=False, default="manual")
    # event type that triggered this recording, if any
    event_type = db.Column(db.String(64), default="")
    started_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    ended_at = db.Column(db.DateTime, nullable=True)
    # seconds (populated after the recording finishes)
    duration_seconds = db.Column(db.Float, default=0.0)
    # relative path under recordings/
    filename = db.Column(db.String(512), nullable=False, unique=True)
    # relative path under recordings/thumbnails/
    thumbnail = db.Column(db.String(512), default="")
    file_size_bytes = db.Column(db.Integer, default=0)

    def to_dict(self):
        cam_name = self.camera.name if self.camera else ""
        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "camera_name": cam_name,
            "trigger": self.trigger,
            "event_type": self.event_type,
            "started_at": self.started_at.isoformat(timespec="seconds") if self.started_at else "",
            "ended_at": self.ended_at.isoformat(timespec="seconds") if self.ended_at else "",
            "duration_seconds": round(self.duration_seconds or 0, 1),
            "filename": self.filename,
            "thumbnail": self.thumbnail,
            "file_size_bytes": self.file_size_bytes or 0,
        }

    def __repr__(self):
        return f"<Recording cam={self.camera_id} {self.filename}>"


class SystemSetting(db.Model):
    __tablename__ = "system_settings"

    id = db.Column(db.Integer, primary_key=True)
    setting_key = db.Column(db.String(128), unique=True, nullable=False)
    setting_value = db.Column(db.Text, default="")

    def __repr__(self):
        return f"<Setting {self.setting_key}={self.setting_value}>"
