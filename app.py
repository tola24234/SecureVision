"""
app.py — Flask application entry point.
"""

import logging
import os
import sys
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

import cv2
import numpy as np

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from config import Config
from core.alerts import AlertManager
from core.detector import PersonDetector
from core.preprocessing import encode_jpeg, resize_frame
from database.database import (
    count_events,
    count_recordings,
    create_camera,
    delete_event,
    delete_events_before,
    delete_recording_record,
    delete_zone,
    disable_camera,
    finish_recording,
    get_all_cameras,
    get_camera,
    get_events,
    get_recording,
    get_recordings,
    get_setting,
    get_zones_for_camera,
    init_db,
    mark_reviewed,
    save_event,
    save_recording,
    save_zone,
    set_setting,
    update_camera,
)
from database.models import EventRecord, Recording, RestrictedZone, User, db
from services.monitoring_service import MonitoringService

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Recordings directory (never served as a static folder)
RECORDINGS_DIR = Path(__file__).parent / "recordings"
RECORDINGS_DIR.mkdir(exist_ok=True)
(RECORDINGS_DIR / "thumbnails").mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config.from_object(Config)

init_db(app)

alert_manager = AlertManager()
detector = PersonDetector(
    model_path=Config.YOLO_MODEL_PATH,
    confidence_threshold=Config.DEFAULT_CONFIDENCE,
)

_services: dict[int, MonitoringService] = {}


# ---------------------------------------------------------------------------
# BrowserCameraSession — lightweight session for browser-only cameras
# ---------------------------------------------------------------------------

class BrowserCameraSession:
    """
    A minimal session for cameras accessed via browser getUserMedia.
    
    Unlike MonitoringService (which requires cv2.VideoCapture), this session
    just stores the latest annotated JPEG received from /upload_frame and
    exposes the same interface as MonitoringService so it can be stored in
    _services and served via /stream/<id>.
    
    This enables the live camera to work on Render (which has no physical webcam).
    """

    def __init__(self, camera_id: int, camera_name: str) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        
        import threading
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        
        # State visible to the API
        self._status: str = "running"
        self._frame_count: int = 0
        self._person_count: int = 0
        self._motion_active: bool = False
        self._is_running: bool = True

    # Interface compatibility with MonitoringService
    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def status(self) -> str:
        return self._status

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def person_count(self) -> int:
        return self._person_count

    @property
    def motion_active(self) -> bool:
        return self._motion_active
    
    @property
    def is_recording(self) -> bool:
        # Browser sessions do not support recording yet
        return False
    
    @property
    def recording_elapsed(self) -> float:
        return 0.0

    def get_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def _set_jpeg(self, data: bytes) -> None:
        with self._lock:
            self._latest_jpeg = data

    def stop(self) -> None:
        self._is_running = False
        self._status = "stopped"
        # Release the held JPEG bytes so the GC can reclaim them promptly.
        with self._lock:
            self._latest_jpeg = None
        logger.info("BrowserCameraSession stopped for camera %d.", self.camera_id)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def _get_current_user():
    user_id = session.get("user_id")
    if user_id:
        return User.query.get(user_id)
    return None


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """Requires both login AND admin role."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Administrator access required.", "danger")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = User.query.filter_by(username=username, is_active=True).first()
        if user and user.check_password(password):
            session["user_id"] = user.id
            session["username"] = user.username
            session["role"] = user.role
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    cameras = get_all_cameras()
    service_status = {
        cam_id: {
            "status": svc.status,
            "persons": svc.person_count,
            "motion": svc.motion_active,
            "is_recording": svc.is_recording,
            "recording_elapsed": svc.recording_elapsed,
        }
        for cam_id, svc in _services.items()
    }
    recent_recordings = get_recordings(limit=5)
    return render_template(
        "dashboard.html",
        cameras=cameras,
        service_status=service_status,
        recent_recordings=recent_recordings,
        user=_get_current_user(),
    )


# ---------------------------------------------------------------------------
# API: stats / alerts / camera status
# ---------------------------------------------------------------------------

@app.route("/api/stats")
@login_required
def api_stats():
    running = sum(1 for s in _services.values() if s.is_running)
    total_persons = sum(s.person_count for s in _services.values() if s.is_running)
    unreviewed = count_events(reviewed=False)
    total_events = count_events()
    total_recs = count_recordings()
    active_recs = sum(1 for s in _services.values() if s.is_recording)
    return jsonify({
        "active_cameras": running,
        "total_cameras": len(get_all_cameras()),
        "persons_detected": total_persons,
        "total_events": total_events,
        "unreviewed_events": unreviewed,
        "total_recordings": total_recs,
        "active_recordings": active_recs,
    })


@app.route("/api/alerts")
@login_required
def api_alerts():
    return jsonify(alert_manager.recent(20))


@app.route("/api/cameras/status")
@login_required
def api_cameras_status():
    result = {}
    for cam_id, svc in _services.items():
        # BrowserCameraSession has no recorder; fall back to None
        recording_id = getattr(getattr(svc, "recorder", None), "recording_id", None)
        result[str(cam_id)] = {
            "status": svc.status,
            "is_running": svc.is_running,
            "frame_count": svc.frame_count,
            "person_count": svc.person_count,
            "motion_active": svc.motion_active,
            "is_recording": svc.is_recording,
            "recording_elapsed": round(svc.recording_elapsed, 1),
            "recording_id": recording_id,
        }
    return jsonify(result)


@app.route("/api/cameras/<int:camera_id>/snapshot")
@login_required
def camera_snapshot(camera_id: int):
    svc = _services.get(camera_id)
    if svc and svc.is_running:
        jpeg = svc.get_jpeg()
        if jpeg:
            return Response(jpeg, mimetype="image/jpeg")

    cam = get_camera(camera_id)
    if not cam:
        return jsonify({"error": "Camera not found"}), 404

    source = int(cam.source) if cam.source.isdigit() else cam.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return jsonify({"error": "Cannot open source"}), 503

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return jsonify({"error": "No frame available"}), 503

    resized = resize_frame(frame, target_width=640)
    jpeg = encode_jpeg(resized, quality=80)
    if not jpeg:
        return jsonify({"error": "Encode failed"}), 500

    return Response(jpeg, mimetype="image/jpeg")


# ---------------------------------------------------------------------------
# Camera management
# ---------------------------------------------------------------------------

@app.route("/cameras")
@login_required
def cameras():
    # Show ALL cameras (enabled and disabled) so every camera can be managed/deleted
    from database.models import Camera as _Cam
    cams = _Cam.query.order_by(_Cam.id).all()
    service_status = {cam_id: svc.status for cam_id, svc in _services.items()}
    return render_template(
        "cameras.html",
        cameras=cams,
        service_status=service_status,
        user=_get_current_user(),
    )


@app.route("/cameras/add", methods=["POST"])
@login_required
def add_camera():
    name = request.form.get("name", "").strip()
    source = request.form.get("source", "0").strip()
    location = request.form.get("location_label", "").strip()
    if not name:
        flash("Camera name is required.", "danger")
        return redirect(url_for("cameras"))
    cam = create_camera(name=name, source=source, location_label=location)
    flash(f"Camera '{cam.name}' added.", "success")
    return redirect(url_for("cameras"))


@app.route("/cameras/<int:camera_id>/edit", methods=["POST"])
@login_required
def edit_camera(camera_id: int):
    name = request.form.get("name", "").strip()
    source = request.form.get("source", "").strip()
    location = request.form.get("location_label", "").strip()
    if not name:
        flash("Camera name is required.", "danger")
        return redirect(url_for("cameras"))
    update_camera(camera_id, name=name, source=source, location_label=location)
    flash("Camera updated.", "success")
    return redirect(url_for("cameras"))


@app.route("/cameras/<int:camera_id>/delete", methods=["POST"])
@login_required
def delete_camera(camera_id: int):
    """
    Hard-delete a camera record using a direct SQLite connection.

    Uses sqlite3 directly (not through SQLAlchemy) so that the
    NOT NULL constraint on events.camera_id can be temporarily
    relaxed — SQLite does not enforce NOT NULL on UPDATE when
    you use a raw connection and have PRAGMA foreign_keys=OFF.

    Historical events and recordings have their camera_id set to 0
    (a sentinel value meaning "deleted camera") rather than NULL,
    which avoids the NOT NULL issue entirely while preserving all
    historical data intact.
    """
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path
    from database.database import _db_file_path

    # Look up any camera — enabled or disabled
    from database.models import Camera as _Cam
    cam = _Cam.query.get(camera_id)
    if not cam:
        flash("Camera not found.", "danger")
        return redirect(url_for("cameras"))

    cam_name = cam.name

    # 1. Stop monitoring service if active
    svc = _services.get(camera_id)
    if svc:
        try:
            svc.stop()
        except Exception as exc:
            logger.warning("Could not stop service for camera %d: %s", camera_id, exc)
        _services.pop(camera_id, None)

    # 2. Use a direct SQLite connection — bypass SQLAlchemy model validation
    db_path = _db_file_path(app)
    try:
        conn = _sqlite3.connect(str(db_path))
        conn.execute("PRAGMA foreign_keys = OFF")  # disable FK enforcement for this connection

        # Reassign events to camera_id=0 (sentinel = deleted camera) to preserve history
        conn.execute("UPDATE events     SET camera_id = 0 WHERE camera_id = ?", (camera_id,))
        conn.execute("UPDATE recordings SET camera_id = 0 WHERE camera_id = ?", (camera_id,))

        # Delete restricted zones (they are camera-specific config, not audit history)
        conn.execute("DELETE FROM zones   WHERE camera_id = ?", (camera_id,))

        # Delete the camera row itself
        conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))

        conn.commit()
        conn.close()
        logger.info("Camera %d ('%s') hard-deleted via direct SQLite.", camera_id, cam_name)

        # Expire the SQLAlchemy session so it doesn't serve stale data
        db.session.expire_all()

    except Exception as exc:
        logger.error("Failed to delete camera %d: %s", camera_id, exc)
        try:
            conn.close()
        except Exception:
            pass
        flash(f"Could not delete camera '{cam_name}': {exc}", "danger")
        return redirect(url_for("cameras"))

    flash(f"Camera '{cam_name}' deleted successfully.", "success")
    return redirect(url_for("cameras"))


@app.route("/cameras/<int:camera_id>/start", methods=["POST"])
@login_required
def start_camera(camera_id: int):
    cam = get_camera(camera_id)
    if not cam:
        return jsonify({"error": "Camera not found"}), 404

    if camera_id in _services and _services[camera_id].is_running:
        return jsonify({"status": "already_running"})

    if camera_id in _services:
        del _services[camera_id]

    source = int(cam.source) if cam.source.isdigit() else cam.source

    cooldown = int(get_setting("cooldown_seconds", str(Config.ALERT_COOLDOWN_SECONDS)))
    fps      = int(get_setting("fps_limit", str(Config.DEFAULT_FPS_LIMIT)))
    conf     = float(get_setting("confidence_threshold", str(Config.DEFAULT_CONFIDENCE)))
    motion_sens = int(get_setting("motion_sensitivity", "40"))
    motion_events = get_setting("motion_events_enabled", "1") == "1"
    pre_buf  = int(get_setting("rec_pre_buffer_sec", "5"))
    post_ev  = int(get_setting("rec_post_event_sec", "10"))

    detector.confidence_threshold = conf

    svc = MonitoringService(
        camera_id=camera_id,
        camera_name=cam.name,
        source=source,
        detector=detector,
        alert_manager=alert_manager,
        save_event_callback=_save_event_in_context,
        fps_limit=fps,
        confidence_threshold=conf,
        cooldown_seconds=cooldown,
        jpeg_quality=Config.STREAM_JPEG_QUALITY,
        motion_sensitivity=motion_sens,
        motion_events_enabled=motion_events,
        pre_buffer_sec=pre_buf,
        post_event_sec=post_ev,
        on_recording_start=None,
        on_recording_complete=_recording_complete_callback,
    )

    zones_db = get_zones_for_camera(camera_id)
    svc.load_zones(zones_db)
    _services[camera_id] = svc
    svc.start()
    return jsonify({"status": "started"})


@app.route("/cameras/<int:camera_id>/stop", methods=["POST"])
@login_required
def stop_camera(camera_id: int):
    svc = _services.get(camera_id)
    if svc:
        svc.stop()
        del _services[camera_id]
    return jsonify({"status": "stopped"})


@app.route("/cameras/<int:camera_id>/start_browser", methods=["POST"])
@login_required
def start_browser_camera(camera_id: int):
    """
    Register a BrowserCameraSession for a camera without opening VideoCapture.
    
    Called by dashboard.js when the client detects it is running in a secure
    context (HTTPS / Render) and should capture frames via getUserMedia rather
    than a physical webcam attached to the server.
    """
    cam = get_camera(camera_id)
    if not cam:
        return jsonify({"error": "Camera not found"}), 404

    # Reuse existing session if already running
    svc = _services.get(camera_id)
    if svc and svc.is_running:
        if isinstance(svc, BrowserCameraSession):
            return jsonify({"status": "already_running", "mode": "browser"})
        # A MonitoringService is already running — stop it first
        svc.stop()
        del _services[camera_id]

    session_obj = BrowserCameraSession(camera_id=camera_id, camera_name=cam.name)
    _services[camera_id] = session_obj
    logger.info("BrowserCameraSession created for camera %d ('%s').", camera_id, cam.name)
    return jsonify({"status": "started", "mode": "browser"})


@app.route("/cameras/<int:camera_id>/status")
@login_required
def camera_status(camera_id: int):
    svc = _services.get(camera_id)
    if svc:
        return jsonify({
            "status": svc.status,
            "is_running": svc.is_running,
            "frames": svc.frame_count,
            "persons": svc.person_count,
            "motion": svc.motion_active,
            "is_recording": svc.is_recording,
            "recording_elapsed": round(svc.recording_elapsed, 1),
        })
    return jsonify({"status": "stopped", "is_running": False, "frames": 0,
                    "persons": 0, "motion": False, "is_recording": False, "recording_elapsed": 0})


# ---------------------------------------------------------------------------
# MJPEG stream
# ---------------------------------------------------------------------------

@app.route("/stream/<int:camera_id>")
@login_required
def video_stream(camera_id: int):
    import time as _time

    def generate():
        try:
            while True:
                svc = _services.get(camera_id)
                if svc and svc.is_running:
                    jpeg = svc.get_jpeg()
                    if jpeg:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                        )
                _time.sleep(0.04)
        except GeneratorExit:
            # Client disconnected — exit cleanly so Python can GC the closure.
            pass

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# Browser camera frame upload
# ---------------------------------------------------------------------------

@app.route("/cameras/<int:camera_id>/upload_frame", methods=["POST"])
@login_required
def upload_browser_frame(camera_id: int):
    """
    Receive a frame from the browser's camera via getUserMedia.
    Process it through the detection pipeline and return detection results.
    
    This enables client-side camera access instead of only server-side cameras.
    """
    try:
        # Check if camera exists
        cam = get_camera(camera_id)
        if not cam:
            return jsonify({"error": "Camera not found"}), 404

        # Get uploaded frame
        if 'frame' not in request.files:
            return jsonify({"error": "No frame uploaded"}), 400

        file = request.files['frame']
        if not file or file.filename == '':
            return jsonify({"error": "Invalid frame"}), 400

        # Read frame data
        frame_bytes = file.read()
        if not frame_bytes:
            return jsonify({"error": "Empty frame"}), 400

        # Decode JPEG to OpenCV format
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None or frame.size == 0:
            return jsonify({"error": "Failed to decode frame"}), 400

        # Resize frame to standard processing size
        frame_resized = resize_frame(frame, target_width=640)

        # Run detection
        detections = detector.detect(frame_resized)
        person_count = len(detections)

        # Draw detections (optional - for display purposes)
        annotated_frame = detector.draw_detections(frame_resized, detections)

        # Encode to JPEG for streaming display
        jpeg_encoded = encode_jpeg(annotated_frame, quality=Config.STREAM_JPEG_QUALITY)

        # Store the latest frame for MJPEG streaming
        # Create a temporary service-like object if needed, or store directly
        svc = _services.get(camera_id)
        if svc:
            # Update the service's latest JPEG
            svc._set_jpeg(jpeg_encoded)
            # Update stats
            svc._frame_count += 1
            svc._person_count = person_count

        # Return detection results
        return jsonify({
            "success": True,
            "camera_id": camera_id,
            "detections": {
                "person_count": person_count,
                "motion_active": False,  # Motion detection would need separate implementation
                "frame_number": int(request.form.get('frame_number', 0)),
                "timestamp": int(request.form.get('timestamp', 0)),
            },
            "processed": True,
        })

    except Exception as exc:
        logger.error("Browser frame upload error for camera %d: %s", camera_id, exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Zone routes
# ---------------------------------------------------------------------------

@app.route("/cameras/<int:camera_id>/zones")
@login_required
def zones(camera_id: int):
    cam = get_camera(camera_id)
    if not cam:
        flash("Camera not found.", "danger")
        return redirect(url_for("cameras"))
    zones_list = get_zones_for_camera(camera_id)
    return render_template(
        "zones.html",
        camera=cam,
        zones=zones_list,
        user=_get_current_user(),
    )


@app.route("/cameras/<int:camera_id>/zones/add", methods=["POST"])
@login_required
def add_zone(camera_id: int):
    name = request.form.get("name", "Zone").strip()
    polygon_json = request.form.get("polygon_json", "[]").strip()
    if polygon_json == "[]" or not polygon_json:
        flash("No polygon data received.", "danger")
        return redirect(url_for("zones", camera_id=camera_id))
    zone = save_zone(camera_id=camera_id, name=name, polygon_json=polygon_json)
    svc = _services.get(camera_id)
    if svc:
        svc.load_zones(get_zones_for_camera(camera_id))
    flash(f"Zone '{zone.name}' saved.", "success")
    return redirect(url_for("zones", camera_id=camera_id))


@app.route("/zones/<int:zone_id>/delete", methods=["POST"])
@login_required
def remove_zone(zone_id: int):
    zone = RestrictedZone.query.get(zone_id)
    camera_id = zone.camera_id if zone else None
    if delete_zone(zone_id):
        if camera_id:
            svc = _services.get(camera_id)
            if svc:
                svc.load_zones(get_zones_for_camera(camera_id))
        flash("Zone deleted.", "success")
    return redirect(url_for("zones", camera_id=camera_id) if camera_id else url_for("cameras"))


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@app.route("/events")
@login_required
def events():
    camera_id = request.args.get("camera_id", type=int)
    event_type = request.args.get("event_type", "").strip() or None
    date_from_str = request.args.get("date_from", "").strip()
    date_to_str   = request.args.get("date_to", "").strip()
    page  = request.args.get("page", 1, type=int)
    limit = 25
    offset = (page - 1) * limit

    date_from = date_to = None
    try:
        if date_from_str:
            date_from = datetime.strptime(date_from_str, "%Y-%m-%d")
        if date_to_str:
            date_to = datetime.strptime(date_to_str, "%Y-%m-%d") + timedelta(days=1)
    except ValueError:
        flash("Invalid date format. Use YYYY-MM-DD.", "warning")

    event_list = get_events(
        camera_id=camera_id, event_type=event_type,
        date_from=date_from, date_to=date_to,
        limit=limit, offset=offset,
    )
    total = count_events(
        camera_id=camera_id, event_type=event_type,
        date_from=date_from, date_to=date_to,
    )
    total_pages = max(1, (total + limit - 1) // limit)
    cameras_list = get_all_cameras()
    event_types  = ["zone_entry", "motion_detected", "camera_disconnect"]

    return render_template(
        "events.html",
        events=event_list,
        cameras=cameras_list,
        selected_camera=camera_id,
        selected_event_type=event_type or "",
        date_from=date_from_str,
        date_to=date_to_str,
        page=page,
        total_pages=total_pages,
        total=total,
        event_types=event_types,
        user=_get_current_user(),
    )


@app.route("/events/<int:event_id>/review", methods=["POST"])
@login_required
def review_event(event_id: int):
    notes = request.form.get("notes", "")
    mark_reviewed(event_id, notes)
    flash("Event marked as reviewed.", "success")
    return redirect(request.referrer or url_for("events"))


@app.route("/events/<int:event_id>/delete", methods=["POST"])
@login_required
def delete_event_route(event_id: int):
    delete_event(event_id)
    flash("Event deleted.", "success")
    return redirect(request.referrer or url_for("events"))


@app.route("/events/bulk-delete", methods=["POST"])
@login_required
def bulk_delete_events():
    ids = request.form.getlist("event_ids")
    deleted = 0
    for eid in ids:
        try:
            if delete_event(int(eid)):
                deleted += 1
        except (ValueError, TypeError):
            pass
    flash(f"Deleted {deleted} event(s).", "success")
    return redirect(url_for("events"))


# ---------------------------------------------------------------------------
# Recording routes
# ---------------------------------------------------------------------------

@app.route("/cameras/<int:camera_id>/record/start", methods=["POST"])
@login_required
def start_recording(camera_id: int):
    """Start a manual recording for a running camera."""
    svc = _services.get(camera_id)
    if not svc or not svc.is_running:
        return jsonify({"error": "Camera is not running"}), 400
    if svc.is_recording:
        return jsonify({"status": "already_recording", "recording_id": svc.recorder.recording_id})

    # Create the DB row first so we have an ID for the callback
    cam = get_camera(camera_id)
    from services.recording_service import RecordingService
    filename = f"cam{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    with app.app_context():
        rec = save_recording(
            camera_id=camera_id,
            trigger="manual",
            event_type="",
            filename=filename,
            started_at=datetime.now(),
        )
        rec_id = rec.id

    ok = svc.recorder.start_manual(rec_id)
    if not ok:
        return jsonify({"error": "Could not start recording"}), 500

    return jsonify({"status": "recording_started", "recording_id": rec_id})


@app.route("/cameras/<int:camera_id>/record/stop", methods=["POST"])
@login_required
def stop_recording(camera_id: int):
    """Stop the active manual recording for a camera."""
    svc = _services.get(camera_id)
    if not svc:
        return jsonify({"error": "Camera not found"}), 404
    if not svc.is_recording:
        return jsonify({"status": "not_recording"})
    svc.recorder.stop()
    return jsonify({"status": "recording_stopped"})


@app.route("/recordings")
@login_required
def recordings():
    camera_id = request.args.get("camera_id", type=int)
    trigger   = request.args.get("trigger", "").strip() or None
    page      = request.args.get("page", 1, type=int)
    limit     = 20
    offset    = (page - 1) * limit

    rec_list = get_recordings(camera_id=camera_id, trigger=trigger,
                              limit=limit, offset=offset)
    total = count_recordings(camera_id=camera_id, trigger=trigger)
    total_pages = max(1, (total + limit - 1) // limit)
    cameras_list = get_all_cameras()

    return render_template(
        "recordings.html",
        recordings=rec_list,
        cameras=cameras_list,
        selected_camera=camera_id,
        selected_trigger=trigger or "",
        page=page,
        total_pages=total_pages,
        total=total,
        user=_get_current_user(),
    )


@app.route("/recordings/<int:recording_id>/play")
@login_required
def play_recording(recording_id: int):
    rec = get_recording(recording_id)
    if not rec:
        abort(404)
    cam = get_camera(rec.camera_id)
    return render_template(
        "play_recording.html",
        recording=rec,
        camera=cam,
        user=_get_current_user(),
    )


@app.route("/recordings/<int:recording_id>/video")
@login_required
def serve_recording(recording_id: int):
    """Stream the MP4 file to the browser with range-request support."""
    rec = get_recording(recording_id)
    if not rec:
        abort(404)

    path = RECORDINGS_DIR / rec.filename
    if not path.exists():
        abort(404)

    # Use send_file with range support for seek functionality
    return send_file(
        str(path),
        mimetype="video/mp4",
        conditional=True,
        as_attachment=False,
    )


@app.route("/recordings/<int:recording_id>/thumbnail")
@login_required
def serve_thumbnail(recording_id: int):
    rec = get_recording(recording_id)
    if not rec or not rec.thumbnail:
        # Return a 1×1 transparent PNG as placeholder
        import base64
        placeholder = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        return Response(placeholder, mimetype="image/png")

    path = RECORDINGS_DIR / rec.thumbnail
    if not path.exists():
        abort(404)
    return send_file(str(path), mimetype="image/jpeg")


@app.route("/recordings/<int:recording_id>/download")
@login_required
def download_recording(recording_id: int):
    rec = get_recording(recording_id)
    if not rec:
        abort(404)
    path = RECORDINGS_DIR / rec.filename
    if not path.exists():
        abort(404)
    return send_file(
        str(path),
        mimetype="video/mp4",
        as_attachment=True,
        download_name=path.name,
    )


@app.route("/recordings/<int:recording_id>/delete", methods=["POST"])
@login_required
def delete_recording(recording_id: int):
    rec = delete_recording_record(recording_id)
    if rec:
        # Delete video file
        vid_path = RECORDINGS_DIR / rec.filename
        if vid_path.exists():
            try:
                vid_path.unlink()
            except OSError as e:
                logger.warning("Could not delete recording file %s: %s", vid_path, e)
        # Delete thumbnail
        if rec.thumbnail:
            thumb_path = RECORDINGS_DIR / rec.thumbnail
            if thumb_path.exists():
                try:
                    thumb_path.unlink()
                except OSError:
                    pass
        flash("Recording deleted.", "success")
    return redirect(request.referrer or url_for("recordings"))


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    errors = {}

    if request.method == "POST":
        fields = {
            "confidence_threshold": (float, 0.1, 0.99),
            "fps_limit": (int, 1, 60),
            "cooldown_seconds": (int, 1, 3600),
            "motion_sensitivity": (int, 10, 200),
            "event_retention_days": (int, 0, 3650),
            "rec_pre_buffer_sec": (int, 0, 60),
            "rec_post_event_sec": (int, 1, 300),
            "rec_max_duration_sec": (int, 10, 7200),
        }
        values = {}
        for key, (cast, lo, hi) in fields.items():
            raw = request.form.get(key, "").strip()
            try:
                val = cast(raw)
                assert lo <= val <= hi
                values[key] = str(raw)
            except (ValueError, AssertionError):
                errors[key] = f"Must be a {cast.__name__} between {lo} and {hi}."

        motion_events = "1" if request.form.get("motion_events_enabled") else "0"

        if not errors:
            for key, val in values.items():
                set_setting(key, val)
            set_setting("motion_events_enabled", motion_events)

            detector.confidence_threshold = float(values["confidence_threshold"])

            retention = int(values["event_retention_days"])
            if retention > 0:
                cutoff = datetime.utcnow() - timedelta(days=retention)
                n = delete_events_before(cutoff)
                if n:
                    flash(f"Purged {n} event(s) older than {retention} days.", "info")

            flash("Settings saved and applied.", "success")
            return redirect(url_for("settings"))

    # GET
    def gs(k, d): return get_setting(k, d)
    return render_template(
        "settings.html",
        confidence_threshold=gs("confidence_threshold", str(Config.DEFAULT_CONFIDENCE)),
        fps_limit=gs("fps_limit", str(Config.DEFAULT_FPS_LIMIT)),
        cooldown_seconds=gs("cooldown_seconds", str(Config.ALERT_COOLDOWN_SECONDS)),
        motion_sensitivity=gs("motion_sensitivity", "40"),
        motion_events_enabled=(gs("motion_events_enabled", "1") == "1"),
        event_retention_days=gs("event_retention_days", "0"),
        rec_pre_buffer_sec=gs("rec_pre_buffer_sec", "5"),
        rec_post_event_sec=gs("rec_post_event_sec", "10"),
        rec_max_duration_sec=gs("rec_max_duration_sec", "300"),
        errors=errors,
        user=_get_current_user(),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_event_in_context(**kwargs):
    with app.app_context():
        save_event(**kwargs)


def _recording_complete_callback(recording_id, ended_at, duration_sec, thumbnail, file_size):
    """Called from RecordingService (inside MonitoringService thread) when a recording finishes."""
    with app.app_context():
        finish_recording(
            recording_id=recording_id,
            ended_at=ended_at,
            duration_seconds=duration_sec,
            thumbnail=thumbnail,
            file_size_bytes=file_size,
        )
    logger.info(
        "Recording %d finished — %.1fs, %d bytes, thumb=%s",
        recording_id, duration_sec, file_size, thumbnail,
    )


# ---------------------------------------------------------------------------
# User profile
# ---------------------------------------------------------------------------

@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user = _get_current_user()
    if not user:
        return redirect(url_for("login"))

    errors = {}
    success_msg = None

    if request.method == "POST":
        action = request.form.get("action", "")

        # ── Change username ───────────────────────────────────────────
        if action == "change_username":
            new_username = request.form.get("new_username", "").strip()
            current_pw   = request.form.get("current_password_u", "")

            if not new_username:
                errors["new_username"] = "Username cannot be empty."
            elif len(new_username) < 3:
                errors["new_username"] = "Username must be at least 3 characters."
            elif len(new_username) > 64:
                errors["new_username"] = "Username must be 64 characters or fewer."
            elif not user.check_password(current_pw):
                errors["current_password_u"] = "Current password is incorrect."
            else:
                from database.models import User as UserModel
                existing = UserModel.query.filter_by(username=new_username).first()
                if existing and existing.id != user.id:
                    errors["new_username"] = "That username is already taken."
                else:
                    user.username = new_username
                    from database.models import db as _db
                    _db.session.commit()
                    # Update the session so the navbar reflects the change immediately
                    session["username"] = new_username
                    flash("Username updated successfully.", "success")
                    return redirect(url_for("profile"))

        # ── Change password ───────────────────────────────────────────
        elif action == "change_password":
            current_pw  = request.form.get("current_password_p", "")
            new_pw      = request.form.get("new_password", "")
            confirm_pw  = request.form.get("confirm_password", "")

            if not user.check_password(current_pw):
                errors["current_password_p"] = "Current password is incorrect."
            elif len(new_pw) < 8:
                errors["new_password"] = "New password must be at least 8 characters."
            elif new_pw != confirm_pw:
                errors["confirm_password"] = "Passwords do not match."
            else:
                user.set_password(new_pw)
                from database.models import db as _db
                _db.session.commit()
                flash("Password changed successfully.", "success")
                return redirect(url_for("profile"))

    return render_template(
        "profile.html",
        user=user,
        errors=errors,
        page_title="My Profile",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("My Profile", None)],
    )


# ---------------------------------------------------------------------------
# New sidebar navigation routes
# ---------------------------------------------------------------------------

@app.route("/live-monitoring")
@login_required
def live_monitoring():
    cameras = get_all_cameras()
    service_status = {
        cam_id: {
            "status": svc.status,
            "persons": svc.person_count,
            "motion": svc.motion_active,
            "is_recording": svc.is_recording,
            "recording_elapsed": svc.recording_elapsed,
        }
        for cam_id, svc in _services.items()
    }
    return render_template(
        "live_monitoring.html",
        cameras=cameras,
        service_status=service_status,
        user=_get_current_user(),
        page_title="Live Monitoring",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("Live Monitoring", None)],
    )


@app.route("/detection-center")
@login_required
def detection_center():
    cameras = get_all_cameras()
    service_status = {
        cam_id: {
            "status": svc.status,
            "persons": svc.person_count,
            "motion": svc.motion_active,
        }
        for cam_id, svc in _services.items()
    }
    conf = get_setting("confidence_threshold", str(Config.DEFAULT_CONFIDENCE))
    fps  = get_setting("fps_limit", str(Config.DEFAULT_FPS_LIMIT))
    return render_template(
        "detection_center.html",
        cameras=cameras,
        service_status=service_status,
        confidence_threshold=conf,
        fps_limit=fps,
        user=_get_current_user(),
        page_title="Detection Center",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("Detection Center", None)],
    )


@app.route("/alerts-notifications")
@login_required
def alerts_notifications():
    # Read filter parameters from query string
    filter_type = request.args.get("filter", "all")   # all | unreviewed | zone_entry | motion_detected | camera_disconnect
    camera_id   = request.args.get("camera_id", type=int)
    search_q    = request.args.get("q", "").strip()
    page        = request.args.get("page", 1, type=int)
    limit       = 30
    offset      = (page - 1) * limit

    # Build query params for get_events
    event_type_filter = None
    reviewed_filter   = None
    if filter_type == "unreviewed":
        reviewed_filter = False
    elif filter_type in ("zone_entry", "motion_detected", "camera_disconnect"):
        event_type_filter = filter_type

    all_events = get_events(
        camera_id=camera_id,
        event_type=event_type_filter,
        reviewed=reviewed_filter,
        limit=limit,
        offset=offset,
    )

    # Apply search filter (description contains query)
    if search_q:
        all_events = [e for e in all_events
                      if search_q.lower() in e.description.lower()
                      or search_q.lower() in (e.zone_name or "").lower()
                      or search_q.lower() in e.camera.name.lower()]

    total_filtered = count_events(
        camera_id=camera_id,
        event_type=event_type_filter,
        reviewed=reviewed_filter,
    )
    total_pages = max(1, (total_filtered + limit - 1) // limit)

    unreviewed_count = count_events(reviewed=False)
    zone_count       = count_events(event_type="zone_entry")
    motion_count     = count_events(event_type="motion_detected")
    disc_count       = count_events(event_type="camera_disconnect")
    cameras_list     = get_all_cameras()

    return render_template(
        "alerts_notifications.html",
        events=all_events,
        total=total_filtered,
        page=page,
        total_pages=total_pages,
        filter_type=filter_type,
        search_q=search_q,
        selected_camera=camera_id,
        cameras=cameras_list,
        unreviewed_count=unreviewed_count,
        zone_count=zone_count,
        motion_count=motion_count,
        disc_count=disc_count,
        user=_get_current_user(),
        page_title="Alerts & Notifications",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("Alerts & Notifications", None)],
    )


@app.route("/reports")
@login_required
def reports_analytics():
    total_events   = count_events()
    zone_events    = count_events(event_type="zone_entry")
    motion_events  = count_events(event_type="motion_detected")
    disc_events    = count_events(event_type="camera_disconnect")
    total_recs     = count_recordings()
    cameras        = get_all_cameras()

    # Last 7 days per-day event counts for the sparkline chart
    from datetime import date, timedelta as td
    day_labels, day_counts = [], []
    for i in range(6, -1, -1):
        d = date.today() - td(days=i)
        df = datetime(d.year, d.month, d.day)
        dt = df + td(days=1)
        day_labels.append(d.strftime("%a"))
        day_counts.append(count_events(date_from=df, date_to=dt))

    return render_template(
        "reports_analytics.html",
        total_events=total_events,
        zone_events=zone_events,
        motion_events=motion_events,
        disc_events=disc_events,
        total_recs=total_recs,
        cameras=cameras,
        day_labels=day_labels,
        day_counts=day_counts,
        user=_get_current_user(),
        page_title="Reports & Analytics",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("Reports & Analytics", None)],
    )


@app.route("/user-management")
@login_required
def user_management():
    from database.models import User as UserModel
    users = UserModel.query.all()
    return render_template(
        "user_management.html",
        users=users,
        user=_get_current_user(),
        page_title="User Management",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("User Management", None)],
    )


@app.route("/help")
@login_required
def help_about():
    return render_template(
        "help_about.html",
        user=_get_current_user(),
        page_title="Help & About",
        breadcrumbs=[("Dashboard", url_for("dashboard")), ("Help & About", None)],
    )


# ---------------------------------------------------------------------------
# API: global search
# ---------------------------------------------------------------------------

@app.route("/api/search")
@login_required
def api_search():
    q = request.args.get("q", "").strip().lower()
    if len(q) < 2:
        return jsonify([])

    results = []
    # Cameras
    for cam in get_all_cameras():
        if q in cam.name.lower() or q in (cam.location_label or "").lower():
            results.append({
                "type": "Camera",
                "label": cam.name,
                "sub": cam.location_label or "",
                "url": url_for("cameras"),
                "icon": "bi-camera-video",
            })
    # Events (last 200)
    from database.database import get_events
    for ev in get_events(limit=200):
        if q in ev.description.lower() or q in ev.event_type.lower() or q in (ev.zone_name or "").lower():
            results.append({
                "type": "Event",
                "label": ev.event_type.replace("_", " ").title(),
                "sub": ev.timestamp.strftime("%Y-%m-%d %H:%M"),
                "url": url_for("events"),
                "icon": "bi-bell",
            })
            if len(results) >= 10:
                break
    return jsonify(results[:10])


# ---------------------------------------------------------------------------
# Context processor — inject page_title default into every template
# ---------------------------------------------------------------------------

@app.context_processor
def inject_nav_globals():
    """Make page_title and breadcrumbs available even when not passed explicitly."""
    return {
        "nav_page_title": "",
        "nav_breadcrumbs": [],
    }


# ---------------------------------------------------------------------------
# Database Management
# ---------------------------------------------------------------------------

from database.database import (
    create_backup, list_backups, restore_backup, delete_backup, _db_file_path,
    BACKUPS_DIR,
)
from database.models import SystemSetting

DB_PAGE_TITLE   = "Database Management"
DB_BREADCRUMBS  = [("Dashboard", None), ("Database Management", None)]


def _db_overview():
    """Collect stats for the overview cards. Returns a dict."""
    db_path = _db_file_path(app)
    db_size = db_path.stat().st_size if db_path.exists() else 0

    table_counts = {
        "users":      User.query.count(),
        "cameras":    get_all_cameras.__wrapped__() if hasattr(get_all_cameras, '__wrapped__') else len(get_all_cameras()),
        "events":     count_events(),
        "recordings": count_recordings(),
        "zones":      RestrictedZone.query.count(),
        "settings":   SystemSetting.query.count(),
    }
    # count all cameras including disabled
    from database.models import Camera as _Camera
    table_counts["cameras"] = _Camera.query.count()

    total_records = sum(table_counts.values())
    backups = list_backups()
    latest_backup = backups[0]["created"] if backups else "Never"

    # Integrity check
    import sqlite3
    health = "Healthy"
    health_ok = True
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            rows = conn.execute("PRAGMA integrity_check").fetchall()
            conn.close()
            if rows != [("ok",)]:
                health = "Warning"
                health_ok = False
        except Exception as e:
            health = f"Error: {e}"
            health_ok = False

    return {
        "db_path":       str(db_path),
        "db_size":       db_size,
        "db_size_kb":    round(db_size / 1024, 1),
        "table_counts":  table_counts,
        "total_records": total_records,
        "latest_backup": latest_backup,
        "backup_count":  len(backups),
        "health":        health,
        "health_ok":     health_ok,
        "connected":     db_path.exists(),
    }


@app.route("/db-management")
@admin_required
def db_management():
    overview  = _db_overview()
    backups   = list_backups()
    tab       = request.args.get("tab", "overview")
    page      = request.args.get("page", 1, type=int)
    q         = request.args.get("q", "").strip()
    limit     = 20

    # Table data for the active tab
    table_data = {}
    if tab == "users":
        from database.models import User as _User
        query = _User.query
        if q:
            query = query.filter(_User.username.ilike(f"%{q}%"))
        table_data["users"] = query.order_by(_User.id).all()

    elif tab == "cameras":
        from database.models import Camera as _Camera
        query = _Camera.query
        if q:
            query = query.filter(
                _Camera.name.ilike(f"%{q}%") | _Camera.location_label.ilike(f"%{q}%")
            )
        table_data["cameras"]        = query.order_by(_Camera.id).all()
        table_data["service_status"] = {cam_id: svc.status for cam_id, svc in _services.items()}

    elif tab == "events":
        event_type_f = request.args.get("event_type", "")
        date_from_s  = request.args.get("date_from", "")
        date_to_s    = request.args.get("date_to", "")
        df = dt = None
        try:
            if date_from_s: df = datetime.strptime(date_from_s, "%Y-%m-%d")
            if date_to_s:   dt = datetime.strptime(date_to_s, "%Y-%m-%d") + timedelta(days=1)
        except ValueError:
            pass
        offset = (page - 1) * limit
        evts   = get_events(event_type=event_type_f or None,
                            date_from=df, date_to=dt,
                            limit=limit, offset=offset)
        total_ev  = count_events(event_type=event_type_f or None,
                                 date_from=df, date_to=dt)
        total_pgs = max(1, (total_ev + limit - 1) // limit)
        # Apply description search in-python (small scale)
        if q:
            evts = [e for e in evts if q.lower() in e.description.lower()
                    or q.lower() in (e.zone_name or "").lower()]
        table_data["events"]       = evts
        table_data["total"]        = total_ev
        table_data["total_pages"]  = total_pgs
        table_data["page"]         = page
        table_data["event_type_f"] = event_type_f
        table_data["date_from"]    = date_from_s
        table_data["date_to"]      = date_to_s
        table_data["event_types"]  = ["zone_entry", "motion_detected", "camera_disconnect"]

    elif tab == "recordings":
        from database.models import Recording as _Rec
        query = _Rec.query
        if q:
            query = query.join(_Rec.camera).filter(
                _Rec.filename.ilike(f"%{q}%")
            )
        offset = (page - 1) * limit
        recs   = query.order_by(_Rec.started_at.desc()).offset(offset).limit(limit).all()
        total_r   = query.count()
        total_pgs = max(1, (total_r + limit - 1) // limit)
        table_data["recordings"]   = recs
        table_data["total"]        = total_r
        table_data["total_pages"]  = total_pgs
        table_data["page"]         = page

    elif tab == "zones":
        from database.models import RestrictedZone as _Zone
        query = _Zone.query
        if q:
            query = query.filter(_Zone.name.ilike(f"%{q}%"))
        table_data["zones"]   = query.order_by(_Zone.id).all()
        table_data["cameras"] = get_all_cameras()

    elif tab == "backups":
        table_data["backups"] = backups

    return render_template(
        "db_management.html",
        overview   = overview,
        tab        = tab,
        table_data = table_data,
        q          = q,
        page       = page,
        user       = _get_current_user(),
        page_title = DB_PAGE_TITLE,
        breadcrumbs = [("Dashboard", url_for("dashboard")), ("Database Management", None)],
    )


# ── User management actions (admin only) ─────────────────────────

@app.route("/db-management/users/<int:uid>/toggle", methods=["POST"])
@admin_required
def db_user_toggle(uid: int):
    u = User.query.get_or_404(uid)
    if u.id == session["user_id"]:
        return jsonify({"ok": False, "error": "Cannot deactivate your own account."})
    u.is_active = not u.is_active
    db.session.commit()
    return jsonify({"ok": True, "is_active": u.is_active, "username": u.username})


@app.route("/db-management/users/<int:uid>/delete", methods=["POST"])
@admin_required
def db_user_delete(uid: int):
    u = User.query.get_or_404(uid)
    if u.id == session["user_id"]:
        return jsonify({"ok": False, "error": "Cannot delete your own account."})
    db.session.delete(u)
    db.session.commit()
    return jsonify({"ok": True})


@app.route("/db-management/users/<int:uid>/edit", methods=["POST"])
@admin_required
def db_user_edit(uid: int):
    u = User.query.get_or_404(uid)
    username = request.form.get("username", "").strip()
    role     = request.form.get("role", "").strip()
    if not username or len(username) < 3:
        flash("Username must be at least 3 characters.", "danger")
        return redirect(url_for("db_management", tab="users"))
    if role not in ("admin", "operator"):
        flash("Invalid role.", "danger")
        return redirect(url_for("db_management", tab="users"))
    existing = User.query.filter_by(username=username).first()
    if existing and existing.id != uid:
        flash(f"Username '{username}' is already taken.", "danger")
        return redirect(url_for("db_management", tab="users"))
    u.username = username
    u.role     = role
    db.session.commit()
    if uid == session["user_id"] and username != session.get("username"):
        session["username"] = username
    flash(f"User '{username}' updated.", "success")
    return redirect(url_for("db_management", tab="users"))


# ── Zone management actions (admin only) ─────────────────────────

@app.route("/db-management/zones/<int:zid>/delete", methods=["POST"])
@admin_required
def db_zone_delete(zid: int):
    from database.models import RestrictedZone as _Zone
    z = _Zone.query.get_or_404(zid)
    cam_id = z.camera_id
    db.session.delete(z)
    db.session.commit()
    # Reload zones in live service if running
    svc = _services.get(cam_id)
    if svc:
        svc.load_zones(get_zones_for_camera(cam_id))
    flash("Zone deleted.", "success")
    return redirect(url_for("db_management", tab="zones"))


# ── Event actions ─────────────────────────────────────────────────

@app.route("/db-management/events/<int:eid>/delete", methods=["POST"])
@admin_required
def db_event_delete(eid: int):
    delete_event(eid)
    flash("Event deleted.", "success")
    return redirect(url_for("db_management", tab="events"))


@app.route("/db-management/events/bulk-delete", methods=["POST"])
@admin_required
def db_events_bulk_delete():
    ids     = request.form.getlist("event_ids")
    deleted = 0
    for eid in ids:
        try:
            if delete_event(int(eid)):
                deleted += 1
        except (ValueError, TypeError):
            pass
    flash(f"Deleted {deleted} event(s).", "success")
    return redirect(url_for("db_management", tab="events"))


# ── Recording actions ─────────────────────────────────────────────

@app.route("/db-management/recordings/<int:rid>/delete", methods=["POST"])
@admin_required
def db_recording_delete(rid: int):
    rec = delete_recording_record(rid)
    if rec:
        vid = RECORDINGS_DIR / rec.filename
        if vid.exists():
            try: vid.unlink()
            except OSError: pass
        if rec.thumbnail:
            th = RECORDINGS_DIR / rec.thumbnail
            if th.exists():
                try: th.unlink()
                except OSError: pass
    flash("Recording deleted.", "success")
    return redirect(url_for("db_management", tab="recordings"))


# ── Backup / restore ──────────────────────────────────────────────

@app.route("/db-management/backup/create", methods=["POST"])
@admin_required
def db_backup_create():
    result = create_backup(app)
    if result["ok"]:
        size_kb = round(result["size"] / 1024, 1)
        flash(f"Backup created: {result['filename']} ({size_kb} KB)", "success")
    else:
        flash(f"Backup failed: {result['error']}", "danger")
    return redirect(url_for("db_management", tab="backups"))


@app.route("/db-management/backup/download/<path:filename>")
@admin_required
def db_backup_download(filename: str):
    # Validate filename to prevent path traversal
    from pathlib import Path as _P
    safe = _P(filename).name
    if safe != filename or not safe.endswith(".db"):
        abort(400)
    path = BACKUPS_DIR / safe
    if not path.exists():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=safe)


@app.route("/db-management/backup/restore", methods=["POST"])
@admin_required
def db_backup_restore():
    filename = request.form.get("filename", "").strip()
    if not filename:
        flash("No backup file specified.", "danger")
        return redirect(url_for("db_management", tab="backups"))
    # Stop all running monitoring services before restore
    running_cams = list(_services.keys())
    for cam_id in running_cams:
        try:
            _services[cam_id].stop()
            del _services[cam_id]
        except Exception:
            pass
    result = restore_backup(app, filename)
    if result["ok"]:
        flash(f"Database restored from '{filename}'. Please restart the application to reload all data.", "success")
    else:
        flash(f"Restore failed: {result['error']}", "danger")
    return redirect(url_for("db_management", tab="backups"))


@app.route("/db-management/backup/delete", methods=["POST"])
@admin_required
def db_backup_delete():
    filename = request.form.get("filename", "").strip()
    result   = delete_backup(filename)
    if result["ok"]:
        flash(f"Backup '{filename}' deleted.", "success")
    else:
        flash(f"Could not delete backup: {result['error']}", "danger")
    return redirect(url_for("db_management", tab="backups"))


# ── DB stats API (for the overview health panel) ──────────────────

@app.route("/api/db/stats")
@admin_required
def api_db_stats():
    overview = _db_overview()
    return jsonify(overview)


# ---------------------------------------------------------------------------
# Context processor — inject page_title default into every template
# ---------------------------------------------------------------------------

@app.context_processor
def inject_nav_globals():
    """Make page_title and breadcrumbs available even when not passed explicitly."""
    return {
        "nav_page_title": "",
        "nav_breadcrumbs": [],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)
