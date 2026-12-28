"""Regression tests for the black browser-camera preview.

Root cause: BrowserCamera.start() built its <video> (srcObject bound to
the getUserMedia MediaStream) and its annotated overlay <canvas> with
document.createElement(...) but NEVER inserted either into the document.
The raw preview therefore only ever appeared in Chrome's permission
popup, and the overlay was painted onto a detached canvas. The dashboard
card showed nothing but the dark card background while status said
"running", because that status reflects the backend session object, not
the presence of a rendered feed.

Coverage here:
 - Server pipeline E2E: browser session -> uploaded frame -> detection ->
   annotated JPEG stored -> /stream/<id> serves multipart JPEG frames.
 - Client pipeline E2E (Node + DOM stub): getUserMedia -> start() ->
   video attributes -> attachPreview() inserts video+canvas into this
   camera's container (idempotently) -> stop() detaches both and stops
   the stream tracks; attach failure returns false so the MJPEG fallback
   path stays available.
 - Rendered Dashboard/Live Monitoring pages expose a per-camera
   browser-preview container, and duplicate-start/stream guards exist.
"""

import base64
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAM_SRC = (ROOT / "static" / "js" / "browser_camera.js").read_text(encoding="utf-8")
DASH_SRC = (ROOT / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
CSS_SRC = (ROOT / "static" / "css" / "style.css").read_text(encoding="utf-8")


# ── Server pipeline: upload -> detection -> annotated JPEG -> MJPEG ──


def _jpeg_bytes():
    import cv2
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 1] = 200  # non-black content so the frame is a real image
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def _add_camera(app, client, name):
    resp = client.post(
        "/cameras/add",
        data={"name": name, "source": "browser", "location_label": "test"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    from database.models import Camera

    with app.app_context():
        cam = Camera.query.filter_by(name=name).first()
        assert cam is not None
        return cam.id


def test_browser_session_upload_and_mjpeg_stream_render(app, authenticated_client):
    cam_id = _add_camera(app, authenticated_client, "preview-e2e")

    started = authenticated_client.post(f"/cameras/{cam_id}/start_browser")
    assert started.status_code == 200
    assert started.get_json()["status"] in ("started", "already_running")

    # Feed one synthetic camera frame through the real processing route.
    payload = {"frame": (io.BytesIO(_jpeg_bytes()), "frame.jpg"),
               "frame_number": "1", "timestamp": "1"}
    up = authenticated_client.post(f"/cameras/{cam_id}/upload_frame", data=payload)
    assert up.status_code == 200
    data = up.get_json()
    assert data["success"] is True
    assert isinstance(data["detections"]["objects"], list)
    assert data["annotated_jpeg"], "annotated JPEG must be returned to the client"

    annotated = base64.b64decode(data["annotated_jpeg"])
    assert annotated[:2] == b"\xff\xd8", "returned overlay frame is not a JPEG"

    # The same annotated JPEG must be served by the MJPEG endpoint that the
    # <img id="stream-<id>"> fallback consumes.
    stream = authenticated_client.get(f"/stream/{cam_id}")
    assert stream.status_code == 200
    assert stream.mimetype.startswith("multipart/x-mixed-replace")
    # Bounded read: the MJPEG generator runs until the client disconnects,
    # so pull only the parts we need and stop iterating.
    parts = []
    for _ in range(300):
        try:
            chunk = next(stream.response)
        except StopIteration:
            break
        parts.append(chunk)
        if b"".join(parts).find(annotated) != -1 and b"--frame" in b"".join(parts):
            break
    body = b"".join(parts)
    assert b"--frame" in body
    assert annotated in body, "uploaded annotated frame never reached /stream"

    # Status reflects the live session (not a faked running state).
    status = authenticated_client.get(f"/cameras/{cam_id}/status")
    sj = status.get_json()
    assert sj["is_running"] is True and sj["status"] == "running"
    assert sj["frames"] >= 1

    stopped = authenticated_client.post(f"/cameras/{cam_id}/stop")
    assert stopped.status_code == 200
    after = authenticated_client.get(f"/cameras/{cam_id}/status").get_json()
    assert after["is_running"] is False and after["status"] == "stopped"


def test_browser_session_reports_stopped_after_stop(app, authenticated_client):
    cam_id = _add_camera(app, authenticated_client, "preview-stop-check")
    authenticated_client.post(f"/cameras/{cam_id}/start_browser")
    authenticated_client.post(f"/cameras/{cam_id}/stop")
    status = authenticated_client.get(f"/cameras/{cam_id}/status").get_json()
    assert status["status"] == "stopped" and status["is_running"] is False


# ── Client pipeline: attach/detach preview inside the card ──────────


DOM_STUB = r"""
function makeContainer() {
  const el = {
    tagName: 'DIV', style: {}, children: [], parentElement: null,
    classSet: new Set(),
    classList: {
      add(c){ el.classSet.add(c); },
      remove(c){ el.classSet.delete(c); },
      contains(c){ return el.classSet.has(c); },
    },
    appendChild(ch){ ch.parentElement = el; el.children.push(ch); },
    removeChild(ch){
      const i = el.children.indexOf(ch);
      if (i >= 0) el.children.splice(i, 1);
      ch.parentElement = null;
    },
  };
  return el;
}
function makeVideo() {
  const el = {
    tagName: 'VIDEO', style: {}, attrs: {}, children: [], parentElement: null,
    autoplay: false, muted: false, playsInline: false,
    setAttribute(k, v){ el.attrs[k] = v; },
    play(){ return Promise.resolve(); },
  };
  Object.defineProperty(el, 'srcObject', {
    set(v){ el._srcObject = v; setTimeout(() => {
      if (el.onloadedmetadata) el.onloadedmetadata();
    }, 0); },
    get(){ return el._srcObject; },
  });
  return el;
}
function makeCanvas() {
  return {
    tagName: 'CANVAS', style: {}, attrs: {}, children: [], parentElement: null,
    width: 0, height: 0,
    setAttribute(k, v){ this.attrs[k] = v; },
    getContext(){ return { drawImage(){} }; },
    toBlob(cb){ cb(null); },   // skip upload path inside this harness
  };
}
const containers = { 'browser-preview-7': makeContainer() };
const videoEls = [];
globalThis.window = { location: { protocol: 'https:', hostname: 'render.example' } };
const navStub = {
  mediaDevices: { getUserMedia: async () => ({
    getTracks: () => [{ stop(){ globalThis.__trackStopped = true; } }],
  }) },
};
try { Object.defineProperty(globalThis, 'navigator', { value: navStub, configurable: true, writable: true }); }
catch (e) { globalThis.navigator = navStub; }
globalThis.document = {
  createElement(tag){
    if (tag === 'video') { const v = makeVideo(); videoEls.push(v); return v; }
    if (tag === 'canvas') return makeCanvas();
    return makeContainer();
  },
  getElementById(id){ return containers[id] || null; },
};
"""


def test_browser_camera_attach_detach_preview_in_node(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    wrapper = tmp_path / "preview_check.cjs"
    wrapper.write_text(
        DOM_STUB
        + f"const BC = require({json.dumps(str(ROOT / 'static' / 'js' / 'browser_camera.js'))});\n"
        + r"""
(async () => {
  const cam = new BC(7);
  const res = await cam.start();
  if (!res.success) { console.error('start failed:', res.error); process.exit(2); }

  const video = videoEls[videoEls.length - 1];
  if (!video.srcObject || typeof video.srcObject.getTracks !== 'function') {
    console.error('MediaStream not bound via srcObject'); process.exit(3);
  }
  for (const a of ['autoplay', 'muted', 'playsinline']) {
    if (!(a in video.attrs)) { console.error('missing attr', a); process.exit(4); }
  }

  const container = containers['browser-preview-7'];
  if (cam.attachPreview('browser-preview-7') !== true) { console.error('attach failed'); process.exit(5); }
  if (container.children.length !== 2 ||
      container.children[0].tagName !== 'VIDEO' ||
      container.children[1].tagName !== 'CANVAS') {
    console.error('preview children wrong:', container.children.map(c => c.tagName)); process.exit(6);
  }
  if (!container.classList.contains('sv-browser-preview') || container.style.display !== 'flex') {
    console.error('preview container state wrong'); process.exit(7);
  }
  // Idempotent attach must not duplicate the pair.
  cam.attachPreview('browser-preview-7');
  if (container.children.length !== 2) { console.error('duplicate preview nodes'); process.exit(8); }

  cam.stop();
  if (container.children.length !== 0 || container.style.display !== 'none') {
    console.error('preview not detached on stop'); process.exit(9);
  }
  if (!globalThis.__trackStopped) { console.error('stream tracks not stopped'); process.exit(10); }
  console.log('preview-ok');
  process.exit(0);
})().catch(e => { console.error(e); process.exit(11); });
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node, str(wrapper)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "preview-ok" in proc.stdout


def test_attach_preview_returns_false_without_container(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    wrapper = tmp_path / "no_container_check.cjs"
    wrapper.write_text(
        DOM_STUB.replace("containers['browser-preview-7']", "undefined")
        + "const BC = require("
        + json.dumps(str(ROOT / "static" / "js" / "browser_camera.js"))
        + ");\n"
        + r"""
(async () => {
  const cam = new BC(7);
  const res = await cam.start();
  if (!res.success) { console.error('start failed:', res.error); process.exit(2); }
  // No container in the stub (getElementById returns null) -> attach must
  // report failure so dashboard.js keeps the MJPEG fallback.
  if (cam.attachPreview('browser-preview-missing') !== false) { process.exit(3); }
  cam.stop();   // clears the capture interval so Node can exit
  console.log('fallback-ok');
  process.exit(0);
})().catch(e => { console.error(e); process.exit(11); });
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node, str(wrapper)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "fallback-ok" in proc.stdout


# ── Source/template guards ─────────────────────────────────────────


def test_dashboard_js_wires_preview_and_duplicate_stream_guards():
    assert "browserCameras[cameraId];" in DASH_SRC
    assert "Browser camera is already running." in DASH_SRC
    assert "camera.attachPreview(`browser-preview-${cameraId}`)" in DASH_SRC
    assert "attachStream(cameraId);" in DASH_SRC  # MJPEG fallback retained
    # Stop must restore the idle card state, not leave a black area.
    assert "preview.style.display = 'none'" in DASH_SRC
    assert "ph.style.display = 'flex'" in DASH_SRC


def test_browser_camera_module_has_attach_detach_and_video_attrs():
    assert "attachPreview(containerId)" in CAM_SRC
    assert "detachPreview()" in CAM_SRC
    assert "srcObject = this.stream" in CAM_SRC
    for attr in ("autoplay", "muted", "playsinline"):
        assert f"setAttribute('{attr}', '')" in CAM_SRC
    assert "this.detachPreview();" in CAM_SRC  # called from stop()


def test_preview_css_rules_exist():
    for selector in (".sv-browser-preview", ".sv-browser-preview-video",
                     ".sv-browser-preview-overlay"):
        assert selector + " {" in CSS_SRC
    assert "object-fit: contain" in CSS_SRC
    assert "pointer-events: none" in CSS_SRC


def _assert_preview_container_on_pages(authenticated_client, page):
    resp = authenticated_client.get(page)
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    previews = re.findall(r'id="browser-preview-(\d+)"', html)
    placeholders = re.findall(r'id="placeholder-(\d+)"', html)
    if placeholders:  # only when cameras are configured
        assert previews, f"{page}: no browser-preview containers rendered"
        assert sorted(previews) == sorted(placeholders)


def test_dashboard_page_renders_preview_containers(authenticated_client):
    _assert_preview_container_on_pages(authenticated_client, "/dashboard")


def test_live_monitoring_page_renders_preview_containers(authenticated_client):
    _assert_preview_container_on_pages(authenticated_client, "/live-monitoring")
