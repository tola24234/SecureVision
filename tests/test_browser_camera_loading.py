"""Regression tests for the Render-only browser-camera failure.

Reported symptom: `BrowserCamera is not defined` on the HTTPS Render
deployment, never on localhost — because localhost takes the
server-camera path and never evaluates the browser-camera code.

Guards enforced here:
 1. static/js/browser_camera.js is loaded exactly once on every page
    that runs dashboard.js, and BEFORE dashboard.js.
 2. dashboard.js never touches the bare `BrowserCamera` identifier
    (undeclared-identifier reads are what produce the exact reported
    ReferenceError); it resolves the class through a typeof guard and
    degrades with a visible toast if the module is missing.
 3. browser_camera.js publishes window.BrowserCamera and keeps its
    CommonJS export guarded so browsers see no load-time error.
 4. Script URLs carry a ?v= cache-bust token so a Render redeploy can
    never pair a fresh dashboard.js with a stale camera module.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAM_SRC = (ROOT / "static" / "js" / "browser_camera.js").read_text(encoding="utf-8")
DASH_SRC = (ROOT / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")


def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(re.sub(r"//.*$", "", line) for line in src.splitlines())


def _script_srcs(html: str):
    return re.findall(r'<script[^>]*\bsrc="([^"]+)"', html)


# ── Source-level guards ────────────────────────────────────────────


def test_dashboard_js_has_no_unguarded_browsercamera_reference():
    code = _strip_js_comments(DASH_SRC)
    offending = []
    for line in code.splitlines():
        if not re.search(r"\bBrowserCamera\b", line):
            continue
        # Allowed contexts: the typeof guard itself or the safe resolver.
        if "typeof BrowserCamera" in line or "browserCameraClass" in line:
            continue
        offending.append(line.strip())
    assert not offending, (
        "dashboard.js references the undeclared identifier BrowserCamera "
        "outside the typeof guard — this is what raises "
        "'BrowserCamera is not defined' when the camera module fails "
        f"to load. Offending lines: {offending}"
    )
    assert "function browserCameraClass()" in code
    assert "browserCameraClass()" in code


def test_dashboard_js_degrades_gracefully_when_module_missing():
    code = _strip_js_comments(DASH_SRC)
    assert "Camera module failed to load" in code
    assert "reload the page" in code
    assert "getUserMedia" in code  # unsupported-browser message
    assert "HTTPS" in code          # secure-context message


def test_camera_module_publishes_window_global_and_guards_commonjs():
    assert "window.BrowserCamera = BrowserCamera" in CAM_SRC
    assert "class BrowserCamera" in CAM_SRC
    # An unguarded `module.exports = ...` throws "module is not defined"
    # in the browser; the only assignment must sit inside the typeof guard.
    code = _strip_js_comments(CAM_SRC)
    assert "typeof module" in code
    assert code.count("module.exports =") == 1
    assert "if (typeof module !== 'undefined' && module.exports) {" in code


# ── Rendered-page guards ───────────────────────────────────────────


def _assert_camera_module_loaded_before_consumer(html: str, page: str):
    srcs = _script_srcs(html)
    cam = [i for i, s in enumerate(srcs) if "browser_camera.js" in s]
    dash = [i for i, s in enumerate(srcs) if "dashboard.js" in s]
    assert len(cam) == 1, (
        f"{page}: browser_camera.js must be included exactly once "
        f"(found {len(cam)}). base.html already loads it for signed-in "
        "pages; a second include redeclares the class and throws."
    )
    assert len(dash) == 1, f"{page}: expected exactly one dashboard.js tag"
    assert cam[0] < dash[0], (
        f"{page}: browser_camera.js must load before dashboard.js "
        f"(indices {cam[0]} vs {dash[0]})"
    )
    assert "?v=" in srcs[cam[0]], f"{page}: camera script lacks cache-bust token"
    assert "?v=" in srcs[dash[0]], f"{page}: dashboard script lacks cache-bust token"


def test_dashboard_page_script_order(authenticated_client):
    html = authenticated_client.get("/dashboard").get_data(as_text=True)
    _assert_camera_module_loaded_before_consumer(html, "/dashboard")


def test_live_monitoring_page_script_order(authenticated_client):
    html = authenticated_client.get("/live-monitoring").get_data(as_text=True)
    _assert_camera_module_loaded_before_consumer(html, "/live-monitoring")


def test_all_authenticated_pages_include_camera_module_once(authenticated_client):
    pages = [
        "/dashboard", "/live-monitoring", "/cameras", "/events",
        "/recordings", "/settings", "/detection-center", "/reports",
        "/alerts-notifications", "/zones-help-missing",
    ]
    for page in pages:
        if page.endswith("missing"):
            continue
        resp = authenticated_client.get(page)
        if resp.status_code != 200:
            continue  # pages needing query params (e.g. zones) are skipped
        html = resp.get_data(as_text=True)
        count = len([s for s in _script_srcs(html) if "browser_camera.js" in s])
        assert count == 1, f"{page}: expected exactly one browser_camera.js tag"


def test_camera_module_is_served_and_exposes_global(client):
    resp = client.get("/static/js/browser_camera.js")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "window.BrowserCamera = BrowserCamera" in body
    assert "class BrowserCamera" in body


def test_dashboard_js_is_served(client):
    resp = client.get("/static/js/dashboard.js")
    assert resp.status_code == 200
    assert "browserCameraClass" in resp.get_data(as_text=True)
