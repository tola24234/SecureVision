"""Regression tests for the two deployed live-monitoring JS errors.

Error 1 (critical): static/js/browser_camera.js threw
    Uncaught SyntaxError: Unexpected identifier 'switchCamera'
because _updateDetectionUI(...) was missing closing braces, leaving the
parser inside the method body when the class-level `async switchCamera()`
appeared. Guarded here by Node syntax checks AND a brace/paren balance
assertion so the suite still catches it on machines without Node.

Error 2 (secondary): rendered live-monitoring markup raised
    Uncaught ReferenceError: handleStreamError is not defined
because stream <img> tags carry inline onerror="handleStreamError(<id>)"
and are parsed BEFORE dashboard.js (loaded at the end of <body>) defines
the function. The handler now lives in ONE early inline script in
base.html, immediately after <body>, so it exists before any image can
fire an error event. Guarded here by rendered-HTML ordering checks and by
asserting no duplicate/dummy definitions remain.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS_DIR = ROOT / "static" / "js"
CAM_SRC = (JS_DIR / "browser_camera.js").read_text(encoding="utf-8")
DASH_SRC = (JS_DIR / "dashboard.js").read_text(encoding="utf-8")
BASE_SRC = (ROOT / "templates" / "base.html").read_text(encoding="utf-8")
DET_CENTER_SRC = (ROOT / "templates" / "detection_center.html").read_text(encoding="utf-8")


def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(re.sub(r"//.*$", "", line) for line in src.splitlines())


# ── Error 1: browser_camera.js syntax / class structure ────────────


def test_browser_camera_js_passes_node_syntax_check():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed; brace-balance test still covers this")
    for name in sorted(p.name for p in JS_DIR.glob("*.js")):
        proc = subprocess.run(
            [node, "--check", str(JS_DIR / name)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, f"node --check failed for {name}: {proc.stderr}"


def test_browser_camera_js_braces_and_parens_balance():
    code = _strip_js_comments(CAM_SRC)
    assert code.count("{") == code.count("}"), (
        "Unbalanced braces in browser_camera.js — the deployed SyntaxError "
        "'Unexpected identifier switchCamera' was caused by exactly this."
    )
    assert code.count("(") == code.count(")")


def test_browser_camera_class_structure_intact():
    assert "class BrowserCamera {" in CAM_SRC
    # Methods that must survive any refactor of the file.
    for method in (
        "async start()",
        "stop()",
        "_startFrameCapture()",
        "_captureAndUpload()",
        "async _uploadFrame(blob)",
        "_updateDetectionUI(detections)",
        "async switchCamera()",
        "static async getDevices()",
    ):
        assert method in CAM_SRC, f"BrowserCamera lost method: {method}"
    # The window export must come after the class body, never inside it.
    assert CAM_SRC.index("static async getDevices") < CAM_SRC.index(
        "window.BrowserCamera = BrowserCamera"
    )


def test_browser_camera_window_export_executes_after_class(tmp_path):
    # Executing the module in Node with a window stub proves the export
    # line is reachable top-level code (node --check only parses).
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    import json

    wrapper = tmp_path / "export_check.cjs"
    wrapper.write_text(
        "globalThis.window = {};\n"
        f"require({json.dumps(str(JS_DIR / 'browser_camera.js'))});\n"
        "if (!globalThis.window.BrowserCamera) { process.exit(3); }\n"
        "console.log(typeof globalThis.window.BrowserCamera);\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [node, str(wrapper)], capture_output=True, text=True,
    )
    assert proc.returncode == 0, (
        f"browser_camera.js failed to execute/export window.BrowserCamera: "
        f"{proc.stderr or proc.stdout}"
    )
    assert proc.stdout.strip() == "function"


# ---- Preserved guards from the earlier BrowserCamera-undefined fix ----


def test_dashboard_js_has_no_unguarded_browsercamera_reference():
    code = _strip_js_comments(DASH_SRC)
    offending = [
        line.strip()
        for line in code.splitlines()
        if re.search(r"\bBrowserCamera\b", line)
        and "typeof BrowserCamera" not in line
        and "browserCameraClass" not in line
    ]
    assert not offending, (
        "dashboard.js references the bare identifier BrowserCamera outside "
        "the typeof guard - this is what raised 'BrowserCamera is not "
        f"defined' on Render. Offending lines: {offending}"
    )
    assert "function browserCameraClass()" in code
    assert "browserCameraClass()" in code
    assert "Camera module failed to load" in code


def test_camera_module_served_and_dashboard_served(client):
    cam = client.get("/static/js/browser_camera.js")
    assert cam.status_code == 200
    assert "window.BrowserCamera = BrowserCamera" in cam.get_data(as_text=True)
    dash = client.get("/static/js/dashboard.js")
    assert dash.status_code == 200
    assert "browserCameraClass" in dash.get_data(as_text=True)


# ---- Error 2: handleStreamError definition ordering ----


def test_stream_error_handler_defined_exactly_once_early_in_base():
    assert len(re.findall(r"window\.handleStreamError\s*=", BASE_SRC)) == 1
    # The definition must sit before the content block so every page's
    # images parse after it.
    assert BASE_SRC.index("window.handleStreamError") < BASE_SRC.index(
        "{% block content %}"
    )
    # Real behaviour, not a dummy: hides the broken stream image and
    # reveals the placeholder, keyed by the camera id argument.
    body = BASE_SRC[BASE_SRC.index("window.handleStreamError"):]
    for needed in ("stream-' + cameraId", "placeholder-' + cameraId", "style.display"):
        assert needed in body


def test_no_duplicate_or_dummy_handler_definitions_remain():
    assert not re.search(r"function\s+handleStreamError", DASH_SRC)
    # No empty dummy functions anywhere on the detection-center page.
    assert not re.search(
        r"function\s+\w+\s*\([^)]*\)\s*\{\s*\}", DET_CENTER_SRC
    ), "detection_center.html still contains an empty dummy function"


def _assert_handler_precedes_stream_images(html: str, page: str):
    assert "window.handleStreamError" in html, f"{page}: early handler missing"
    # Real rendered attributes look like onerror="handleStreamError(3)";
    # the explanatory comment in base.html mentions onerror="handleStreamError(<id>)"
    # and must not be mistaken for an image tag.
    imgs = list(re.finditer(r'onerror="handleStreamError\(\d+\)"', html))
    if imgs:  # img tags only render when cameras exist
        handler = html.index("window.handleStreamError =")
        assert handler < imgs[0].start(), (
            f"{page}: handler defined after the first stream image tag — "
            "this ordering is what produced the ReferenceError."
        )


def test_live_monitoring_page_handler_order_and_scripts(authenticated_client):
    resp = authenticated_client.get("/live-monitoring")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    _assert_handler_precedes_stream_images(html, "/live-monitoring")
    cam = [s for s in re.findall(r'<script[^>]*\bsrc="([^"]+)"', html)
           if "browser_camera.js" in s]
    dash = [s for s in re.findall(r'<script[^>]*\bsrc="([^"]+)"', html)
            if "dashboard.js" in s]
    assert len(cam) == 1 and len(dash) == 1
    assert cam[0].rsplit("?", 1)[-1] == dash[0].rsplit("?", 1)[-1] == "v=20261227"


def test_dashboard_page_handler_order(authenticated_client):
    resp = authenticated_client.get("/dashboard")
    assert resp.status_code == 200
    _assert_handler_precedes_stream_images(
        resp.get_data(as_text=True), "/dashboard"
    )


def test_detection_center_page_renders_without_dummy_stubs(authenticated_client):
    resp = authenticated_client.get("/detection-center")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "window.handleStreamError" in html
    assert "function handleStreamError() {}" not in html
