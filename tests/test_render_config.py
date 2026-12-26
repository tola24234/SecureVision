"""Guards for the Render deployment configuration.

These tests keep render.yaml aligned with the memory budget of Render's
512 MB free instances and with the Git-LFS weight-fetch build step, so a
future edit cannot silently re-enable a memory-hungry model on the free
plan or drop the checksum-verified weight downloads.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = {
    "models/best.pt":
        "6871f39a7c467b2c26fe2e1ac18021423dd76f0a6c02293ced8e43d2ca64e58a",
    "models/best (3).pt":
        "c9e2625bdda048260b5fda0a6671bc1a5fecf410483fa656e5811f229286d8dc",
    "models/resnet18_behavior_classifier.pth":
        "32978ca970fffa609768b1807937a691c4dd12e4f32a58f6f7828443086ecd3e",
}


def _service():
    doc = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    (svc,) = doc["services"]
    return svc


def _env(service):
    return {
        v["key"]: v.get("value")
        for v in service["envVars"]
        if "value" in v
    }


def test_health_check_uses_unauthenticated_healthz():
    assert _service()["healthCheckPath"] == "/healthz"


def test_memory_heavy_models_disabled_by_default_on_free_plan():
    env = _env(_service())
    # YOLO-World pulls a 354 MB CLIP checkpoint; the behavior classifier
    # adds torchvision + a 44.8 MB checkpoint. Both bust the 512 MB cap.
    assert env["YOLO_WORLD_ENABLED"] == "false"
    assert env["BEHAVIOR_ENABLED"] == "false"
    # The light secondary model stays on.
    assert env["STUDY_MODEL_ENABLED"] == "true"
    assert env["STUDY_MODEL_PATH"] == "models/best (3).pt"
    assert env["BEHAVIOR_MODEL_PATH"] == "models/resnet18_behavior_classifier.pth"
    # CPU-only inference and the reduced grid stay enforced.
    assert env["YOLO_DEVICE"] == "cpu"
    assert env["YOLO_IMGSZ"] == "416"
    # Single gunicorn worker keeps model memory single-copy.
    assert "workers 1" in _service()["startCommand"]


def test_build_fetches_lfs_weights_with_checksums():
    build = _service()["buildCommand"]
    for path, digest in EXPECTED_SHA256.items():
        assert path in build, f"build must reference {path}"
        assert digest in build, f"build must verify sha256 of {path}"
    # Every referenced weight URL points at this repository's LFS media.
    assert build.count("media.githubusercontent.com/media/tola24234/SecureVision") >= 3


def test_healthz_serves_200_without_login(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}
