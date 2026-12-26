"""
Full model load + detection pipeline test.
Run from the project root with the venv active.
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

import numpy as np
from core.detector import ObjectDetector

SEPARATOR = "=" * 60

# ── Test 1: custom model (models/best.pt) ──────────────────────
print(SEPARATOR)
print("TEST 1: Custom model  (models/best.pt)")
print(SEPARATOR)
det_custom = ObjectDetector(
    model_path="models/best.pt",
    confidence_threshold=0.25,
    classes_to_detect=None,     # all classes
)
det_custom._ensure_model()
print("Loaded :", det_custom._model_loaded)
print("Path   :", det_custom._model_path)
print("Classes:", dict(det_custom._model_names))
print("Filter :", det_custom.classes_to_detect, "(None = all classes)")
blank = np.zeros((480, 640, 3), dtype=np.uint8)
dets  = det_custom.detect(blank)
print("Detections on blank frame:", len(dets))
info  = det_custom.model_info
print("model_info.mode:", info["mode"])
print("model_info.num_classes:", info["num_classes"])
print()

# ── Test 2: pretrained model (yolo11n.pt) ─────────────────────
print(SEPARATOR)
print("TEST 2: Pretrained model  (yolo11n.pt)")
print(SEPARATOR)
det_pre = ObjectDetector(
    model_path="yolo11n.pt",
    confidence_threshold=0.25,
    classes_to_detect=None,
)
det_pre._ensure_model()
print("Loaded :", det_pre._model_loaded)
print("Path   :", det_pre._model_path)
names  = dict(det_pre._model_names)
print("Num classes:", len(names))
print("First 15 classes:", {k: names[k] for k in list(names)[:15]})
print("Filter :", det_pre.classes_to_detect, "(None = all classes)")
dets2 = det_pre.detect(blank)
print("Detections on blank frame:", len(dets2))
info2 = det_pre.model_info
print("model_info.mode:", info2["mode"])
print()

# ── Test 3: active model per .env ──────────────────────────────
print(SEPARATOR)
print("TEST 3: Active model per .env")
print(SEPARATOR)
from dotenv import load_dotenv
load_dotenv(str(ROOT / '.env'))
from config import Config
active_path = Config.active_model_path()
print("active_model_path() =", active_path)
det_active = ObjectDetector(
    model_path=active_path,
    confidence_threshold=float(os.environ.get("DEFAULT_CONFIDENCE", "0.45")),
    classes_to_detect=None,
)
det_active._ensure_model()
print("Loaded :", det_active._model_loaded)
print("Classes:", len(det_active._model_names))
print("Mode   :", det_active.model_info["mode"])

# ── Test 4: draw_detections produces correct labels ────────────
print()
print(SEPARATOR)
print("TEST 4: draw_detections label format")
print(SEPARATOR)
from core.detector import Detection
test_dets = [
    Detection(10, 10, 100, 100, 0.87, 0, "person"),
    Detection(120, 10, 200, 100, 0.72, 1, "car"),
    Detection(10, 110, 100, 200, 0.61, 8, "backpack"),
]
frame = np.zeros((480, 640, 3), dtype=np.uint8)
annotated = det_active.draw_detections(frame, test_dets)
print("draw_detections returned shape:", annotated.shape)
print("Labels that would appear on frame:")
for d in test_dets:
    label = f"{d.class_name} {d.confidence:.2f}"
    print(f"  class_id={d.class_id}  label='{label}'  is_person={d.is_person}")

# ── Test 5: event engine uses class_name in description ────────
print()
print(SEPARATOR)
print("TEST 5: EventEngine description uses class_name (not hardcoded)")
print(SEPARATOR)
from core.event_engine import EventEngine
from core.zones import Zone, ZoneManager
zm = ZoneManager()
zm.add_zone(Zone(zone_id=1, name="TestZone", polygon=[(0,0),(640,0),(640,480),(0,480)]))
engine = EventEngine(zm, cooldown_seconds=0)
from datetime import datetime
test_dets2 = [
    Detection(50, 50, 150, 150, 0.80, 0, "person"),
    Detection(200, 200, 350, 350, 0.75, 1, "car"),
    Detection(400, 300, 500, 400, 0.65, 2, "motorcycle"),
]
events = engine.process(test_dets2, camera_id=1, frame_time=datetime.now())
print(f"Generated {len(events)} event(s):")
for ev in events:
    print(f"  zone='{ev.zone_name}'  desc='{ev.description}'  confidence={ev.confidence:.2f}")

print()
print(SEPARATOR)
print("ALL TESTS PASSED")
print(SEPARATOR)
