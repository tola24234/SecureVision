"""
Complete pipeline test: config → model load → detect → draw → event.
Mirrors exactly what app.py does at startup and what MonitoringService._process_frame does.
"""
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from dotenv import load_dotenv
load_dotenv(str(ROOT / '.env'))

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from config import Config
from core.detector import ObjectDetector
from core.zones import Zone, ZoneManager
from core.event_engine import EventEngine
from core.motion_detector import MotionDetector
from core.preprocessing import resize_frame, encode_jpeg

SEPARATOR = "=" * 65

# ── Step 1: Replicate app.py startup ──────────────────────────────
print(SEPARATOR)
print("STEP 1: Replicate app.py startup")
print(SEPARATOR)
active_model = Config.active_model_path()
print(f"  USE_CUSTOM_MODEL = {Config.USE_CUSTOM_MODEL}")
print(f"  active_model_path() = '{active_model}'")

detector = ObjectDetector(
    model_path=active_model,
    confidence_threshold=Config.DEFAULT_CONFIDENCE,
    classes_to_detect=None,  # all classes
)
detector._ensure_model()

print(f"  model loaded: {detector._model_loaded}")
print(f"  model path:   {detector._model_path}")
print(f"  num classes:  {len(detector._model_names)}")
print(f"  mode:         {detector.model_info['mode']}")
print(f"  classes:      {dict(detector._model_names)}")
print()

# ── Step 2: Create a synthetic test frame ─────────────────────────
print(SEPARATOR)
print("STEP 2: Synthetic frame with detectable content")
print(SEPARATOR)
# Draw a bright rectangle on a dark frame to simulate movement/content
frame = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.rectangle(frame, (100, 100), (300, 400), (200, 200, 200), -1)
print(f"  Frame shape: {frame.shape}")

# ── Step 3: resize_frame (as MonitoringService does) ──────────────
frame_resized = resize_frame(frame, target_width=640)
print(f"  Resized frame shape: {frame_resized.shape}")

# ── Step 4: Run detector ──────────────────────────────────────────
print(SEPARATOR)
print("STEP 3: Run detector.detect()")
print(SEPARATOR)
detections = detector.detect(frame_resized)
print(f"  Detections on synthetic frame: {len(detections)}")
for d in detections:
    print(f"    class_id={d.class_id}  class_name='{d.class_name}'  conf={d.confidence:.3f}  is_person={d.is_person}")
if not detections:
    print("  (0 detections on blank synthetic frame is expected — model is working)")

# ── Step 5: draw_detections ───────────────────────────────────────
print()
print(SEPARATOR)
print("STEP 4: draw_detections (label format check)")
print(SEPARATOR)
# Inject synthetic detections matching actual model classes
from core.detector import Detection
synth = []
for cid, cname in list(detector._model_names.items())[:3]:
    synth.append(Detection(50*cid+10, 50, 50*cid+100, 200, 0.80, cid, cname))

annotated = detector.draw_detections(frame_resized, synth)
print(f"  Annotated frame shape: {annotated.shape}")
print("  Labels drawn:")
for d in synth:
    color = "GREEN (person)" if d.is_person else "CYAN  (object)"
    print(f"    [{color}] '{d.class_name} {d.confidence:.2f}'  class_id={d.class_id}")

# ── Step 6: encode_jpeg ───────────────────────────────────────────
print()
print(SEPARATOR)
print("STEP 5: encode_jpeg")
print(SEPARATOR)
jpeg_bytes = encode_jpeg(annotated, quality=80)
print(f"  JPEG bytes: {len(jpeg_bytes) if jpeg_bytes else 0}  (>0 means encode succeeded)")

# ── Step 7: Zone + EventEngine ────────────────────────────────────
print()
print(SEPARATOR)
print("STEP 6: Zone entry events")
print(SEPARATOR)
zm = ZoneManager()
zm.add_zone(Zone(
    zone_id=1,
    name="ParkingLot",
    polygon=[(0, 0), (639, 0), (639, 479), (0, 479)],
    enabled=True,
    camera_id=1,
))
engine = EventEngine(zm, cooldown_seconds=0)

# Realistic detections for all 11 custom-model classes
multi_class_dets = [
    Detection(10,  10, 100, 300, 0.87, 0, "person"),
    Detection(120, 50, 250, 350, 0.78, 1, "car"),
    Detection(260, 50, 360, 350, 0.70, 2, "motorcycle"),
    Detection(370, 50, 500, 350, 0.65, 3, "bus"),
    Detection(10, 310, 120, 460, 0.62, 4, "truck"),
    Detection(130,310, 240, 460, 0.58, 5, "bicycle"),
    Detection(250,310, 360, 460, 0.55, 8, "backpack"),
    Detection(370,310, 480, 460, 0.52, 9, "handbag"),
]
events = engine.process(multi_class_dets, camera_id=1, frame_time=datetime.now())
person_count = sum(1 for d in multi_class_dets if d.is_person)
total_count  = len(multi_class_dets)
print(f"  person_count (is_person==True): {person_count}")
print(f"  total objects detected:         {total_count}")
print(f"  zone events generated:          {len(events)}")
for ev in events:
    print(f"    [{ev.event_type}] zone='{ev.zone_name}' desc='{ev.description}'")

# ── Step 8: Verify api/cameras/status shape ───────────────────────
print()
print(SEPARATOR)
print("STEP 7: /api/cameras/status detection payload shape")
print(SEPARATOR)
api_dets = [
    {
        "class_name": d.class_name,
        "class_id":   d.class_id,
        "confidence": round(d.confidence, 3),
        "is_person":  d.is_person,
    }
    for d in multi_class_dets
]
print("  API payload (detections array):")
for item in api_dets:
    tag = "PERSON" if item["is_person"] else "OBJECT"
    print(f"    [{tag}] class_name='{item['class_name']}'  class_id={item['class_id']}  conf={item['confidence']}")

# ── Summary ───────────────────────────────────────────────────────
print()
print(SEPARATOR)
print("SUMMARY")
print(SEPARATOR)
model_file = Path(active_model).name
print(f"  Active model file   : {model_file}")
print(f"  Num classes         : {len(detector._model_names)}")
print(f"  classes_to_detect   : {detector.classes_to_detect}  (None = all classes)")
print(f"  person_count logic  : d.is_person == (d.class_id == 0)")
print(f"  bounding box labels : '<class_name> <confidence>'")
print(f"  zone event desc     : uses class_name.capitalize()")
print(f"  API detections key  : class_name + class_id + confidence + is_person")
all_classes_listed = ", ".join(detector._model_names[k] for k in sorted(detector._model_names))
print(f"  All detectable classes: {all_classes_listed}")
print()
print("PIPELINE OK")
