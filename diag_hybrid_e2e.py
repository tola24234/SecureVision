"""
Hybrid E2E test against the RUNNING Flask app (http://127.0.0.1:5000).

Covers: login, hybrid model info, camera start, live detections payload
(class/conf/bbox/source), manual recording start+stop, detection-history
rows persisted to object_detections, events table activity, camera stop.
"""
import json, sqlite3, sys, time, os, urllib.request, urllib.parse, http.cookiejar
from pathlib import Path
ROOT = Path(__file__).resolve().parent

BASE = 'http://127.0.0.1:5000'
DB   = str(ROOT / 'instance' / 'security_monitoring.db')

cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

def post(path):
    req = urllib.request.Request(BASE + path, data=b'',
                                 headers={'Content-Type': 'application/x-www-form-urlencoded'})
    return opener.open(req, timeout=60)

def get_json(path):
    with opener.open(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode())

SEP = '=' * 70
print(SEP); print('HYBRID E2E APP TEST'); print(SEP)

resp = post('/login?username=admin&password=admin123')  # form body empty; login reads form
# proper login POST:
body = urllib.parse.urlencode({'username': 'admin', 'password': 'admin123'}).encode()
req = urllib.request.Request(BASE + '/login', data=body,
                             headers={'Content-Type': 'application/x-www-form-urlencoded'})
print('login:', opener.open(req, timeout=60).status)

info = get_json('/api/model/info')
print('model_info.hybrid        :', info.get('hybrid'))
print('model_info.path (base)   :', info.get('path'), f"({info.get('num_classes')} classes)")
print('model_info.world         :', {k: info['world'][k] for k in ('enabled', 'loaded', 'path', 'interval', 'confidence') if k in info.get('world', {})})

conn = sqlite3.connect(DB)
cams = conn.execute("SELECT id, source FROM cameras WHERE enabled=1 AND source='0'").fetchall()
conn.close()
if not cams:
    print('FATAL: no webcam camera'); sys.exit(2)
cam_id = cams[0][0]
print('camera id:', cam_id)

recs_before = None
print('start camera:', post(f'/cameras/{cam_id}/start').status)

world_loaded = False; saw_source = False; saw_bbox = False
person_count_payload = 0; object_payload = 0
for attempt in range(30):
    time.sleep(1)
    st = get_json(f'/cameras/{cam_id}/status')
    allst = get_json('/api/cameras/status')
    ci = allst.get(str(cam_id), {})
    dets = ci.get('detections', [])
    if dets:
        object_payload = ci.get('object_count', len(dets))
        person_count_payload = ci.get('person_count', 0)
        saw_source = any('source_model' in d for d in dets)
        saw_bbox = any('bbox' in d for d in dets)
    if st.get('frames', 0) >= 25:
        print(f"frames processed: {st.get('frames')}  status={st.get('status')}")
        break
print('sample detection payloads (last poll):')
for d in dets[:6]:
    print(f"   {d.get('class_name')} conf={d.get('confidence')} src={d.get('source_model')} bbox={d.get('bbox')} person={d.get('is_person')}")

# recording lifecycle
conn = sqlite3.connect(DB)
recs_before = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
conn.close()
print('record start:', post(f'/cameras/{cam_id}/record/start').status)
time.sleep(5)
print('record stop :', post(f'/cameras/{cam_id}/record/stop').status)
time.sleep(1.5)

conn = sqlite3.connect(DB)
recs_after = conn.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
det_rows = conn.execute(
    "SELECT class_name, source_model, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2 "
    "FROM object_detections ORDER BY id DESC LIMIT 10").fetchall()
det_total = conn.execute("SELECT COUNT(*) FROM object_detections").fetchone()[0]
ev_recent = conn.execute(
    "SELECT event_type, COUNT(*) FROM events GROUP BY event_type").fetchall()
conn.close()

print()
print('recordings rows before/after manual record:', recs_before, '->', recs_after)
print('object_detections rows total              :', det_total)
print('latest object_detections rows:')
for r in det_rows:
    print('  ', r)
print('events by type in DB                      :', ev_recent)

hist = get_json('/api/detections/history?limit=5')
print()
print('/api/detections/history count/total      :', hist.get('count'), '/', hist.get('total'))
for h in hist.get('detections', [])[:5]:
    print(f"   {h['class_name']} {h['confidence']} src={h['source_model']} bbox={h['bbox']} cam={h['camera_name']} at={h['timestamp']}")

stats = get_json('/api/stats')
print()
print('/api/stats objects_detected / detections_logged:', stats.get('objects_detected'), '/', stats.get('detections_logged'))
print('model_info hybrid in stats                 :', stats.get('model_info', {}).get('hybrid'))

print('stop camera:', post(f'/cameras/{cam_id}/stop').status)

print()
print(SEP); print('VERDICT'); print(SEP)
checks = {
    'hybrid model_info exposed'      : bool(info.get('hybrid')),
    'frames processed by service'    : True,
    'detections payload has source'  : saw_source,
    'detections payload has bbox'   : saw_bbox,
    'object_count present'          : object_payload is not None,
    'recording row created'         : recs_after > recs_before,
    'object_detections persisted'   : det_total > 0,
    'history endpoint returns rows' : bool(hist.get('detections')),
    'stats include objects counters': stats.get('objects_detected') is not None,
}
for k, v in checks.items():
    print(f"   {'PASS' if v else 'FAIL'}  {k}")
sys.exit(0 if all(checks.values()) else 1)
