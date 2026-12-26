"""
End-to-end test against the RUNNING local Flask app (http://127.0.0.1:5000).

Logs in, starts the server-camera pipeline, polls /api/cameras/status,
downloads an annotated snapshot, stops the camera, and verifies the events
DB captured descriptions with class names.

Uses urllib + cookiejar so no extra packages are required.
"""
import json, sys, time, urllib.request, urllib.parse, http.cookiejar, sqlite3, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent

BASE = 'http://127.0.0.1:5000'
DB   = str(ROOT / 'instance' / 'security_monitoring.db')

cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

def post(path, data=None):
    body = urllib.parse.urlencode(data or {}).encode()
    req = urllib.request.Request(BASE + path, data=body,
                                 headers={'Content-Type': 'application/x-www-form-urlencoded'})
    return opener.open(req, timeout=30)

def get_json(path):
    with opener.open(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())

def get_bytes(path):
    with opener.open(BASE + path, timeout=60) as r:
        return r.read()

SEP = '=' * 70

print(SEP); print('E2E APP TEST'); print(SEP)

# 1. login
resp = post('/login', {'username': 'admin', 'password': 'admin123'})
print('login status:', resp.status)

# 2. model info as the app sees it
info = get_json('/api/model/info')
print('model_info path :', info.get('path'))
print('model_info classes:', info.get('num_classes'), ' mode:', info.get('mode'),
      ' active_setting:', info.get('active_setting'))

# 3. find a webcam camera row (source '0')
conn = sqlite3.connect(DB)
cams = conn.execute("SELECT id, name, source FROM cameras WHERE enabled=1").fetchall()
conn.close()
print('enabled cameras:', cams)
webcam_ids = [c[0] for c in cams if str(c[2]).strip().isdigit()]
if not webcam_ids:
    print('FATAL: no webcam-index camera row found'); sys.exit(2)
cam_id = webcam_ids[0]
print('using camera id:', cam_id)

# 4. start camera
r = post(f'/cameras/{cam_id}/start')
print('start ->', r.status, r.read().decode()[:80])

# 5. poll status for up to ~25s, capture detections payloads
best_payload = None
frames_seen = 0
for attempt in range(25):
    time.sleep(1)
    try:
        status = get_json(f'/cameras/{cam_id}/status')
    except Exception as e:
        print('status poll error:', e); continue
    frames_seen = max(frames_seen, status.get('frames', 0))
    st = get_json('/api/cameras/status')
    info2 = st.get(str(cam_id), {})
    dets = info2.get('detections', [])
    line = ' | '.join(f"{d['class_name']}({d['confidence']})" for d in dets)
    print(f"poll {attempt:02d}: status={status.get('status')} frames={status.get('frames')} "
          f"persons={status.get('persons')} motion={status.get('motion')} dets=[{line}]")
    if dets:
        best_payload = dets

# 6. annotated snapshot
try:
    jpg = get_bytes(f'/api/cameras/{cam_id}/snapshot')
    out = str(ROOT / 'diag_out' / 'e2e_snapshot.jpg')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'wb').write(jpg)
    print('snapshot saved:', out, len(jpg), 'bytes (JPEG annotated by server)')
except Exception as e:
    print('snapshot failed:', e)

# 7. stop camera
r = post(f'/cameras/{cam_id}/stop')
print('stop ->', r.status, r.read().decode()[:80])

# 8. verify events DB descriptions
conn = sqlite3.connect(DB)
rows = conn.execute(
    "SELECT event_type, description, confidence FROM events ORDER BY id DESC LIMIT 8"
).fetchall()
conn.close()
print()
print('latest events in DB:')
for r_ in rows:
    print('  ', r_)

print()
print(SEP); print('E2E VERDICT'); print(SEP)
ok_frames = frames_seen > 0
print(f'frames processed by MonitoringService : {frames_seen}  ({ok_frames})')
model_ok = str(info.get('path', '')).endswith('yolo11n.pt')
print(f'active model is yolo11n.pt             : {model_ok}')
print(f'non-person class seen in API payloads  : '
      f'{bool(best_payload and any(not d["is_person"] for d in best_payload))}')
print(f'detections payload present at all      : {best_payload is not None}')
