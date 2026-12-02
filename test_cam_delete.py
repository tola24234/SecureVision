"""Test camera deletion."""
from app import app
app.config['TESTING'] = True
c = app.test_client()
c.post('/login', data={'username':'admin','password':'admin123'})

with app.app_context():
    from database.models import Camera, EventRecord, Recording
    before_cams   = Camera.query.count()
    before_events = EventRecord.query.count()
    cam1          = Camera.query.get(1)
    cam1_events   = EventRecord.query.filter_by(camera_id=1).count()
    print(f"BEFORE: cameras={before_cams}  events={before_events}")
    cam1_name = cam1.name if cam1 else 'NOT FOUND'
    print(f"  Camera id=1: name={cam1_name!r}  events={cam1_events}")

# Delete camera id=1 (Sample Camera 1 — currently disabled)
r = c.post('/cameras/1/delete', follow_redirects=True)
body = r.data.decode(errors='replace')
errs = [e for e in ['Traceback','Internal Server Error','TemplateSyntaxError'] if e in body]
print(f"\nDELETE /cameras/1/delete: HTTP {r.status_code}")
print(f"  Errors in response: {errs if errs else 'None'}")
print(f"  Flash message: {'deleted successfully' in body}")

with app.app_context():
    from database.models import Camera, EventRecord, Recording
    after_cams   = Camera.query.count()
    after_events = EventRecord.query.count()
    cam1_gone    = Camera.query.get(1) is None
    cam1_ev_after = EventRecord.query.filter_by(camera_id=1).count()
    ev_sentinel   = EventRecord.query.filter_by(camera_id=0).count()
    print(f"\nAFTER deleting id=1:")
    print(f"  cameras={after_cams} (was {before_cams}, should be {before_cams-1})")
    print(f"  total events={after_events} (should be unchanged={before_events})")
    print(f"  Camera id=1 removed from DB: {cam1_gone}")
    print(f"  Events still camera_id=1: {cam1_ev_after} (should be 0)")
    print(f"  Events reassigned to camera_id=0: {ev_sentinel}")

    remaining = [(cam.id, cam.name, cam.enabled) for cam in Camera.query.order_by(Camera.id).all()]
    print(f"\nRemaining cameras: {remaining}")

# Delete camera id=3 (camera2 — enabled, 63 events, 5 recordings, 1 zone)
print("\n--- Deleting camera id=3 (enabled, has history) ---")
with app.app_context():
    from database.models import Camera, EventRecord, Recording, RestrictedZone
    cam3 = Camera.query.get(3)
    print(f"  Camera id=3: {cam3.name!r}  events={EventRecord.query.filter_by(camera_id=3).count()}  recs={Recording.query.filter_by(camera_id=3).count()}  zones={RestrictedZone.query.filter_by(camera_id=3).count()}")

r = c.post('/cameras/3/delete', follow_redirects=True)
body = r.data.decode(errors='replace')
print(f"DELETE /cameras/3/delete: HTTP {r.status_code}  flash={'deleted successfully' in body}")

with app.app_context():
    from database.models import Camera, EventRecord, Recording, RestrictedZone
    cam3_gone = Camera.query.get(3) is None
    ev3_after   = EventRecord.query.filter_by(camera_id=3).count()
    rec3_after  = Recording.query.filter_by(camera_id=3).count()
    zone3_after = RestrictedZone.query.filter_by(camera_id=3).count()
    total_ev    = EventRecord.query.count()
    print(f"  Camera id=3 deleted: {cam3_gone}")
    print(f"  Events with camera_id=3: {ev3_after}  (0 = reassigned to sentinel)")
    print(f"  Recordings with camera_id=3: {rec3_after}")
    print(f"  Zones with camera_id=3: {zone3_after}")
    print(f"  Total events still in DB: {total_ev}  (history preserved)")
    remaining = [(cam.id, cam.name) for cam in Camera.query.order_by(Camera.id).all()]
    print(f"  Remaining cameras: {remaining}")

print("\nDONE")
