/**
 * dashboard.js â€” camera stream control, recording control,
 *                live stat polling, and alert panel.
 *                
 *                NOW WITH BROWSER CAMERA SUPPORT via getUserMedia
 *
 * On page load:
 *  1. /api/cameras/status  â†’ restore running cameras + recording badges
 *  2. /api/stats           â†’ populate the 6 summary counters
 *  3. /api/alerts          â†’ populate the alert panel immediately
 *
 * Then poll all three on intervals.
 * 
 * Camera modes:
 *  - 'server': Traditional cv2.VideoCapture on backend (source = webcam index, file, RTSP)
 *  - 'browser': Client-side getUserMedia (source = 'browser')
 */

'use strict';

const STATS_INTERVAL_MS  = 4000;
const ALERTS_INTERVAL_MS = 4000;
const STATUS_INTERVAL_MS = 3000;
const HIST_INTERVAL_MS   = 5000;

// Store active browser camera instances
const browserCameras = {};

/* Resolve the browser-camera class WITHOUT touching an undeclared
   identifier. `if (BrowserCamera && ...)` throws the exact error
   "BrowserCamera is not defined" whenever static/js/browser_camera.js
   failed to load (stale cache, transient 404, blocked request) â€” a
   failure mode that only manifests on the HTTPS Render deployment,
   because localhost always takes the server-camera path instead.
   Every consumer in this file must go through this guard. */
function browserCameraClass() {
  return (typeof BrowserCamera !== 'undefined') ? BrowserCamera : null;
}

function resetStartButton(cameraId) {
  const btn = document.getElementById(`btn-start-${cameraId}`);
  if (btn) {
    btn.disabled = false;
    btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>';
  }
}

/* â”€â”€ Camera monitoring start / stop â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

/**
 * Detect if we should use browser camera mode (Render / HTTPS production)
 * vs server camera mode (localhost development).
 */
function shouldUseBrowserCamera() {
  const isHttps = window.location.protocol === 'https:';
  const isLocalhost = window.location.hostname === 'localhost' || 
                      window.location.hostname === '127.0.0.1' ||
                      window.location.hostname === '[::1]';
  
  // On Render (HTTPS + not localhost), use browser camera
  // On localhost (HTTP or HTTPS), use server camera (cv2.VideoCapture)
  return isHttps && !isLocalhost;
}

function startCamera(cameraId) {
  const btn = document.getElementById(`btn-start-${cameraId}`);
  if (btn) { btn.disabled = true; btn.innerHTML = '<i class="bi bi-hourglass-split"></i>'; }

  // Choose mode based on deployment context
  if (shouldUseBrowserCamera()) {
    // Production (Render) â€” use browser camera via getUserMedia
    startBrowserCamera(cameraId);
  } else {
    // Development (localhost) â€” try server camera (cv2.VideoCapture) with browser fallback
    startServerCamera(cameraId);
  }
}

function startServerCamera(cameraId) {
  fetch(`/cameras/${cameraId}/start`, { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.error) {
        // Server camera failed - try browser camera as fallback
        const CamClass = browserCameraClass();
        if (CamClass && CamClass.isSupported()) {
          startBrowserCamera(cameraId);
        } else {
          showToast('error', data.error);
          const btn = document.getElementById(`btn-start-${cameraId}`);
          if (btn) { 
            btn.disabled = false; 
            btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>'; 
          }
        }
        return;
      }
      if (data.status === 'started' || data.status === 'already_running') {
        attachStream(cameraId);
        setRunning(cameraId, true);
      }
    })
    .catch(err => {
      console.error('Start server camera error:', err);
      // Try browser camera as fallback
      const CamClass = browserCameraClass();
      if (CamClass && CamClass.isSupported()) {
        startBrowserCamera(cameraId);
      } else {
        const btn = document.getElementById(`btn-start-${cameraId}`);
        if (btn) { 
          btn.disabled = false; 
          btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>'; 
        }
      }
    });
}

async function startBrowserCamera(cameraId) {
  // Duplicate-stream guard: if this card already owns a live getUserMedia
  // instance, do not open a second MediaStream (second camera LED, double
  // upload traffic, overwritten instance leaking tracks).
  const existing = browserCameras[cameraId];
  if (existing && existing.isRunning) {
    showToast('info', 'Browser camera is already running.');
    return;
  }
  // Feature-detect the camera module first. browser_camera.js is loaded
  // by base.html before this file, but if it ever fails (404, parse
  // error, stale cached copy) we must degrade with a clear message
  // instead of throwing "BrowserCamera is not defined".
  const CamClass = browserCameraClass();
  if (!CamClass) {
    console.error('Browser camera module failed to load: static/js/browser_camera.js');
    showToast('error', 'Camera module failed to load â€” reload the page and try again.');
    resetStartButton(cameraId);
    return;
  }
  if (!CamClass.isSupported()) {
    showToast('error', 'This browser does not support camera access (getUserMedia).');
    resetStartButton(cameraId);
    return;
  }
  if (!CamClass.isSecureContext()) {
    showToast('error', 'Camera access requires HTTPS (or localhost).');
    resetStartButton(cameraId);
    return;
  }
  try {
    console.log(`Starting browser camera for camera ${cameraId}...`);
    
    // 1. Register browser camera session on backend
    const sessionResponse = await fetch(`/cameras/${cameraId}/start_browser`, { 
      method: 'POST' 
    });
    const sessionData = await sessionResponse.json();
    
    if (!sessionResponse.ok || sessionData.error) {
      showToast('error', sessionData.error || 'Failed to start browser camera session');
      const btn = document.getElementById(`btn-start-${cameraId}`);
      if (btn) { 
        btn.disabled = false; 
        btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>'; 
      }
      return;
    }
    
    // 2. Start browser camera capture
    const camera = new CamClass(cameraId, {
      frameRate: 10,
      frameWidth: 640,
      frameHeight: 480,
      facingMode: 'user' // 'user' = front camera, 'environment' = back camera
    });

    const result = await camera.start();
    
    if (!result.success) {
      showToast('error', result.error || 'Failed to access browser camera');
      const btn = document.getElementById(`btn-start-${cameraId}`);
      if (btn) { 
        btn.disabled = false; 
        btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>'; 
      }
      return;
    }

    // Store camera instance
    browserCameras[cameraId] = camera;
    // 3. Show the preview INSIDE the SecureVision card. getUserMedia gave
    // us the MediaStream; camera.videoElement.srcObject is already bound,
    // autoplay/muted/playsinline are set, and playback errors were
    // surfaced by start() as {success:false}. attachPreview() inserts the
    // raw <video> plus the annotated overlay <canvas> into this camera's
    // browser-preview container. Only when no container exists (very old
    // cached markup) do we fall back to the server MJPEG <img>.
    const previewOk = (typeof camera.attachPreview === 'function')
      && camera.attachPreview(`browser-preview-${cameraId}`);
    if (previewOk) {
      const img = document.getElementById(`stream-${cameraId}`);
      if (img) img.style.display = 'none';
      const ph = document.getElementById(`placeholder-${cameraId}`);
      if (ph) ph.style.display = 'none';
    } else {
      attachStream(cameraId);
    }
    setRunning(cameraId, true);
    showToast('success', 'Browser camera started');

  } catch (error) {
    console.error('Browser camera start error:', error);
    showToast('error', 'Browser camera error: ' + error.message);
    const btn = document.getElementById(`btn-start-${cameraId}`);
    if (btn) { 
      btn.disabled = false; 
      btn.innerHTML = '<i class="bi bi-play-fill"></i><span class="d-none d-sm-inline ms-1">Start</span>'; 
    }
  }
}

function stopCamera(cameraId) {
  const btn = document.getElementById(`btn-stop-${cameraId}`);
  if (btn) btn.disabled = true;

  // Stop browser camera if active
  if (browserCameras[cameraId]) {
    // stop() also detaches the in-card video/canvas preview pair.
    browserCameras[cameraId].stop();
    delete browserCameras[cameraId];
    // Legacy cleanup for the old detached-element scheme.
    const browserVideo = document.getElementById(`browser-video-${cameraId}`);
    if (browserVideo) {
      browserVideo.remove();
    }
    // Restore the card's idle state: preview container hidden, stream
    // image hidden, placeholder visible again.
    const preview = document.getElementById(`browser-preview-${cameraId}`);
    if (preview) preview.style.display = 'none';
    const img = document.getElementById(`stream-${cameraId}`);
    if (img) img.style.display = 'none';
    const ph = document.getElementById(`placeholder-${cameraId}`);
    if (ph) ph.style.display = 'flex';
  }
  // Stop server camera or browser session on backend
  fetch(`/cameras/${cameraId}/stop`, { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      detachStream(cameraId);
      setRunning(cameraId, false);
      setRecordingUI(cameraId, false, 0);
    })
    .catch(err => console.error('Stop camera error:', err))
    .finally(() => { if (btn) btn.disabled = false; });
}

function attachStream(cameraId) {
  const img = document.getElementById(`stream-${cameraId}`);
  if (!img) return;
  img.src = `/stream/${cameraId}?t=${Date.now()}`;
  img.style.display = 'block';
  const ph = document.getElementById(`placeholder-${cameraId}`);
  if (ph) ph.style.display = 'none';
}

function detachStream(cameraId) {
  const img = document.getElementById(`stream-${cameraId}`);
  if (img) { img.src = ''; img.style.display = 'none'; }
  const ph = document.getElementById(`placeholder-${cameraId}`);
  if (ph) ph.style.display = '';
}

/* handleStreamError is defined ONCE, early, in base.html (see the inline
   script right after <body>) so inline onerror handlers on stream images
   can never fire before the function exists. Do not re-add it here. */

function setRunning(cameraId, running) {
  const badge    = document.getElementById(`status-badge-${cameraId}`);
  const btnStart = document.getElementById(`btn-start-${cameraId}`);
  const btnStop  = document.getElementById(`btn-stop-${cameraId}`);
  const btnRecStart = document.getElementById(`btn-rec-start-${cameraId}`);

  if (running) {
    if (badge) { badge.textContent = 'running'; badge.className = 'badge bg-success badge-pulse'; }
    if (btnStart) btnStart.style.display = 'none';
    if (btnStop)  { btnStop.style.display = ''; btnStop.disabled = false; }
    if (btnRecStart) btnRecStart.style.display = '';
  } else {
    if (badge) { badge.textContent = 'stopped'; badge.className = 'badge bg-secondary'; }
    if (btnStop)   btnStop.style.display = 'none';
    if (btnStart)  { btnStart.style.display = ''; btnStart.disabled = false;
                     btnStart.innerHTML = '<i class="bi bi-play-fill"></i> Start'; }
    if (btnRecStart) btnRecStart.style.display = 'none';
    // Clear stat badges
    const pBadge = document.getElementById(`persons-badge-${cameraId}`);
    if (pBadge) pBadge.classList.add('d-none');
    const mBadge = document.getElementById(`motion-badge-${cameraId}`);
    if (mBadge) mBadge.classList.add('d-none');
    // Clear detection labels and object count badge
    const detList = document.getElementById(`detections-list-${cameraId}`);
    if (detList) { detList.innerHTML = ''; }
    const oBadge = document.getElementById(`objects-badge-${cameraId}`);
    if (oBadge) oBadge.classList.add('d-none');
  }
}

/* â”€â”€ Recording controls â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

function startRecording(cameraId) {
  const btn = document.getElementById(`btn-rec-start-${cameraId}`);
  if (btn) btn.disabled = true;

  fetch(`/cameras/${cameraId}/record/start`, { method: 'POST' })
    .then(r => r.json())
    .then(data => {
      if (data.error) {
        showToast('error', data.error);
      } else {
        setRecordingUI(cameraId, true, 0);
        showToast('success', 'Recording started.');
      }
    })
    .catch(err => console.error('Start recording error:', err))
    .finally(() => { if (btn) btn.disabled = false; });
}

function stopRecording(cameraId) {
  const btn = document.getElementById(`btn-rec-stop-${cameraId}`);
  if (btn) btn.disabled = true;

  fetch(`/cameras/${cameraId}/record/stop`, { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      setRecordingUI(cameraId, false, 0);
      showToast('success', 'Recording saved.');
    })
    .catch(err => console.error('Stop recording error:', err))
    .finally(() => { if (btn) btn.disabled = false; });
}

function setRecordingUI(cameraId, isRecording, elapsedSec) {
  const recBadge   = document.getElementById(`rec-badge-${cameraId}`);
  const recTime    = document.getElementById(`rec-time-${cameraId}`);
  const btnRecStart= document.getElementById(`btn-rec-start-${cameraId}`);
  const btnRecStop = document.getElementById(`btn-rec-stop-${cameraId}`);

  if (isRecording) {
    if (recBadge) recBadge.classList.remove('d-none');
    if (recTime)  recTime.textContent = formatDuration(elapsedSec);
    if (btnRecStart) btnRecStart.style.display = 'none';
    if (btnRecStop)  { btnRecStop.style.display = ''; btnRecStop.disabled = false; }
  } else {
    if (recBadge)   recBadge.classList.add('d-none');
    if (btnRecStop) btnRecStop.style.display = 'none';
    // Only show record button if camera is running
    const statusBadge = document.getElementById(`status-badge-${cameraId}`);
    if (btnRecStart && statusBadge && statusBadge.textContent === 'running') {
      btnRecStart.style.display = '';
    }
  }
}

function formatDuration(totalSec) {
  const m = Math.floor(totalSec / 60);
  const s = Math.floor(totalSec % 60);
  return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
}

/* â”€â”€ Per-camera status polling â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

function fetchCameraStatuses() {
  fetch('/api/cameras/status')
    .then(r => r.json())
    .then(statusMap => {
      for (const [camIdStr, info] of Object.entries(statusMap)) {
        const cameraId = parseInt(camIdStr);
        const badge = document.getElementById(`status-badge-${cameraId}`);

        if (info.is_running) {
          // Restore stream if page was reloaded while camera was running
          const img = document.getElementById(`stream-${cameraId}`);
          if (img && (!img.src || img.src.endsWith('/'))) {
            attachStream(cameraId);
          }
          if (badge) { badge.textContent = 'running'; badge.className = 'badge bg-success badge-pulse'; }
          const btnStart = document.getElementById(`btn-start-${cameraId}`);
          const btnStop  = document.getElementById(`btn-stop-${cameraId}`);
          if (btnStart) btnStart.style.display = 'none';
          if (btnStop)  btnStop.style.display  = '';

        } else if (info.status && info.status.startsWith('error')) {
          if (badge) { badge.textContent = 'error'; badge.className = 'badge bg-danger'; }
          detachStream(cameraId);
          const btnStart = document.getElementById(`btn-start-${cameraId}`);
          const btnStop  = document.getElementById(`btn-stop-${cameraId}`);
          if (btnStart) { btnStart.style.display = ''; btnStart.disabled = false;
                          btnStart.innerHTML = '<i class="bi bi-play-fill"></i> Start'; }
          if (btnStop) btnStop.style.display = 'none';
        }

        // Person count badge
        const pBadge = document.getElementById(`persons-badge-${cameraId}`);
        const pCount = document.getElementById(`persons-count-${cameraId}`);
        if (pBadge && pCount) {
          if (info.is_running && info.person_count > 0) {
            pCount.textContent = info.person_count;
            pBadge.classList.remove('d-none');
          } else {
            pBadge.classList.add('d-none');
          }
        }

        // Motion badge
        const mBadge = document.getElementById(`motion-badge-${cameraId}`);
        if (mBadge) {
          if (info.is_running && info.motion_active) mBadge.classList.remove('d-none');
          else mBadge.classList.add('d-none');
        }

        // Study-object badge (22-class custom YOLO model)
        const sBadge = document.getElementById(`study-badge-${cameraId}`);
        if (sBadge) {
          const studyCount = (info.study_object_count != null)
            ? info.study_object_count
            : (info.detections || []).filter(d => d.source_model === 'study').length;
          if (info.is_running && studyCount > 0) {
            sBadge.textContent = `${studyCount} study`;
            sBadge.title = `${studyCount} object(s) from the 22-class study model`;
            sBadge.classList.remove('d-none');
          } else {
            sBadge.classList.add('d-none');
          }
        }

        // EXPERIMENTAL behavior badge (display-only â€” never an alert)
        const bBadge = document.getElementById(`behavior-badge-${cameraId}`);
        if (bBadge) {
          const bres = info.behavior && info.behavior.result;
          if (info.is_running && bres && bres.available) {
            bBadge.textContent = `AI: ${bres.label} ${Math.round((bres.confidence || 0) * 100)}%`;
            bBadge.classList.remove('d-none');
          } else {
            bBadge.classList.add('d-none');
          }
        }

        // Per-detection label list â€” shows actual class names from the model
        const detList = document.getElementById(`detections-list-${cameraId}`);
        if (detList) {
          const dets = info.detections || [];
          if (info.is_running && dets.length > 0) {
            detList.innerHTML = dets.map(d => {
              const pct   = Math.round(d.confidence * 100);
              const label = d.class_name
                .split(' ')
                .map(w => w.charAt(0).toUpperCase() + w.slice(1))
                .join(' ');
              const cls = d.is_person
                ? 'bg-success'
                : (d.source_model === 'yolo-world' ? 'bg-warning text-dark'
                  : (d.source_model === 'study' ? 'bg-primary' : 'bg-info text-dark'));
              const srcTag = d.source_model === 'yolo-world'
                ? '<span class="badge bg-warning text-dark ms-1" style="font-size:.5rem">W</span>'
                : (d.source_model === 'study'
                  ? '<span class="badge bg-primary ms-1" style="font-size:.5rem">S</span>'
                  : '');
              const title = `Source: ${d.source_model || 'yolo11n'} Â· bbox: ${(d.bbox || []).join(',')}`;
              return `<span class="badge ${cls} me-1 mb-1" title="${title}" style="font-size:.68rem">${label} ${pct}%${srcTag}</span>`;
            }).join('');
            detList.style.display = 'flex';   // must be 'flex' not '' â€” inline style would revert to 'none'
          } else {
            detList.innerHTML = '';
            detList.style.display = 'none';
          }
        }

        // Object count badge (non-person objects)
        const oBadge = document.getElementById(`objects-badge-${cameraId}`);
        if (oBadge) {
          const dets = info.detections || [];
          const total = (info.object_count != null) ? info.object_count : dets.length;
          if (info.is_running && total > 0) {
            const worldCount = dets.filter(d => d.source_model === 'yolo-world').length;
            const studyCount = dets.filter(d => d.source_model === 'study').length;
            oBadge.textContent = `${total} obj`;
            oBadge.title = `${total} object(s) â€” ${worldCount} from YOLO-World, ${studyCount} from the study model`;
            oBadge.classList.remove('d-none');
          } else {
            oBadge.classList.add('d-none');
          }
        }

        // Recording badge + buttons
        setRecordingUI(cameraId, info.is_recording, info.recording_elapsed || 0);
      }
    })
    .catch(() => {});
}

/* â”€â”€ Dashboard stats â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

function fetchStats() {
  fetch('/api/stats')
    .then(r => r.json())
    .then(d => {
      setText('stat-active-cameras', d.active_cameras);
      setText('stat-persons',        d.persons_detected);
      setText('stat-objects',         d.objects_detected ?? 0);
      setText('stat-study-objects',  d.study_objects_detected ?? 0);
      setText('stat-total-events',   d.total_events);
      setText('stat-unreviewed',     d.unreviewed_events);
      setText('stat-recordings',     d.total_recordings);
      setText('stat-active-recs',    d.active_recordings);
    })
    .catch(() => {});
}

/* â”€â”€ Detection history (hybrid YOLO11n + YOLO-World) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

function fetchDetectionHistory() {
  fetch('/api/detections/history?limit=12')
    .then(r => r.json())
    .then(d => {
      const list  = document.getElementById('det-history-list');
      const empty = document.getElementById('det-history-empty');
      const count = document.getElementById('det-history-count');
      if (!list) return;
      if (count) count.textContent = d.total ?? d.count ?? 0;
      const rows = d.detections || [];
      if (!rows.length) {
        list.innerHTML = '';
        if (empty) empty.style.display = '';
        return;
      }
      if (empty) empty.style.display = 'none';
      list.innerHTML = rows.map(r => {
        const pct    = Math.round((r.confidence || 0) * 100);
        const isPerson = (r.class_name || '').toLowerCase() === 'person';
        const isWorld = r.source_model === 'yolo-world';
        const isStudy = r.source_model === 'study';
        const cls   = isPerson ? 'bg-success'
                    : (isWorld ? 'bg-warning text-dark'
                    : (isStudy ? 'bg-primary' : 'bg-info text-dark'));
        const srcBadge = isWorld
          ? '<span class="badge bg-warning text-dark" style="font-size:.55rem">W</span>'
          : (isStudy
            ? '<span class="badge bg-primary" style="font-size:.55rem">S</span>'
            : '<span class="badge bg-secondary" style="font-size:.55rem">C</span>');
        const label = (r.class_name || 'object')
          .split(' ').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
        const ts = (r.timestamp || '').replace('T', ' ').slice(5, 16);
        const cam = r.camera_name ? escHtml(r.camera_name) : 'camera';
        return `
          <div class="d-flex gap-2 align-items-center px-3 py-1"
               style="border-bottom:1px solid rgba(255,255,255,0.05)">
            <span class="badge ${cls}" style="font-size:.62rem">${escHtml(label)} ${pct}%</span>
            <span class="text-secondary flex-grow-1 text-truncate" style="font-size:.68rem">${srcBadge} ${cam} Â· ${ts}</span>
          </div>`;
      }).join('');
    })
    .catch(() => {});
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

/* â”€â”€ Alert panel â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

const EVENT_TYPE_LABELS = {
  zone_entry:        { label: 'Zone Entry',   cls: 'bg-danger' },
  motion_detected:   { label: 'Motion',       cls: 'bg-warning text-dark' },
  camera_disconnect: { label: 'Disconnect',   cls: 'bg-dark border border-secondary' },
};

function fetchAlerts() {
  fetch('/api/alerts')
    .then(r => r.json())
    .then(alerts => {
      const list    = document.getElementById('alert-list');
      const noAlert = document.getElementById('no-alerts');
      if (!list) return;
      if (!alerts.length) { if (noAlert) noAlert.style.display = ''; return; }
      if (noAlert) noAlert.style.display = 'none';

      list.innerHTML = alerts.map(a => {
        const meta = EVENT_TYPE_LABELS[a.event_type] || { label: a.event_type, cls: 'bg-secondary' };
        const zone = a.zone_name ? `Zone: ${escHtml(a.zone_name)} Â· ` : '';
        const conf = a.confidence > 0 ? `${(a.confidence * 100).toFixed(0)}%` : '';
        return `
          <div class="card bg-black border-danger mb-2">
            <div class="card-body py-2 px-3">
              <div class="d-flex justify-content-between align-items-start">
                <span class="badge ${meta.cls}" style="font-size:.65rem">${meta.label}</span>
                <small class="text-secondary ms-1" style="font-size:.68rem">${escHtml(a.timestamp)}</small>
              </div>
              <p class="mb-0 mt-1 small">${escHtml(a.description)}</p>
              <small class="text-secondary" style="font-size:.68rem">${zone}${conf}</small>
            </div>
          </div>`;
      }).join('');
    })
    .catch(() => {});
}

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/* â”€â”€ Toast helper â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

function showToast(type, message) {
  const bg = type === 'error' ? 'bg-danger' : 'bg-success';
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'position-fixed bottom-0 end-0 p-3';
    container.style.zIndex = '9999';
    document.body.appendChild(container);
  }
  const id = `toast-${Date.now()}`;
  container.insertAdjacentHTML('beforeend', `
    <div id="${id}" class="toast align-items-center text-white ${bg} border-0" role="alert">
      <div class="d-flex">
        <div class="toast-body">${escHtml(message)}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
      </div>
    </div>`);
  new bootstrap.Toast(document.getElementById(id), { delay: 4000 }).show();
}

/* â”€â”€ EXPERIMENTAL behavior-classification panel (display-only) â”€â”€â”€â”€â”€ */

function fetchBehaviorPanel() {
  fetch('/api/cameras/status')
    .then(r => r.json())
    .then(statusMap => {
      const list  = document.getElementById('behavior-list');
      const empty = document.getElementById('behavior-empty');
      if (!list) return;
      const rows = Object.entries(statusMap)
        .filter(([, info]) => info && info.is_running && info.behavior && info.behavior.result)
        .map(([camId, info]) => ({ camId, info }));
      if (!rows.length) {
        list.innerHTML = '';
        if (empty) empty.style.display = '';
        return;
      }
      if (empty) empty.style.display = 'none';
      list.innerHTML = rows.map(({ camId, info }) => {
        const r = info.behavior.result;
        const pct = Math.round((r.confidence || 0) * 100);
        const cam = info.camera_name ? escHtml(info.camera_name) : `camera ${camId}`;
        const badgeCls = r.label === 'aggressive' ? 'bg-danger' : 'bg-success';
        return `
          <div class="d-flex gap-2 align-items-center px-3 py-1"
               style="border-bottom:1px solid rgba(255,255,255,0.05)">
            <span class="badge ${badgeCls}" style="font-size:.62rem">EXPERIMENTAL Â· ${escHtml(r.label)} ${pct}%</span>
            <span class="text-secondary flex-grow-1 text-truncate" style="font-size:.68rem">${cam}</span>
          </div>`;
      }).join('');
    })
    .catch(() => {});
}

/* â”€â”€ Initialization â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

document.addEventListener('DOMContentLoaded', () => {
  fetchStats();
  fetchAlerts();
  fetchCameraStatuses();
  fetchDetectionHistory();
  fetchBehaviorPanel();

  setInterval(fetchStats,          STATS_INTERVAL_MS);
  setInterval(fetchAlerts,         ALERTS_INTERVAL_MS);
  setInterval(fetchCameraStatuses, STATUS_INTERVAL_MS);
  setInterval(fetchDetectionHistory, HIST_INTERVAL_MS);
  setInterval(fetchBehaviorPanel, STATUS_INTERVAL_MS);
});
