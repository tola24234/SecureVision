/**
 * zone_editor.js — interactive polygon drawing on a canvas for zone configuration.
 *
 * Features:
 *  - Loads a live snapshot from the camera as the canvas background.
 *  - Draws in-progress polygon with snap-to-close behaviour.
 *  - Overlays all existing saved zones.
 *  - Serializes the polygon as JSON into a hidden form field on submit.
 *
 * Requires CAMERA_ID, EXISTING_ZONES, ZONE_NAMES to be set before this script loads.
 */

'use strict';

const canvas  = document.getElementById('zone-canvas');
const ctx     = canvas.getContext('2d');
const SNAP_RADIUS = 15;

let points      = [];
let closed      = false;
let bgImage     = null;   // HTMLImageElement for the camera snapshot

/* ── Snapshot loading ────────────────────────────────────────────── */

function loadSnapshot() {
  const btn = document.getElementById('btn-snapshot');
  if (btn) { btn.disabled = true; btn.textContent = 'Loading…'; }

  const img = new Image();
  img.onload = () => {
    bgImage = img;
    redraw();
    if (btn) { btn.disabled = false; btn.innerHTML = '<i class="bi bi-camera"></i> Reload Frame'; }
  };
  img.onerror = () => {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<i class="bi bi-camera"></i> Load Camera Frame';
    }
    alert('Could not load camera frame. Start the camera first, or check the camera source.');
  };
  img.src = `/api/cameras/${CAMERA_ID}/snapshot?t=${Date.now()}`;
}

/* ── Drawing ─────────────────────────────────────────────────────── */

function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Background: camera snapshot or dark placeholder
  if (bgImage) {
    ctx.drawImage(bgImage, 0, 0, canvas.width, canvas.height);
    // Dark semi-transparent overlay so polygon is visible
    ctx.fillStyle = 'rgba(0,0,0,0.35)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = '#1a1a1a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#555';
    ctx.font = '14px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('Click "Load Camera Frame" to see the camera view', canvas.width / 2, canvas.height / 2 - 10);
    ctx.fillText('then click to place polygon corners', canvas.width / 2, canvas.height / 2 + 15);
  }

  // Draw existing saved zones first (lighter, in background)
  if (typeof EXISTING_ZONES !== 'undefined') {
    EXISTING_ZONES.forEach((zoneJson, idx) => {
      try {
        const pts = JSON.parse(zoneJson);
        if (pts.length < 3) return;
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath();
        ctx.fillStyle = 'rgba(255,193,7,0.15)';
        ctx.fill();
        ctx.strokeStyle = '#ffc107';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 5]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Label
        const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
        const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
        ctx.fillStyle = '#ffc107';
        ctx.font = '11px system-ui';
        ctx.textAlign = 'center';
        const name = (typeof ZONE_NAMES !== 'undefined' && ZONE_NAMES[idx]) ? ZONE_NAMES[idx] : `Zone ${idx + 1}`;
        ctx.fillText(name, cx, cy);
      } catch (_) {}
    });
  }

  // Draw the in-progress polygon
  if (points.length === 0) return;

  // Filled polygon
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  if (closed) ctx.closePath();
  ctx.fillStyle = closed ? 'rgba(220,53,69,0.30)' : 'rgba(255,80,80,0.15)';
  ctx.fill();

  // Outline
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  if (closed) ctx.closePath();
  ctx.strokeStyle = closed ? '#dc3545' : '#ff6b6b';
  ctx.lineWidth = 2;
  ctx.setLineDash([]);
  ctx.stroke();

  // Vertices
  points.forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, i === 0 ? 8 : 5, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? '#ffc107' : '#fff';
    ctx.fill();
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 1;
    ctx.stroke();
  });

  // Snap hint circle on first point (when polygon can be closed)
  if (!closed && points.length >= 3) {
    ctx.beginPath();
    ctx.arc(points[0].x, points[0].y, SNAP_RADIUS, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(255,193,7,0.5)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Status label (top-left of canvas)
  ctx.fillStyle = closed ? '#dc3545' : '#ffc107';
  ctx.font = 'bold 12px system-ui';
  ctx.textAlign = 'left';
  const msg = closed
    ? `✔ Zone closed (${points.length} pts) — name it and press Save Zone`
    : `${points.length} pt${points.length !== 1 ? 's' : ''} — ${points.length >= 3 ? 'click yellow circle to close' : 'click to add corners'}`;
  // Shadow for readability over image
  ctx.shadowColor = '#000';
  ctx.shadowBlur = 4;
  ctx.fillText(msg, 8, 20);
  ctx.shadowBlur = 0;
}

/* ── Mouse interaction ───────────────────────────────────────────── */

canvas.addEventListener('click', function(e) {
  if (closed) return;

  const rect   = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  const x = Math.round((e.clientX - rect.left) * scaleX);
  const y = Math.round((e.clientY - rect.top)  * scaleY);

  // Snap-to-close: click near first point with >= 3 points
  if (points.length >= 3) {
    const dx = x - points[0].x;
    const dy = y - points[0].y;
    if (Math.sqrt(dx * dx + dy * dy) <= SNAP_RADIUS) {
      closed = true;
      redraw();
      return;
    }
  }

  points.push({ x, y });
  redraw();
});

// Hover: show cursor feedback near the snap zone
canvas.addEventListener('mousemove', function(e) {
  if (closed || points.length < 3) return;
  const rect   = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  const x = (e.clientX - rect.left) * scaleX;
  const y = (e.clientY - rect.top)  * scaleY;
  const dx = x - points[0].x;
  const dy = y - points[0].y;
  canvas.style.cursor = Math.sqrt(dx * dx + dy * dy) <= SNAP_RADIUS ? 'cell' : 'crosshair';
});

/* ── Controls ────────────────────────────────────────────────────── */

function undoPoint() {
  if (closed) {
    closed = false;
  } else if (points.length > 0) {
    points.pop();
  }
  redraw();
}

function clearCanvas() {
  points = [];
  closed = false;
  redraw();
}

function showExistingZones() {
  redraw();  // existing zones are always drawn in redraw()
}

/* ── Form submit ─────────────────────────────────────────────────── */

function prepareSubmit() {
  const errEl = document.getElementById('zone-error');
  if (!closed || points.length < 3) {
    if (errEl) errEl.classList.remove('d-none');
    return false;
  }
  if (errEl) errEl.classList.add('d-none');
  const coords = points.map(p => [p.x, p.y]);
  document.getElementById('polygon-json-input').value = JSON.stringify(coords);
  return true;
}

/* ── Init ────────────────────────────────────────────────────────── */
redraw();
