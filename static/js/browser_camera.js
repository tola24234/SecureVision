/**
 * browser_camera.js â€” Client-side camera capture using getUserMedia
 *
 * Architecture (Render / HTTPS production):
 *  1. getUserMedia() â†’ live video in a hidden <video> element
 *  2. Canvas captures frames from video at frameRate fps
 *  3. Each frame â†’ POST /cameras/<id>/upload_frame â†’ YOLO detection on server
 *  4. Server returns annotated JPEG bytes in JSON (base64)
 *  5. Canvas draws the annotated JPEG so the user sees detections live
 *  6. The <video> element is shown directly for smooth, low-latency preview
 *     while the annotated canvas overlay updates at upload rate
 *
 * This avoids the black-screen problem: the video element shows the raw camera
 * feed immediately, and the annotation canvas updates as responses arrive.
 */

'use strict';

class BrowserCamera {
  constructor(cameraId, options = {}) {
    this.cameraId = cameraId;
    this.options = {
      frameRate: options.frameRate || 10,
      frameWidth: options.frameWidth || 640,
      frameHeight: options.frameHeight || 480,
      facingMode: options.facingMode || 'user',
      jpegQuality: options.jpegQuality || 0.82,
    };

    this.stream = null;
    this.videoElement = null;
    this.captureCanvas = null;    // off-screen canvas for frame capture
    this.captureCtx = null;
    this.overlayCanvas = null;    // visible canvas drawn on top of video
    this.overlayCtx = null;
    this.frameInterval = null;
    this.isRunning = false;
    this.frameCount = 0;
    this._pendingUpload = false;  // prevent overlapping uploads
  }

  /* â”€â”€ Static helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

  static isSupported() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  static isSecureContext() {
    return (
      window.isSecureContext ||
      window.location.protocol === 'https:' ||
      window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1'
    );
  }

  /* â”€â”€ Lifecycle â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

  async start() {
    if (this.isRunning) {
      return { success: false, error: 'already_running' };
    }
    if (!BrowserCamera.isSupported()) {
      return { success: false, error: 'getUserMedia not supported by this browser.' };
    }
    if (!BrowserCamera.isSecureContext()) {
      return {
        success: false,
        error: 'Camera requires HTTPS or localhost. Current: ' + window.location.protocol,
      };
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width:  { ideal: this.options.frameWidth },
          height: { ideal: this.options.frameHeight },
          facingMode: this.options.facingMode,
          frameRate: { ideal: this.options.frameRate },
        },
        audio: false,
      });

      /* â”€â”€ Build video element â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
      this.videoElement = document.createElement('video');
      // Preview requirements: Chromium only autoplays muted video, and
      // iOS Safari requires the playsinline attribute.
      this.videoElement.srcObject = this.stream;
      this.videoElement.autoplay = true;
      this.videoElement.playsInline = true;
      this.videoElement.muted = true;
      this.videoElement.setAttribute('autoplay', '');
      this.videoElement.setAttribute('muted', '');
      this.videoElement.setAttribute('playsinline', '');
      this.videoElement.setAttribute('class', 'sv-browser-preview-video');

      await new Promise((resolve, reject) => {
        this.videoElement.onloadedmetadata = () => {
          this.videoElement.play().then(resolve).catch(reject);
        };
        this.videoElement.onerror = reject;
        // Safety timeout
        setTimeout(() => reject(new Error('Video metadata timeout')), 10000);
      });

      /* â”€â”€ Build off-screen capture canvas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
      this.captureCanvas = document.createElement('canvas');
      this.captureCanvas.width  = this.options.frameWidth;
      this.captureCanvas.height = this.options.frameHeight;
      this.captureCtx = this.captureCanvas.getContext('2d');

      /* â”€â”€ Build visible overlay canvas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
      this.overlayCanvas = document.createElement('canvas');
      this.overlayCanvas.width  = this.options.frameWidth;
      this.overlayCanvas.height = this.options.frameHeight;
      this.overlayCtx = this.overlayCanvas.getContext('2d');
      this.overlayCanvas.setAttribute('class', 'sv-browser-preview-overlay');

      this.isRunning = true;
      this._startFrameCapture();

      return {
        success: true,
        videoElement: this.videoElement,
        overlayCanvas: this.overlayCanvas,
        actualWidth:  this.videoElement.videoWidth,
        actualHeight: this.videoElement.videoHeight,
      };

    } catch (err) {
      this.stop();
      let msg = 'Failed to access camera.';
      if (err.name === 'NotAllowedError'  || err.name === 'PermissionDeniedError') msg = 'Camera permission denied. Please allow camera access in your browser.';
      else if (err.name === 'NotFoundError'    || err.name === 'DevicesNotFoundError')  msg = 'No camera found on this device.';
      else if (err.name === 'NotReadableError' || err.name === 'TrackStartError')       msg = 'Camera is in use by another application.';
      else if (err.name === 'OverconstrainedError') msg = 'Camera does not support the requested settings.';
      else if (err.message) msg = err.message;
      return { success: false, error: msg, errorObject: err };
    }
  }

  stop() {
    this.isRunning = false;

    // Remove the in-card preview first so the card never keeps showing a
    // frozen last frame after the tracks are stopped.
    this.detachPreview();

    if (this.frameInterval) {
      clearInterval(this.frameInterval);
      this.frameInterval = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach(t => t.stop());
      this.stream = null;
    }
    if (this.videoElement) {
      // Drop pending callbacks before releasing the element so a late
      // metadata/error event can never dereference a nulled reference.
      this.videoElement.onloadedmetadata = null;
      this.videoElement.onerror = null;
      this.videoElement.srcObject = null;
      this.videoElement = null;
    }
    this.captureCanvas = null;
    this.captureCtx    = null;
    this.overlayCanvas = null;
    this.overlayCtx    = null;
    console.log(`BrowserCamera ${this.cameraId}: stopped`);
  }

  /* ── In-app preview attachment ────────────────────────────────
     start() only CREATES the video element and overlay canvas; without
     attachPreview() both stay detached from the document, which is what
     made the SecureVision card black while Chrome's own permission popup
     showed a working feed. attachPreview() inserts the raw <video> and
     the annotated overlay <canvas> into the camera card's dedicated
     container (id browser-preview-<cameraId>), sized/stacked by
     static/css/style.css (.sv-browser-preview-*). */

  attachPreview(containerId) {
    if (!this.videoElement || !this.overlayCanvas) return false;
    const container = document.getElementById(containerId);
    if (!container) return false;
    this.previewContainer = container;

    // Idempotent attach: never duplicate the video/canvas pair.
    this.detachPreview();

    container.appendChild(this.videoElement);
    container.appendChild(this.overlayCanvas);
    container.classList.add('sv-browser-preview');
    container.style.display = 'flex';
    return true;
  }

  detachPreview() {
    const container = this.previewContainer
      || (this.videoElement ? this.videoElement.parentElement : null)
      || (this.overlayCanvas ? this.overlayCanvas.parentElement : null);
    this.previewContainer = null;
    if (!container) return;
    for (const el of [this.videoElement, this.overlayCanvas]) {
      if (el && el.parentElement === container) {
        container.removeChild(el);
      }
    }
    container.classList.remove('sv-browser-preview');
    container.style.display = 'none';
  }

  getStats() {
    return {
      isRunning:   this.isRunning,
      frameCount:  this.frameCount,
      frameRate:   this.options.frameRate,
      facingMode:  this.options.facingMode,
      videoWidth:  this.videoElement ? this.videoElement.videoWidth  : 0,
      videoHeight: this.videoElement ? this.videoElement.videoHeight : 0,
    };
  }

  /* â”€â”€ Frame capture loop â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

  _startFrameCapture() {
    const ms = 1000 / this.options.frameRate;
    this.frameInterval = setInterval(() => this._captureAndUpload(), ms);
    console.log(`BrowserCamera ${this.cameraId}: capturing at ${this.options.frameRate} fps`);
  }

  _captureAndUpload() {
    if (!this.isRunning || !this.videoElement || !this.captureCtx) return;
    if (this._pendingUpload) return;   // skip frame if previous upload still in-flight

    // Guard: video not ready yet
    if (this.videoElement.readyState < 2) return;

    try {
      const vw = this.videoElement.videoWidth  || this.options.frameWidth;
      const vh = this.videoElement.videoHeight || this.options.frameHeight;
      this.captureCanvas.width  = vw;
      this.captureCanvas.height = vh;
      this.captureCtx.drawImage(this.videoElement, 0, 0, vw, vh);

      this.captureCanvas.toBlob(
        (blob) => {
          if (blob && this.isRunning) {
            this._pendingUpload = true;
            this._uploadFrame(blob)
              .finally(() => { this._pendingUpload = false; });
            this.frameCount++;
          }
        },
        'image/jpeg',
        this.options.jpegQuality,
      );
    } catch (err) {
      console.warn(`BrowserCamera ${this.cameraId}: capture error`, err);
    }
  }

  async _uploadFrame(blob) {
    const formData = new FormData();
    formData.append('frame', blob, 'frame.jpg');
    formData.append('frame_number', this.frameCount);
    formData.append('timestamp', Date.now());

    try {
      const resp = await fetch(`/cameras/${this.cameraId}/upload_frame`, {
        method: 'POST',
        body: formData,
      });

      if (!resp.ok) {
        // Log occasionally to avoid spam
        if (this.frameCount % 20 === 0) {
          console.warn(`BrowserCamera ${this.cameraId}: upload HTTP ${resp.status}`);
        }
        return;
      }

      const data = await resp.json();

      // Draw the annotated frame returned by the server onto the overlay canvas
      if (data.annotated_jpeg && this.overlayCtx && this.isRunning) {
        const img = new Image();
        img.onload = () => {
          if (!this.overlayCtx || !this.isRunning) return;
          this.overlayCanvas.width  = img.naturalWidth  || this.options.frameWidth;
          this.overlayCanvas.height = img.naturalHeight || this.options.frameHeight;
          this.overlayCtx.drawImage(img, 0, 0);
        };
        img.src = 'data:image/jpeg;base64,' + data.annotated_jpeg;
      }

      // Update detection badges
      if (data.detections) {
        this._updateDetectionUI(data.detections);
      }

    } catch (err) {
      if (this.frameCount % 50 === 0) {
        console.warn(`BrowserCamera ${this.cameraId}: upload error`, err.message);
      }
    }
  }

  /* â”€â”€ Detection UI â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

  _updateDetectionUI(detections) {
    const personCount = detections.person_count || 0;
    const motion      = detections.motion_active || false;
    const objects     = detections.objects || [];

    // â”€â”€ Person count badge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    const pBadge = document.getElementById(`persons-badge-${this.cameraId}`);
    const pCount = document.getElementById(`persons-count-${this.cameraId}`);
    if (pBadge && pCount) {
      pCount.textContent = personCount;
      pBadge.classList.toggle('d-none', personCount === 0);
    }

    // â”€â”€ Motion badge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    const mBadge = document.getElementById(`motion-badge-${this.cameraId}`);
    if (mBadge) mBadge.classList.toggle('d-none', !motion);

    // â”€â”€ Per-object label list â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // Renders actual class names (e.g. "Cell Phone 87%") from model.names.
    // Targets an optional <div id="detections-list-{id}"> in the template.
    const listEl = document.getElementById(`detections-list-${this.cameraId}`);
    if (listEl && objects.length > 0) {
      listEl.innerHTML = objects.map(obj => {
        const pct   = Math.round(obj.confidence * 100);
        // Format: "Cell Phone" from "cell phone", "Person" from "person"
        const label = obj.class_name
          .split(' ')
          .map(w => w.charAt(0).toUpperCase() + w.slice(1))
          .join(' ');
        const badgeCls = obj.is_person
          ? 'bg-success'
          : (obj.source_model === 'yolo-world' ? 'bg-warning text-dark' : 'bg-info text-dark');
        const srcTag = obj.source_model === 'yolo-world'
          ? '<span class="badge bg-warning text-dark ms-1" style="font-size:.5rem">W</span>'
          : '';
        const title = `Source: ${obj.source_model || 'yolo11n'} Â· bbox: ${(obj.bbox || []).join(',')}`;
        return `<span class="badge ${badgeCls} me-1 mb-1" title="${title}" style="font-size:.7rem">${label} ${pct}%${srcTag}</span>`;
      }).join('');
      listEl.style.display = 'flex';   // must be 'flex' not '' â€” inline style reverts to 'none'
    } else if (listEl) {
      listEl.innerHTML = '';
      listEl.style.display = 'none';
    }

    // â”€â”€ Object count badge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    const oBadge = document.getElementById(`objects-badge-${this.cameraId}`);
    if (oBadge) {
      const worldCount = objects.filter(o => o.source_model === 'yolo-world').length;
      if (objects.length > 0) {
        oBadge.textContent = `${objects.length} obj`;
        oBadge.title = `${objects.length} object(s) â€” ${worldCount} from YOLO-World`;
        oBadge.classList.remove('d-none');
      } else {
        oBadge.classList.add('d-none');
      }
    }
  }

  /* â”€â”€ Camera switching â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */

  async switchCamera() {
    this.options.facingMode = this.options.facingMode === 'user' ? 'environment' : 'user';
    this.stop();
    return this.start();
  }

  static async getDevices() {
    if (!BrowserCamera.isSupported()) return [];
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      return devs.filter(d => d.kind === 'videoinput');
    } catch (e) {
      return [];
    }
  }
}

/* Expose the class explicitly on window so consuming scripts
   (dashboard.js) can always resolve and feature-detect it â€” even if
   this file is ever loaded as a module, concatenated, or reordered â€”
   instead of relying on top-level lexical class scoping alone. */
window.BrowserCamera = BrowserCamera;

if (typeof module !== 'undefined' && module.exports) {
  module.exports = BrowserCamera;
}
