/**
 * browser_camera.js — Client-side camera capture using getUserMedia
 * 
 * This module enables SecureVision to access cameras from the user's device
 * (laptop webcam, phone camera, tablet camera) instead of only the server's camera.
 * 
 * Architecture:
 * 1. Request camera permission via navigator.mediaDevices.getUserMedia()
 * 2. Display live video in a <video> element
 * 3. Capture frames from video to canvas
 * 4. Send frames to backend via WebSocket or HTTP POST
 * 5. Backend processes frames through OpenCV detection pipeline
 * 6. Display detection results and status updates
 */

'use strict';

class BrowserCamera {
  constructor(cameraId, options = {}) {
    this.cameraId = cameraId;
    this.options = {
      frameRate: options.frameRate || 10, // FPS to send to backend
      frameWidth: options.frameWidth || 640,
      frameHeight: options.frameHeight || 480,
      facingMode: options.facingMode || 'user', // 'user' or 'environment'
      ...options
    };

    this.stream = null;
    this.videoElement = null;
    this.canvasElement = null;
    this.canvasContext = null;
    this.frameInterval = null;
    this.isRunning = false;
    this.isPaused = false;
    this.frameCount = 0;
    this.lastFrameTime = 0;
    this.socket = null;
  }

  /**
   * Check if getUserMedia is supported
   */
  static isSupported() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  /**
   * Check if running in secure context (required for getUserMedia)
   */
  static isSecureContext() {
    return window.isSecureContext || window.location.protocol === 'https:' || 
           window.location.hostname === 'localhost' || 
           window.location.hostname === '127.0.0.1';
  }

  /**
   * Initialize and start the camera
   */
  async start() {
    if (this.isRunning) {
      console.warn('Camera already running');
      return { success: false, error: 'already_running' };
    }

    // Check browser support
    if (!BrowserCamera.isSupported()) {
      return { 
        success: false, 
        error: 'getUserMedia not supported by this browser' 
      };
    }

    // Check secure context
    if (!BrowserCamera.isSecureContext()) {
      return {
        success: false,
        error: 'getUserMedia requires HTTPS or localhost. Current: ' + window.location.protocol
      };
    }

    try {
      // Request camera permission
      const constraints = {
        video: {
          width: { ideal: this.options.frameWidth },
          height: { ideal: this.options.frameHeight },
          facingMode: this.options.facingMode,
          frameRate: { ideal: this.options.frameRate }
        },
        audio: false
      };

      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      
      // Create video element
      this.videoElement = document.createElement('video');
      this.videoElement.srcObject = this.stream;
      this.videoElement.autoplay = true;
      this.videoElement.playsInline = true; // Important for iOS
      this.videoElement.muted = true;
      
      // Wait for video to be ready
      await new Promise((resolve, reject) => {
        this.videoElement.onloadedmetadata = () => {
          this.videoElement.play()
            .then(resolve)
            .catch(reject);
        };
        this.videoElement.onerror = reject;
      });

      // Create canvas for frame capture
      this.canvasElement = document.createElement('canvas');
      this.canvasElement.width = this.options.frameWidth;
      this.canvasElement.height = this.options.frameHeight;
      this.canvasContext = this.canvasElement.getContext('2d');

      this.isRunning = true;
      this.isPaused = false;

      // Start sending frames
      this._startFrameCapture();

      return { 
        success: true, 
        videoElement: this.videoElement,
        actualWidth: this.videoElement.videoWidth,
        actualHeight: this.videoElement.videoHeight
      };

    } catch (error) {
      console.error('Camera start error:', error);
      this.stop();
      
      let errorMessage = 'Failed to access camera';
      if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
        errorMessage = 'Camera permission denied. Please allow camera access.';
      } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
        errorMessage = 'No camera found on this device.';
      } else if (error.name === 'NotReadableError' || error.name === 'TrackStartError') {
        errorMessage = 'Camera is already in use by another application.';
      } else if (error.name === 'OverconstrainedError') {
        errorMessage = 'Camera does not support the requested settings.';
      } else if (error.name === 'TypeError') {
        errorMessage = 'Invalid camera constraints.';
      }

      return { success: false, error: errorMessage, errorObject: error };
    }
  }

  /**
   * Stop the camera and release resources
   */
  stop() {
    this.isRunning = false;
    this.isPaused = false;

    if (this.frameInterval) {
      clearInterval(this.frameInterval);
      this.frameInterval = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }

    if (this.videoElement) {
      this.videoElement.srcObject = null;
      this.videoElement = null;
    }

    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }

    console.log(`Camera ${this.cameraId} stopped`);
  }

  /**
   * Pause frame sending (but keep camera active)
   */
  pause() {
    this.isPaused = true;
  }

  /**
   * Resume frame sending
   */
  resume() {
    this.isPaused = false;
  }

  /**
   * Capture current frame and send to backend
   */
  _captureAndSendFrame() {
    if (!this.isRunning || this.isPaused || !this.videoElement || !this.canvasContext) {
      return;
    }

    try {
      // Draw current video frame to canvas
      this.canvasContext.drawImage(
        this.videoElement, 
        0, 0, 
        this.canvasElement.width, 
        this.canvasElement.height
      );

      // Convert canvas to JPEG blob
      this.canvasElement.toBlob((blob) => {
        if (blob && this.isRunning) {
          this._sendFrameToBackend(blob);
          this.frameCount++;
          this.lastFrameTime = Date.now();
        }
      }, 'image/jpeg', 0.85);

    } catch (error) {
      console.error('Frame capture error:', error);
    }
  }

  /**
   * Send frame to backend via HTTP POST
   */
  async _sendFrameToBackend(frameBlob) {
    try {
      const formData = new FormData();
      formData.append('frame', frameBlob, 'frame.jpg');
      formData.append('camera_id', this.cameraId);
      formData.append('frame_number', this.frameCount);
      formData.append('timestamp', Date.now());

      const response = await fetch(`/cameras/${this.cameraId}/upload_frame`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        console.error('Frame upload failed:', response.status, response.statusText);
      }

      const result = await response.json();
      
      // Update UI with detection results if provided
      if (result.detections) {
        this._updateDetectionUI(result.detections);
      }

    } catch (error) {
      // Silently handle network errors to avoid console spam
      if (this.frameCount % 50 === 0) { // Log every 50th error only
        console.warn('Frame upload error (periodic log):', error.message);
      }
    }
  }

  /**
   * Start interval-based frame capture
   */
  _startFrameCapture() {
    const intervalMs = 1000 / this.options.frameRate;
    
    this.frameInterval = setInterval(() => {
      this._captureAndSendFrame();
    }, intervalMs);

    console.log(`Frame capture started: ${this.options.frameRate} fps, interval: ${intervalMs}ms`);
  }

  /**
   * Update detection UI elements (person count, motion badge)
   */
  _updateDetectionUI(detections) {
    const personCount = detections.person_count || 0;
    const motionDetected = detections.motion_active || false;

    // Update person badge
    const personsBadge = document.getElementById(`persons-badge-${this.cameraId}`);
    const personsCount = document.getElementById(`persons-count-${this.cameraId}`);
    if (personsBadge && personsCount) {
      if (personCount > 0) {
        personsCount.textContent = personCount;
        personsBadge.classList.remove('d-none');
      } else {
        personsBadge.classList.add('d-none');
      }
    }

    // Update motion badge
    const motionBadge = document.getElementById(`motion-badge-${this.cameraId}`);
    if (motionBadge) {
      if (motionDetected) {
        motionBadge.classList.remove('d-none');
      } else {
        motionBadge.classList.add('d-none');
      }
    }
  }

  /**
   * Switch between front and back camera (mobile)
   */
  async switchCamera() {
    const newFacingMode = this.options.facingMode === 'user' ? 'environment' : 'user';
    this.options.facingMode = newFacingMode;
    
    // Restart with new facing mode
    this.stop();
    await this.start();
  }

  /**
   * Get available camera devices
   */
  static async getDevices() {
    if (!BrowserCamera.isSupported()) {
      return [];
    }

    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter(device => device.kind === 'videoinput');
    } catch (error) {
      console.error('Error enumerating devices:', error);
      return [];
    }
  }

  /**
   * Get current camera stats
   */
  getStats() {
    return {
      isRunning: this.isRunning,
      isPaused: this.isPaused,
      frameCount: this.frameCount,
      lastFrameTime: this.lastFrameTime,
      frameRate: this.options.frameRate,
      facingMode: this.options.facingMode,
      videoWidth: this.videoElement ? this.videoElement.videoWidth : 0,
      videoHeight: this.videoElement ? this.videoElement.videoHeight : 0,
    };
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = BrowserCamera;
}
