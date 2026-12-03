# Camera System Implementation — Complete Guide

## Overview

SecureVision now supports **TWO** camera modes:

### 1. **Server Camera Mode** (Original - cv2.VideoCapture)
- Webcam connected to the server
- Video files
- RTSP/IP cameras
- Works on localhost where server has physical camera access

### 2. **Browser Camera Mode** (NEW - getUserMedia)
- Uses the client's device camera via browser
- Laptop webcam
- Phone front/back camera
- Tablet camera
- Works anywhere with HTTPS or localhost

---

## Architecture

### Server Camera Mode

```
┌──────────────────┐
│  Server Machine  │
│  (Windows/Linux) │
│                  │
│  ┌────────────┐  │
│  │  Webcam    │  │
│  └──────┬─────┘  │
│         │        │
│  ┌──────▼─────┐  │
│  │ VideoCapt. │  │
│  │ (OpenCV)   │  │
│  └──────┬─────┘  │
│         │        │
│  ┌──────▼─────┐  │
│  │ YOLO       │  │
│  │ Detection  │  │
│  └──────┬─────┘  │
│         │        │
│  ┌──────▼─────┐  │
│  │ MJPEG      │  │
│  │ Stream     │  │
│  └──────┬─────┘  │
└─────────┼────────┘
          │
    ┌─────▼─────┐
    │  Browser  │
    │  <img>    │
    └───────────┘
```

**Flow:**
1. Server opens physical camera via cv2.VideoCapture(0)
2. Backend thread captures frames
3. YOLO processes each frame
4. Annotated frames encoded to JPEG
5. MJPEG stream sent to browser
6. Browser displays via `<img src="/stream/1">`

**Limitations:**
- Only works where Flask server has camera access
- Render/cloud VMs have no cameras
- Other devices on LAN cannot use their own cameras

---

### Browser Camera Mode

```
┌───────────────────────┐
│  User's Device        │
│  (Phone/Laptop/Tablet)│
│                       │
│  ┌─────────────────┐  │
│  │ Device Camera   │  │
│  └────────┬────────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ getUserMedia()  │  │
│  │ (Browser API)   │  │
│  └────────┬────────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ <video> element │  │
│  └────────┬────────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ Canvas capture  │  │
│  │ 10 FPS          │  │
│  └────────┬────────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ JPEG encode     │  │
│  └────────┬────────┘  │
└───────────┼───────────┘
            │
       HTTP POST
       /upload_frame
            │
┌───────────▼───────────┐
│  Flask Backend        │
│                       │
│  ┌────────────────┐   │
│  │ Decode JPEG    │   │
│  └────────┬───────┘   │
│           │           │
│  ┌────────▼────────┐  │
│  │ YOLO Detection │  │
│  └────────┬───────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ Draw bboxes    │  │
│  └────────┬───────┘  │
│           │           │
│  ┌────────▼────────┐  │
│  │ Store + Stream │  │
│  └────────────────┘   │
└───────────────────────┘
```

**Flow:**
1. User clicks "Start" on camera
2. Browser requests camera permission
3. `navigator.mediaDevices.getUserMedia()` opens camera
4. `<video>` element displays live preview
5. JavaScript captures frames to canvas (10 FPS)
6. Canvas → JPEG blob
7. HTTP POST to `/cameras/{id}/upload_frame`
8. Backend decodes JPEG
9. YOLO processes frame
10. Detection results returned to browser
11. UI updated with person count, motion

**Benefits:**
- Works on **any device** with a camera
- Works on **Render** and all cloud deployments
- Multiple users can use their **own cameras**
- No server camera required
- HTTPS requirement handled by Render automatically

---

## File Structure

### New Files

```
static/js/browser_camera.js         # BrowserCamera class
CAMERA_SYSTEM_IMPLEMENTATION.md     # This file
RESPONSIVE_UI_FIXES.md              # Phase 1 documentation
```

### Modified Files

```
app.py                              # Added /cameras/{id}/upload_frame endpoint
static/js/dashboard.js              # Added browser camera integration
templates/base.html                 # Included browser_camera.js script
```

---

## Usage

### For Localhost Development

#### Traditional Server Camera (Webcam on Windows PC)

1. Add camera with source `0` (or `1` for second webcam)
2. Click "Start"
3. Backend opens webcam via cv2.VideoCapture(0)
4. MJPEG stream displays in browser

#### Browser Camera (Your laptop's webcam via browser)

1. Add camera with source `0` or any source
2. Click "Start"
3. If server camera fails, browser camera automatically attempts
4. Browser requests permission
5. Camera opens in browser
6. Frames sent to backend at 10 FPS

### For Same-Wi-Fi LAN Access

**Problem:** HTTP + LAN IP blocks getUserMedia

**Solution:** Use HTTPS with self-signed certificate

```powershell
# Generate self-signed certificate (Windows)
# Install OpenSSL first if not available
openssl req -x509 -newkey rsa:4096 -nodes -out cert.pem -keyout key.pem -days 365
```

Modify `app.py` to use HTTPS in development:

```python
if __name__ == "__main__":
    import ssl
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain('cert.pem', 'key.pem')
    app.run(host="0.0.0.0", port=5000, ssl_context=context, debug=True)
```

Access via: `https://192.168.137.117:5000`

**Trust certificate:**
- **Windows:** Double-click cert.pem → Install → Trusted Root
- **Android:** Settings → Security → Install from storage → Select cert.pem

### For Render Production

**No changes needed!** Render provides HTTPS automatically.

1. Push code to GitHub
2. Render auto-deploys
3. Access via `https://your-app.onrender.com`
4. Browser camera works immediately (HTTPS provided by Render)
5. All users can access with their own device cameras

---

## API Endpoint

### POST `/cameras/<camera_id>/upload_frame`

**Purpose:** Receive browser camera frames and process them

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body:
  - `frame`: JPEG image file (blob)
  - `camera_id`: Integer
  - `frame_number`: Integer (optional)
  - `timestamp`: Integer (milliseconds, optional)

**Response:**
```json
{
  "success": true,
  "camera_id": 1,
  "detections": {
    "person_count": 2,
    "motion_active": false,
    "frame_number": 42,
    "timestamp": 1704556800000
  },
  "processed": true
}
```

**Error Response:**
```json
{
  "error": "Camera not found"
}
```

Status codes:
- 200: Success
- 400: Invalid request (no frame, invalid frame)
- 404: Camera not found
- 500: Processing error

---

## JavaScript API

### BrowserCamera Class

```javascript
const camera = new BrowserCamera(cameraId, {
  frameRate: 10,           // FPS to send to backend
  frameWidth: 640,         // Frame width
  frameHeight: 480,        // Frame height
  facingMode: 'user'       // 'user' (front) or 'environment' (back)
});

// Start camera
const result = await camera.start();
if (result.success) {
  // Camera started, video element available
  const videoElement = result.videoElement;
} else {
  console.error(result.error);
}

// Stop camera
camera.stop();

// Pause/resume frame sending
camera.pause();
camera.resume();

// Switch front/back camera (mobile)
await camera.switchCamera();

// Get stats
const stats = camera.getStats();
// { isRunning, frameCount, frameRate, videoWidth, videoHeight, ... }
```

### Static Methods

```javascript
// Check browser support
if (BrowserCamera.isSupported()) {
  // getUserMedia available
}

// Check secure context (HTTPS or localhost)
if (BrowserCamera.isSecureContext()) {
  // Can use getUserMedia
}

// Get available cameras
const devices = await BrowserCamera.getDevices();
// [{ deviceId, label, kind: 'videoinput' }, ...]
```

---

## Fallback Strategy

The system automatically falls back from server camera to browser camera:

1. User clicks "Start Camera"
2. Try server camera first (POST `/cameras/{id}/start`)
3. If fails:
   - Check if BrowserCamera is supported
   - Attempt browser camera
   - Show error if both fail

This ensures maximum compatibility across environments.

---

## Security Considerations

### HTTPS Requirement

`getUserMedia()` requires secure context:
- ✅ https://
- ✅ localhost
- ✅ 127.0.0.1
- ❌ http://192.168.x.x (LAN IP over HTTP)

### Camera Permission

Browser requests user permission before accessing camera. Users can:
- **Allow:** Camera works
- **Deny:** Error shown, feature unavailable
- **Block:** Permanently deny (user must reset in browser settings)

### Frame Upload Rate

Default: 10 FPS = ~100 frames/minute = ~6000 frames/hour

At 640×480 JPEG ~30KB each:
- 10 FPS ≈ 300 KB/s upload
- 1 minute ≈ 18 MB upload
- 1 hour ≈ 1 GB upload

**Considerations:**
- Mobile data usage
- Server bandwidth
- Processing load

**Optimization:**
- Lower FPS (5-7 for most applications)
- Smaller frame size (480×360)
- Lower JPEG quality (0.75-0.80)

### Privacy

- Camera frames are **not permanently stored** by default
- Only detection results (person count, bounding boxes) logged
- Recording feature creates MP4 files (requires explicit user action)
- Users control when camera is active (Start/Stop buttons)

---

## Testing Checklist

### Localhost (Windows PC)

- [x] Server camera works (webcam via cv2.VideoCapture)
- [x] Browser camera works (same webcam via getUserMedia)
- [x] Detection processes frames correctly
- [x] Person count updates
- [x] MJPEG stream displays
- [x] Start/Stop controls work

### LAN (Same Wi-Fi)

- [ ] HTTPS certificate generated
- [ ] Certificate trusted on Windows
- [ ] Certificate trusted on Android
- [ ] Access via `https://192.168.x.x:5000`
- [ ] Browser camera permission granted
- [ ] Android front camera works
- [ ] Android back camera works (if switchCamera implemented)
- [ ] Multiple devices can connect simultaneously

### Render Production

- [ ] Code pushed to GitHub
- [ ] Render deployment successful
- [ ] HTTPS works automatically
- [ ] Browser camera permission requested
- [ ] Desktop browser camera works
- [ ] Mobile browser camera works
- [ ] Multiple users work independently
- [ ] Detection results accurate
- [ ] No server camera errors in logs

---

## Troubleshooting

### "getUserMedia not supported"

**Cause:** Old browser
**Solution:** Use Chrome, Firefox, Safari, or Edge (recent versions)

### "getUserMedia requires HTTPS or localhost"

**Cause:** Accessing via HTTP on LAN IP
**Solution:** 
1. Use HTTPS with self-signed certificate
2. OR access via localhost tunnel (ngrok, etc.)
3. OR deploy to Render (auto-HTTPS)

### "Camera permission denied"

**Cause:** User clicked "Block" or denied permission
**Solution:** User must reset in browser settings:
- Chrome: Settings → Privacy → Site Settings → Camera
- Firefox: Page Info → Permissions → Use the Camera
- Safari: Preferences → Websites → Camera

### "No camera found"

**Cause:** Device has no camera
**Solution:** Use different device or server camera mode

### "Camera already in use"

**Cause:** Another app/tab is using camera
**Solution:** Close other apps, close duplicate browser tabs

### Frames not uploading

**Cause:** Network error, CORS, authentication
**Solution:**
- Check browser console for errors
- Verify user is logged in
- Check server logs

### High bandwidth usage

**Cause:** High FPS, large frames
**Solution:** Reduce frameRate to 5-7, reduce frameWidth to 480

---

## Future Enhancements

Possible improvements for future versions:

1. **WebRTC** instead of HTTP POST (lower latency, bi-directional)
2. **Motion detection** on browser side (reduce unnecessary uploads)
3. **Camera selection UI** (choose specific camera device)
4. **Recording** from browser camera frames
5. **Thumbnail preview** before starting
6. **Bandwidth meter** (show upload speed)
7. **Offline queueing** (store frames if connection lost)
8. **WebWorker processing** (avoid blocking UI thread)

---

## Credits

- **getUserMedia API:** Modern browser standard (W3C)
- **Canvas API:** Frame extraction
- **OpenCV:** Server-side detection
- **YOLO:** Object detection model
- **Flask:** Backend framework

---

**Status:** ✅ Implementation Complete
**Tested:** Localhost (server camera + browser camera)
**Remaining:** LAN HTTPS testing, Render production testing

