# SecureVision — Deployment Guide

---

## Development (local)

```powershell
python app.py
```

Access at http://127.0.0.1:5000

---

## Production (Linux server with Gunicorn + Nginx)

### 1. Install system packages

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip nginx git -y
# OpenCV system dependencies
sudo apt install libglib2.0-0 libsm6 libxrender1 libxext6 -y
```

### 2. Clone and set up

```bash
git clone https://github.com/tola24234/SecureVision.git
cd SecureVision
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install gunicorn
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — set SECRET_KEY, DATABASE_URL, etc.
```

Generate a secure secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 4. Run with Gunicorn

```bash
gunicorn --workers 1 --bind 0.0.0.0:8000 --timeout 120 "app:app"
```

> Use `--workers 1` because the monitoring service runs background threads per camera.
> Multiple workers would each have separate thread state.

### 5. Nginx reverse proxy (`/etc/nginx/sites-available/securevision`)

```nginx
server {
    listen 80;
    server_name your-domain.com;

    client_max_body_size 50M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # Required for MJPEG streaming
        proxy_buffering off;
        proxy_read_timeout 300s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/securevision /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

### 6. Systemd service (`/etc/systemd/system/securevision.service`)

```ini
[Unit]
Description=SecureVision Security Monitoring
After=network.target

[Service]
User=www-data
WorkingDirectory=/path/to/SecureVision
Environment="PATH=/path/to/SecureVision/.venv/bin"
ExecStart=/path/to/SecureVision/.venv/bin/gunicorn --workers 1 --bind 0.0.0.0:8000 --timeout 120 app:app
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable securevision
sudo systemctl start securevision
```

---

## Important deployment limitations

### Webcam / live camera

Cloud VMs **do not have physical webcams**. Live monitoring with a local webcam only works when SecureVision runs on a machine that has a camera physically attached (laptop, desktop, Raspberry Pi, or a server with an IP camera on the same network).

Options:
- Run on a **local machine or Raspberry Pi** with the webcam attached.
- Use **IP cameras over RTSP** — the RTSP URL works from any network-connected server.
- Use **video files** for demonstration purposes on cloud servers.
- Use **Browser Camera mode** on HTTPS cloud hosts (including Render): the visitor's own webcam is captured with `getUserMedia` in the browser and frames are uploaded to the server, so no server-side camera is needed. The live preview renders inside the Dashboard / Live Monitoring camera card: the raw `<video>` element plus the annotated detection overlay `<canvas>` are attached to the card's `browser-preview-<id>` container (`static/js/browser_camera.js` → `attachPreview()`, wired by `static/js/dashboard.js`). If that container is missing from stale cached markup, the card falls back to the `/stream/<id>` MJPEG image fed by the uploaded, annotated frames.

### YOLO model storage

`yolo11n.pt` (~6 MB) is downloaded automatically by Ultralytics on first run. On cloud servers this requires internet access. Place the file in the project root to avoid downloading on startup.

The custom-trained weights under `models/` are Git LFS objects. Locally, run `git lfs pull` after cloning. On Render, the blueprint's build command downloads and checksum-verifies them (see the Render section above); nothing else is required.

### SQLite for production

SQLite works fine for a single-server deployment. For high-concurrency or multi-server setups:

```bash
DATABASE_URL=postgresql://user:password@host:5432/securevision
```

Then install: `pip install psycopg2-binary`

### Video recordings

Recordings are saved to `recordings/` on the server's local disk. Configure a large enough volume or mount external storage. For cloud deployments consider Amazon S3 or similar object storage.

---

## Render deployment (current live demo)

The application currently runs at <https://securevision-pr.onrender.com/>.
Deployment is described by `render.yaml` in the repository root (single
gunicorn worker with 4 threads, CPU-only inference, Python 3.11).

### Environment variables (Render)

`render.yaml` carries the full list. The model-related variables are:

| Variable | Value on Render | Reason |
|---|---|---|
| `YOLO_MODEL_PATH` | `yolo11n.pt` | Base detector; Ultralytics auto-downloads it on first boot |
| `YOLO_CUSTOM_MODEL_PATH` | `models/best.pt` | Custom 11-class base; fetched by the build command |
| `USE_CUSTOM_MODEL` | `false` | Keep the 80-class pretrained base |
| `STUDY_MODEL_PATH` / `STUDY_MODEL_ENABLED` | `models/best (3).pt` / `true` | 22-class study-object detector (~5.3 MB) fits the memory budget |
| `YOLO_WORLD_ENABLED` | `false` | YOLO-World downloads a 354 MB CLIP checkpoint; exceeds the 512 MB free-tier cap |
| `BEHAVIOR_MODEL_PATH` / `BEHAVIOR_ENABLED` | `models/resnet18_behavior_classifier.pth` / `false` | torchvision import + 44.8 MB checkpoint push the process to the cap; enable only on ≥ 1 GB instances |
| `YOLO_DEVICE` / `YOLO_IMGSZ` | `cpu` / `416` | No GPU on Render; smaller grid cuts activation memory ~40 % |
| `DEFAULT_FPS_LIMIT` | `8` | Lower per-camera frame rate than local (15) to protect CPU/RAM |

### Model weights on Render (Git LFS)

`models/*.pt` and `models/*.pth` are stored as Git LFS pointers in
GitHub, and Render's clone does not fetch LFS objects. The blueprint's
build command therefore downloads the three weight files from GitHub's
LFS media endpoint and verifies each one's SHA-256
(`6871f39a…` for `best.pt`, `c9e2625b…` for `best (3).pt`,
`32978ca9…` for the ResNet18 checkpoint) before installing dependencies.
A wrong or truncated download fails the build instead of leaving the app
to log "model unavailable" at runtime.

### Memory profile (512 MB free tier)

Measured with the Render profile (CPU, `imgsz=416`, YOLO-World off):
torch import ≈ 205 MB, ultralytics + OpenCV ≈ +100 MB, base YOLO11n
weights plus first inference ≈ +65 MB, study model ≈ +60 MB — roughly
350–450 MB steady-state, which leaves headroom for streaming JPEG frames.
Enabling YOLO-World or the behavior classifier on top of that risks the
OOM killer on a 512 MB instance; both remain available by environment
variable on larger plans.

### Health check and persistence

- `/healthz` returns `200` without authentication and is the configured
  health check path (`/` redirects to `/login`).
- The SQLite database, recordings and uploaded frames live on the
  instance's ephemeral filesystem: they are lost on redeploy and on idle
  spin-down (free services sleep after 15 minutes without traffic). For
  durable data attach a persistent disk or a managed Render Postgres and
  set `DATABASE_URL` accordingly.

### Applying changes to an existing Render service

If the service was created from the repository's blueprint, Render
synchronizes `render.yaml` on deploy. If it was created manually, mirror
the blueprint manually once in the dashboard: set the environment
variables above, change the health check path to `/healthz`, and keep the
build/start commands from `render.yaml`.

---

## Recommended hosting platforms

| Platform | Webcam | YOLO CPU | Persistent DB | Free tier |
|---|---|---|---|---|
| Local machine | ✅ | ✅ | ✅ | ✅ |
| Raspberry Pi / SBC | ✅ | ⚠️ slow | ✅ | ✅ |
| DigitalOcean Droplet | ❌ | ✅ | ✅ | ❌ |
| Render (web service) | ✅ browser camera (HTTPS) | ⚠️ limited (CPU; world/behavior models off) | ⚠️ ephemeral | ✅ limited |
| Railway | ❌ | ⚠️ limited | ✅ add-on | ✅ limited |

**Best recommendation for a student demo:** Run locally, then optionally deploy to a DigitalOcean $6/month Droplet with RTSP cameras or video files.
