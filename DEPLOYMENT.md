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

### YOLO model storage

`yolo11n.pt` (~6 MB) is downloaded automatically by Ultralytics on first run. On cloud servers this requires internet access. Place the file in the project root to avoid downloading on startup.

### SQLite for production

SQLite works fine for a single-server deployment. For high-concurrency or multi-server setups:

```bash
DATABASE_URL=postgresql://user:password@host:5432/securevision
```

Then install: `pip install psycopg2-binary`

### Video recordings

Recordings are saved to `recordings/` on the server's local disk. Configure a large enough volume or mount external storage. For cloud deployments consider Amazon S3 or similar object storage.

---

## Recommended hosting platforms

| Platform | Webcam | YOLO CPU | Persistent DB | Free tier |
|---|---|---|---|---|
| Local machine | ✅ | ✅ | ✅ | ✅ |
| Raspberry Pi / SBC | ✅ | ⚠️ slow | ✅ | ✅ |
| DigitalOcean Droplet | ❌ | ✅ | ✅ | ❌ |
| Render (web service) | ❌ | ⚠️ limited | ⚠️ ephemeral | ✅ limited |
| Railway | ❌ | ⚠️ limited | ✅ add-on | ✅ limited |

**Best recommendation for a student demo:** Run locally, then optionally deploy to a DigitalOcean $6/month Droplet with RTSP cameras or video files.
