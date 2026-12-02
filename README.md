# SecureVision — Intelligent Security Monitoring System

A Python-based security monitoring application using Computer Vision and Deep Learning to analyze live video, detect people, monitor restricted areas, and alert operators automatically.

**Course:** Computer Vision and Image Processing — Haramaya University, College of Computing and Informatics  
**Academic Year:** 2026

---

## Features

- 🎥 **Live camera feeds** — webcam, video file, or RTSP stream
- 🤖 **YOLO11n person detection** — real-time bounding boxes and confidence scores
- 🔴 **Restricted zone monitoring** — polygon-based entry detection with alerts
- 📊 **Motion detection** — MOG2 background subtraction
- 🔔 **Automatic alerts** — zone entry, motion, and camera-disconnect events
- 🎬 **Video recording** — manual and event-triggered recordings with pre-event buffer
- 📋 **Event history** — filterable, paginated, reviewable event log
- 🗄️ **Database management** — admin panel for users, cameras, zones, events, backups
- 📈 **Reports & Analytics** — 7-day event chart, type breakdown
- 🌐 **Web dashboard** — responsive Bootstrap 5 interface with collapsible sidebar

---

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python 3.12, Flask 3 |
| Database | SQLite (dev) / PostgreSQL (prod), SQLAlchemy |
| Computer Vision | OpenCV 5, Ultralytics YOLO11n |
| Frontend | Bootstrap 5.3, Bootstrap Icons, Chart.js |
| Auth | Session-based, Werkzeug password hashing |

---

## Quick Start

### Prerequisites

- Python 3.10 or later
- A webcam, video file, or RTSP stream
- `yolo11n.pt` model weights (downloaded automatically by Ultralytics on first run)

### 1. Clone the repository

```bash
git clone https://github.com/tola24234/SecureVision.git
cd SecureVision
```

### 2. Create and activate a virtual environment

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `ultralytics` will automatically download `yolo11n.pt` (~6 MB) on first run if it is not present.

### 4. Configure environment

```bash
# Windows
copy .env.example .env

# Linux / macOS
cp .env.example .env
```

Edit `.env` and set a strong `SECRET_KEY`:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 5. Run the application

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

Default credentials: **admin / admin123** — change this after first login.

---

## Project Structure

```
SecureVision/
├── app.py                      # Flask entry point and all routes
├── config.py                   # Configuration from environment variables
├── requirements.txt
├── .env.example                # Environment variable template
│
├── core/                       # Computer vision pipeline
│   ├── video_manager.py        # OpenCV VideoCapture wrapper
│   ├── preprocessing.py        # Frame resize, encode helpers
│   ├── detector.py             # YOLO11n person detector
│   ├── motion_detector.py      # MOG2 background subtraction
│   ├── zones.py                # Polygon zone management
│   ├── event_engine.py         # Zone-entry rules + cooldown
│   └── alerts.py               # In-memory alert queue
│
├── database/
│   ├── models.py               # SQLAlchemy ORM models
│   └── database.py             # DB helpers, backup/restore
│
├── services/
│   ├── monitoring_service.py   # Per-camera background thread
│   └── recording_service.py    # OpenCV VideoWriter service
│
├── templates/                  # Jinja2 HTML templates
├── static/                     # CSS and JavaScript
│   ├── css/
│   └── js/
│
├── tests/                      # pytest test suite
├── recordings/                 # Saved video clips (not in Git)
├── backups/                    # Database backups (not in Git)
└── models/                     # YOLO weights directory (not in Git)
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Default Login

| Field | Value |
|---|---|
| Username | `admin` |
| Password | `admin123` |

**Change the default password immediately after first login.**

---

## Deployment Notes

This application requires:

- A machine with a **physical webcam or RTSP camera** for live monitoring
- Enough CPU (and optionally GPU) for real-time YOLO inference
- Persistent file storage for the SQLite database and video recordings

### Recommended environments

| Use case | Platform |
|---|---|
| Local / lab demonstration | Run directly with `python app.py` |
| Team / office deployment | Linux VM or bare-metal server with Gunicorn + Nginx |
| Cloud (video files only) | Render, Railway, or any VPS (webcam not available in cloud) |

See [DEPLOYMENT.md](DEPLOYMENT.md) for full production setup instructions.

---

## Privacy and Security

- No facial recognition is implemented.
- All alerts require human review before any action is taken.
- Use only cameras and footage you are authorized to process.
- Store `.env` securely and never commit it to version control.
- Apply an event retention policy in Settings to limit stored data.

---

## License

This project was developed for academic purposes at Haramaya University.
