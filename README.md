# SecureVision | Intelligent Security Monitoring System

**SecureVision** is an intelligent video surveillance application developed using Python, Flask, Computer Vision, and Deep Learning. It integrates YOLO11n and OpenCV to detect people, monitor restricted areas, identify motion, and generate automated security alerts.

The platform provides a centralized web-based interface for real-time monitoring, camera management, event tracking, video recording, and security analytics.

## 🌐 Live Application

**Access SecureVision:** https://securevision-pr.onrender.com/

## 🔑 Default Login Credentials

The application provides the following default administrator credentials for accessing the SecureVision system.

| Field | Default Value |
|---|---|
| Username | `admin` |
| Password | `admin123` |

**Note:** These are the default demo credentials for system evaluation. Change the default password before using the application in a production environment.

## 🚀 Core Features

- **Real-Time Video Monitoring:** Supports webcams, video files, and RTSP camera streams.
- **Browser Camera Mode:** Client-side `getUserMedia` capture with frame upload, so visitors' own cameras work on HTTPS cloud hosts (including Render) that have no server-side webcam. The raw `<video>` feed and the annotated detection `<canvas>` are inserted into each camera card's `browser-preview-<id>` container by `dashboard.js`, with the server MJPEG stream retained as a fallback when that container is unavailable.
- **AI Person Detection:** Uses YOLO11n for person detection and confidence estimation.
- **Study-Object Detection:** Custom-trained 22-class YOLO11n model detects study-related objects (laptop, pen, water bottle, iPad, …).
- **Open-Vocabulary Detection:** Optional YOLO-World side model adds extra object classes on top of the base model. Enabled by default locally; disabled on Render's 512 MB free instances (see Deployment below).
- **Experimental Behavior Classification:** A ResNet18 classifier labels frames aggressive / non_aggressive. Display-only and always marked EXPERIMENTAL — see the model table below. Enabled by default locally; disabled on Render's free tier for memory reasons.
- **Restricted Zone Monitoring:** Polygon-based zone configuration and entry detection.
- **Motion Detection:** OpenCV MOG2-based background subtraction.
- **Automated Alerts:** Notifications for restricted-zone entry, motion events, and camera disconnections.
- **Video Recording:** Manual and event-triggered recording with pre-event buffering.
- **Event Management:** Searchable, filterable, and paginated event history.
- **Administration:** User, camera, zone, and database management.
- **Reports and Analytics:** Security event statistics and visual reports.
- **Responsive Dashboard:** Bootstrap 5 interface with a collapsible navigation sidebar.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Computer Vision | OpenCV |
| Deep Learning | Ultralytics YOLO11n, YOLO-World, PyTorch ResNet18 |
| Database | SQLite / PostgreSQL |
| ORM | SQLAlchemy |
| Frontend | HTML5, CSS3, JavaScript |
| UI Framework | Bootstrap 5.3 |
| Data Visualization | Chart.js |
| Authentication | Flask Sessions, Werkzeug |
| Testing | Pytest |

## 🧠 Trained Models

All trained weights live in the `models/` directory and are stored with
**Git LFS** (patterns `models/*.pt` and `models/*.pth`). After cloning:

```bash
git lfs install
git lfs pull
```

Each model is loaded exactly once per application run and can be
enabled/disabled independently. See [`models/README.md`](models/README.md)
for the full manifest: file sizes, SHA-256 checksums and complete class
lists.

| File | Architecture | Classes | Purpose | Default |
|---|---|---|---|---|
| `models/best.pt` | YOLO11n (detect) | 11 — person, car, motorcycle, bus, truck, bicycle, train, boat, backpack, handbag, suitcase | Person/vehicle security detection. Selected as the base model when `USE_CUSTOM_MODEL=true` | optional base model |
| `models/best (3).pt` | YOLO11n (detect) | 22 — Apple-Pencil, Bag, Calculator, Charging-cable, Earphones, Glasses, Keyboard, Keys, Laptop, Lecture-notes, Markers, Mobile phone, Mouse, PC, Pen, Screen, StudentID_card, Wallet, Watch, Water bottle, iPad-Air, iPad-Pro | Study-related object detection. **Contains no `person` class** — person/vehicle detection always stays with the base model | enabled |
| `models/resnet18_behavior_classifier.pth` | torchvision ResNet18, `fc` → 2 outputs | aggressive (0), non_aggressive (1) | Experimental frame-level behavior classification | enabled (display-only) |
| `models/best (1).pt` | — | — | Byte-for-byte duplicate of `models/best.pt` (SHA-256 identical). Not loaded — the application never loads duplicate weights | not loaded |

The base detector is either `yolo11n.pt` (80 COCO classes, default) or
`models/best.pt` (11 classes, custom-trained). Both include `person`, so
person counting and restricted-zone alerts keep working with either choice.
Detections from the additional models are merged with IoU-based duplicate
suppression; boxes are tagged with their source (base / `W` YOLO-World /
`S` study model).

### Experimental ResNet18 behavior classifier — limitations

- Trained on **only 11 videos**, so it is neither reliable nor production-ready.
- Predictions are displayed with an explicit `BEHAVIOR (EXPERIMENTAL)` label
  on streams, and in a separate dashboard panel marked EXPERIMENTAL.
- It **never** triggers alerts, events, recordings, or any other security
  action. A predicted `aggressive` label is not confirmed aggression.
- The classifier runs on a throttled frame interval (default every 25th
  processed frame) to preserve CPU/GPU headroom for detection and recording.
- Class mapping is read from the checkpoint (`class_mapping`), and inference
  uses 224×224 input with ImageNet normalization.

## ⚙️ Model Configuration

Model behaviour is controlled from `.env` (startup defaults) and the
Settings page (live overrides persisted in the database).

| Variable | Default | Meaning |
|---|---|---|
| `YOLO_MODEL_PATH` | `yolo11n.pt` | Pretrained base detector |
| `YOLO_CUSTOM_MODEL_PATH` | `models/best.pt` | Custom 11-class base detector |
| `USE_CUSTOM_MODEL` | `false` | `true` selects the custom base model at startup |
| `YOLO_IMGSZ` / `YOLO_DEVICE` | `416` / `cpu` | YOLO inference size and device (`cpu`, `cuda`, `auto`) |
| `YOLO_WORLD_ENABLED` | `true` | Enables the YOLO-World open-vocabulary side model |
| `YOLO_WORLD_CONFIDENCE` | `0.20` | YOLO-World confidence threshold |
| `YOLO_WORLD_INTERVAL` | `5` | Run YOLO-World every N-th frame |
| `STUDY_MODEL_PATH` | `models/best (3).pt` | 22-class study-object model weights |
| `STUDY_MODEL_ENABLED` | `true` | Enables study-object detection |
| `STUDY_MODEL_CONFIDENCE` | `0.35` | Study-model confidence threshold |
| `STUDY_MODEL_INTERVAL` | `5` | Run the study model every N-th frame |
| `BEHAVIOR_MODEL_PATH` | `models/resnet18_behavior_classifier.pth` | ResNet18 checkpoint |
| `BEHAVIOR_ENABLED` | `true` | Enables the experimental classifier (display-only); `render.yaml` sets `false` on Render free tier |
| `BEHAVIOR_INTERVAL` | `25` | Classify every N-th processed frame |

> **Render note:** on Render the startup defaults come from `render.yaml`
> (or the dashboard environment variables), not `.env`. The blueprint
> deliberately ships memory-safe values for 512 MB free instances:
> `YOLO_WORLD_ENABLED=false`, `BEHAVIOR_ENABLED=false`,
> `STUDY_MODEL_ENABLED=true`, `YOLO_DEVICE=cpu`, `YOLO_IMGSZ=416`.

Enable/disable at runtime: **Settings** page → *Study-Object Detection* and
*Behavior Classification (ResNet18)* toggles. The base YOLO model is switched
from the same page (or `POST /api/model/switch`). Missing model files or load
errors are logged, reported on the Settings page as *unavailable*, and
degrade gracefully — monitoring continues with the remaining models.

## 💻 Local Installation

### Prerequisites

- Python 3.10 or later
- Git
- Webcam, video file, or RTSP camera

### 1. Clone the Repository

Git LFS is required before cloning so the trained weights in `models/`
are fetched as binaries instead of pointer stubs:

```bash
git lfs install
git clone https://github.com/tola24234/SecureVision.git
cd SecureVision
git lfs pull
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create your environment configuration file.

**Windows:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Generate a secure Flask secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Add the generated key to your `.env` file and configure the required environment variables.

### 5. Run the Application

```bash
python app.py
```

Open your browser:

http://127.0.0.1:5000

## 🧪 Testing

Run the automated test suite:

```bash
pytest tests/ -v
```

The suite covers model loading and class-name verification for all three
trained components, image and video inference, webcam probing, zone/motion/
event/recording behaviour, and the Flask dashboard/API endpoints. See
`tests/test_model_integration.py` for the model-integration tests.

Component-level verification harnesses committed with the repo
(`diag_models.py`, `diag_full_pipeline.py`, `diag_hybrid_e2e.py`,
`diag_e2e_app.py`) run against a locally started server where noted in
their docstrings. Other `diag_*.py` files are local scratch and excluded
from version control.

## 🌍 Deployment

SecureVision supports local and server-based deployment.

| Environment | Recommended Setup |
|---|---|
| Development | Local Flask server |
| Laboratory | Computer with connected webcam |
| Production | Linux server with Gunicorn and Nginx |
| Cloud | Render (see below), Railway, or VPS |

**Camera Compatibility:** Cloud-hosted applications cannot directly access a webcam connected to a visitor's computer. Browser camera access requires appropriate permissions and HTTPS. Network cameras require supported streams and network connectivity.

For additional deployment instructions, see [DEPLOYMENT.md](DEPLOYMENT.md).

### Deploying to Render (current live deployment)

The live demo runs on Render at <https://securevision-pr.onrender.com/>.
`render.yaml` in the repository root is the deployment blueprint; the key
points are documented in detail in [DEPLOYMENT.md](DEPLOYMENT.md):

- **Model weights.** The trained weights are Git LFS objects, which
  Render's clone does not resolve. The blueprint's build command downloads
  `models/best.pt`, `models/best (3).pt` and
  `models/resnet18_behavior_classifier.pth` from GitHub's LFS media
  endpoint and verifies each file's SHA-256 before installing
  dependencies. `yolo11n.pt` (the base detector) is auto-downloaded by
  Ultralytics on first boot.
- **Memory budget (512 MB free tier).** YOLO-World and the experimental
  ResNet18 behavior classifier are disabled by default on Render because
  together with torch/ultralytics they exceed the cap (YOLO-World alone
  loads a 354 MB CLIP checkpoint). Study-object detection stays enabled.
  Flip `YOLO_WORLD_ENABLED` / `BEHAVIOR_ENABLED` to `true` only on an
  instance with at least 1 GB RAM.
- **Health check.** `/healthz` answers `200` without authentication; the
  blueprint points Render's health check path at it (`/` redirects to the
  login page, which is not a valid health signal).
- **Ephemeral storage.** SQLite data, uploaded frames and recordings live
  on the instance filesystem and are lost on every redeploy or idle
  spin-down (Render free services spin down after 15 minutes without
  traffic). Attach a persistent disk or a managed Postgres on a paid plan
  for durable data.
- **Applying blueprint changes.** If the service was created manually
  rather than from the blueprint, mirror the blueprint's environment
  variables in the Render dashboard (Settings → Environment) and set the
  health check path to `/healthz`; pushing `render.yaml` alone does not
  change an existing non-blueprint service.

## 🔐 Security and Privacy

- Authentication is required to access protected application functionality.
- No facial recognition or identity identification is implemented.
- Security alerts are intended for human review.
- Only authorized camera feeds and video footage should be processed.
- Sensitive configuration values must be stored securely.
- Strong passwords and HTTPS are recommended for production deployments.

## 👨‍💻 Developer

**Tola Feyisa**

Computer Science | Python Development | Computer Vision | Cybersecurity

- **GitHub:** https://github.com/tola24234
- **Project Repository:** https://github.com/tola24234/SecureVision
- **Live Application:** https://securevision-pr.onrender.com/

---

**SecureVision – Intelligent Surveillance Through Computer Vision and Deep Learning.**
