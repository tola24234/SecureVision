# SecureVision – Intelligent Security Monitoring System

SecureVision is an AI-powered security monitoring application built with Python, Flask, OpenCV, and YOLO11n. It provides real-time video monitoring, person detection, restricted-area monitoring, motion detection, automated alerts, and event management through a web-based dashboard.

## 🌐 Live Demo

**Application:** https://securevision-pr.onrender.com/

## 🚀 Features

- 🎥 Live camera monitoring (Webcam, video, and RTSP).
- 🤖 AI-powered person detection using YOLO11n.
- 🔴 Restricted-area monitoring with polygon zones.
- 📊 Motion detection using OpenCV MOG2.
- 🔔 Automated security alerts.
- 🎬 Manual and event-triggered video recording.
- 📋 Event history and management.
- 🗄️ Database and user administration.
- 📈 Reports and security analytics.
- 🌐 Responsive web dashboard.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| Computer Vision | OpenCV |
| Deep Learning | YOLO11n |
| Database | SQLite, PostgreSQL |
| ORM | SQLAlchemy |
| Frontend | HTML, CSS, JavaScript |
| UI Framework | Bootstrap 5 |
| Charts | Chart.js |
| Testing | Pytest |

## 💻 Run Locally

```bash
git clone https://github.com/tola24234/SecureVision.git
cd SecureVision

python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables using `.env.example`, then start:

```bash
python app.py
```

Open: http://127.0.0.1:5000

## 🧪 Run Tests

```bash
pytest tests/ -v
```

## 🔒 Privacy and Security

- No facial recognition is implemented.
- Alerts require human review.
- Only authorized camera feeds should be monitored.
- Protect application credentials and environment variables.

**Deployment Note:** Cloud hosting does not provide direct access to a webcam connected to a visitor's device. Local camera access and supported network camera streams depend on the deployment environment.

## 👨‍💻 Developer

**Tola Feyisa**

Computer Science | Computer Vision | Python Development

- GitHub: https://github.com/tola24234
- Repository: https://github.com/tola24234/SecureVision

---

**SecureVision – Smarter Security Monitoring Through Computer Vision and Deep Learning.**
