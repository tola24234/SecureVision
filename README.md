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
- **AI Person Detection:** Uses YOLO11n for person detection and confidence estimation.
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
| Deep Learning | Ultralytics YOLO11n |
| Database | SQLite / PostgreSQL |
| ORM | SQLAlchemy |
| Frontend | HTML5, CSS3, JavaScript |
| UI Framework | Bootstrap 5.3 |
| Data Visualization | Chart.js |
| Authentication | Flask Sessions, Werkzeug |
| Testing | Pytest |

## 💻 Local Installation

### Prerequisites

- Python 3.10 or later
- Git
- Webcam, video file, or RTSP camera

### 1. Clone the Repository

```bash
git clone https://github.com/tola24234/SecureVision.git
cd SecureVision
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

## 🌍 Deployment

SecureVision supports local and server-based deployment.

| Environment | Recommended Setup |
|---|---|
| Development | Local Flask server |
| Laboratory | Computer with connected webcam |
| Production | Linux server with Gunicorn and Nginx |
| Cloud | Render, Railway, or VPS |

**Camera Compatibility:** Cloud-hosted applications cannot directly access a webcam connected to a visitor's computer. Browser camera access requires appropriate permissions and HTTPS. Network cameras require supported streams and network connectivity.

For additional deployment instructions, see [DEPLOYMENT.md](DEPLOYMENT.md).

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
