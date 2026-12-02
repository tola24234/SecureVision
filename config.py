"""
Application configuration loaded from environment variables.
Copy .env.example to .env and adjust values before running.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Flask
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

    # Database
    SQLALCHEMY_DATABASE_URI: str = os.environ.get(
        "DATABASE_URL", "sqlite:///security_monitoring.db"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # Detection
    DEFAULT_CONFIDENCE: float = float(os.environ.get("DEFAULT_CONFIDENCE", "0.45"))
    DEFAULT_FPS_LIMIT: int = int(os.environ.get("DEFAULT_FPS_LIMIT", "15"))

    # Alerting
    ALERT_COOLDOWN_SECONDS: int = int(os.environ.get("ALERT_COOLDOWN_SECONDS", "10"))

    # YOLO model (place weights in the models/ directory)
    YOLO_MODEL_PATH: str = os.environ.get("YOLO_MODEL_PATH", "yolo11n.pt")

    # Streaming
    STREAM_JPEG_QUALITY: int = 80
