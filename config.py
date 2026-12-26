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

    # YOLO model selection
    # ----------------------------------------------------------------
    # YOLO_MODEL_PATH  : path to the original model (default yolo11n.pt
    #                    in the project root; Ultralytics auto-downloads it).
    # YOLO_CUSTOM_MODEL_PATH : path to the custom-trained model weights.
    #                    Set USE_CUSTOM_MODEL=true to activate it.
    # USE_CUSTOM_MODEL : "true" / "1" / "yes" to use the custom model,
    #                    anything else uses the original.  Default: false.
    # ----------------------------------------------------------------
    YOLO_MODEL_PATH: str = os.environ.get("YOLO_MODEL_PATH", "yolo11n.pt")
    YOLO_CUSTOM_MODEL_PATH: str = os.environ.get(
        "YOLO_CUSTOM_MODEL_PATH", "models/best.pt"
    )
    USE_CUSTOM_MODEL: bool = os.environ.get(
        "USE_CUSTOM_MODEL", "false"
    ).strip().lower() in ("true", "1", "yes")

    # ── Hybrid: YOLO-World open-vocabulary side ─────────────────────────
    # Adds an extra vocabulary (pen, pencil, toothbrush, …) on top of the
    # COCO classes YOLO11n already detects.  Comma-separated class list;
    # edit freely — the vocabulary is re-embedded once on next startup.
    YOLO_WORLD_MODEL_PATH: str = os.environ.get(
        "YOLO_WORLD_MODEL_PATH", "yolov8s-worldv2.pt"
    )
    YOLO_WORLD_ENABLED: bool = os.environ.get(
        "YOLO_WORLD_ENABLED", "true"
    ).strip().lower() in ("true", "1", "yes")
    # ── World-vocabulary defaults (hybrid open-vocabulary side) ───────
    # 45 prompts: the original 11 plus the university-environment
    # expansion (electronics, campus objects, personal items, vehicles).
    YOLO_WORLD_CLASSES: str = os.environ.get(
        "YOLO_WORLD_CLASSES",
        "pen,pencil,toothbrush,stone,water bottle,book,cup,chair,"
        "shirt,jacket,trousers,"
        "mobile phone,laptop,desktop computer,computer monitor,keyboard,"
        "computer mouse,headphones,television,printer,projector,calculator,"
        "desk,whiteboard,backpack,notebook,textbook,paper,clock,"
        "classroom chair,school bag,"
        "umbrella,shoes,sandals,wallet,keys,eyeglasses,plate,spoon,fork,"
        "electric fan,scissors,bicycle,motorcycle,car",
    )
    YOLO_WORLD_CONFIDENCE: float = float(
        os.environ.get("YOLO_WORLD_CONFIDENCE", "0.20")
    )
    YOLO_WORLD_INTERVAL: int = int(
        os.environ.get("YOLO_WORLD_INTERVAL", "5")
    )

    # ── Study-object YOLO model (models/best (3).pt, 22 classes) ───────
    # Detects study-related objects (laptop, pen, water bottle, iPad, …).
    # It contains NO 'person' class — person/vehicle detection stays with
    # the base model above.  Inference runs every STUDY_MODEL_INTERVAL-th
    # frame and the last result is reused in between.
    STUDY_MODEL_PATH: str = os.environ.get(
        "STUDY_MODEL_PATH", "models/best (3).pt"
    )
    STUDY_MODEL_ENABLED: bool = os.environ.get(
        "STUDY_MODEL_ENABLED", "true"
    ).strip().lower() in ("true", "1", "yes")
    STUDY_MODEL_CONFIDENCE: float = float(
        os.environ.get("STUDY_MODEL_CONFIDENCE", "0.35")
    )
    STUDY_MODEL_INTERVAL: int = int(
        os.environ.get("STUDY_MODEL_INTERVAL", "5")
    )

    # ── EXPERIMENTAL ResNet18 behavior classifier ──────────────────────
    # models/resnet18_behavior_classifier.pth — two classes
    # (aggressive / non_aggressive).  Trained on only 11 videos:
    # EXPERIMENTAL, display-only.  It never triggers alerts, events or
    # recordings on its own.  Classifies every BEHAVIOR_INTERVAL-th
    # processed frame.
    BEHAVIOR_MODEL_PATH: str = os.environ.get(
        "BEHAVIOR_MODEL_PATH", "models/resnet18_behavior_classifier.pth"
    )
    BEHAVIOR_ENABLED: bool = os.environ.get(
        "BEHAVIOR_ENABLED", "true"
    ).strip().lower() in ("true", "1", "yes")
    BEHAVIOR_INTERVAL: int = int(
        os.environ.get("BEHAVIOR_INTERVAL", "25")
    )

    @classmethod
    def active_model_path(cls) -> str:
        """Return the model path that should be loaded at startup."""
        return cls.YOLO_CUSTOM_MODEL_PATH if cls.USE_CUSTOM_MODEL else cls.YOLO_MODEL_PATH

    # Settings-page key used to persist the active model selection in the DB.
    # Value is "custom" or "pretrained".
    ACTIVE_MODEL_SETTING_KEY: str = "active_model"

    # Streaming
    STREAM_JPEG_QUALITY: int = 80
