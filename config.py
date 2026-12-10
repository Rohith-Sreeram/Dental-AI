import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
    UPLOAD_FOLDER = BASE_DIR / os.getenv("UPLOAD_FOLDER", "uploads")
    RESULTS_FOLDER = BASE_DIR / os.getenv("RESULTS_FOLDER", "results")
    MODEL_PATH = BASE_DIR / os.getenv("YOLO_MODEL_PATH", "models/best.pt")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_IMAGE_BYTES", str(15 * 1024 * 1024)))
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    IMAGE_RETENTION_HOURS = int(os.getenv("IMAGE_RETENTION_HOURS", "24"))
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://localhost:5000,http://127.0.0.1:5000"
        ).split(",")
        if origin.strip()
    ]
    GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip() or None
    GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
    AUTO_OPEN_BROWSER = os.getenv("AUTO_OPEN_BROWSER", "true").lower() not in {"0", "false", "no"}
    YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))
    YOLO_IOU = float(os.getenv("YOLO_IOU", "0.45"))
    YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "640"))
    LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.60"))
    FLASK_ENV = os.getenv("FLASK_ENV", "development")
