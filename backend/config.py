import os
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _select_runtime_dir() -> Path:
    if os.getenv("VERCEL") == "1":
        return Path(tempfile.gettempdir()) / "medicine"
    try:
        result_dir = BASE_DIR / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=result_dir):
            pass
    except OSError:
        return Path(tempfile.gettempdir()) / "medicine"
    return BASE_DIR


RUNTIME_DIR = _select_runtime_dir()
DATASET_DIR = BASE_DIR / "Dataset"
DATA_CACHE_DIR = BASE_DIR / "data_cache"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "medicine_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

UPLOAD_DIR = RUNTIME_DIR / "uploads"
INSPECTION_IMAGE_DIR = UPLOAD_DIR / "inspections"
RESULT_DIR = RUNTIME_DIR / "results"
REPORT_DIR = BASE_DIR / "reports"
DB_PATH = RESULT_DIR / "medicine_inspection.sqlite3"

FRONTEND_DIR = BASE_DIR / "frontend"
IMAGE_SIZE = (224, 224)
RANDOM_SEED = 42
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MODEL_CONFIDENCE_THRESHOLD = float(os.getenv("MODEL_CONFIDENCE_THRESHOLD", "0.65"))
OCR_CONFIDENCE_THRESHOLD = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "45"))
MIN_IMAGES_PER_CLASS = int(os.getenv("MIN_IMAGES_PER_CLASS", "5"))
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
