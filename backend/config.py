import logging
import math
import os
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        LOGGER.warning("Ignoring invalid %s; using the default.", name)
        return default
    if not math.isfinite(value) or not minimum < value <= maximum:
        LOGGER.warning("Ignoring out-of-range %s; using the default.", name)
        return default
    return value


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        LOGGER.warning("Ignoring invalid %s; using the default.", name)
        return default
    if value < minimum:
        LOGGER.warning("Ignoring out-of-range %s; using the default.", name)
        return default
    return value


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
MODEL_CONFIDENCE_THRESHOLD = _env_float("MODEL_CONFIDENCE_THRESHOLD", 0.65, 0.0, 1.0)
OCR_CONFIDENCE_THRESHOLD = _env_float("OCR_CONFIDENCE_THRESHOLD", 45.0, 0.0, 100.0)
MIN_IMAGES_PER_CLASS = _env_int("MIN_IMAGES_PER_CLASS", 5, 1)
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
