import json
import threading
from typing import Any

import numpy as np

from . import config, database
from .image_processing import assess_image_quality, model_input, opencv_physical_checks
from .label_detection import extract_label, verify_label

_GOOD_TOKENS = {"good", "ok", "normal", "intact", "valid", "acceptable", "pass", "correct", "healthy"}
_DEFECT_TOKENS = {
    "bad",
    "defect",
    "defective",
    "damaged",
    "torn",
    "crack",
    "cracked",
    "broken",
    "missing",
    "contaminated",
    "contamination",
    "expired",
    "unsealed",
    "leak",
    "leaking",
}


class InspectionService:
    def __init__(self) -> None:
        self._model = None
        self._classes: list[str] = []
        self._metadata: dict[str, Any] = {}
        self._model_mtime: float | None = None
        self._lock = threading.Lock()

    def _load_if_needed(self, force: bool = False) -> bool:
        with self._lock:
            if not config.MODEL_PATH.exists() or not config.CLASS_NAMES_PATH.exists():
                self._model = None
                self._classes = []
                self._metadata = {}
                return False
            mtime = config.MODEL_PATH.stat().st_mtime
            if not force and self._model is not None and mtime == self._model_mtime:
                return True
            try:
                from tensorflow import keras

                mapping = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
                classes = mapping.get("classes", mapping) if isinstance(mapping, dict) else mapping
                if isinstance(classes, dict):
                    classes = [classes[key] for key in sorted(classes, key=lambda value: int(value))]
                self._model = keras.models.load_model(config.MODEL_PATH, compile=False)
                self._classes = [str(value) for value in classes]
                self._metadata = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8")) if config.MODEL_METADATA_PATH.exists() else {}
                self._model_mtime = mtime
                return True
            except Exception:
                self._model = None
                self._classes = []
                self._metadata = {}
                return False

    def model_info(self) -> dict[str, Any]:
        loaded = self._load_if_needed()
        return {
            "available": loaded,
            "model_path": str(config.MODEL_PATH.relative_to(config.BASE_DIR)) if config.MODEL_PATH.exists() else None,
            "classes": self._classes,
            "metadata": self._metadata,
            "message": "Model loaded." if loaded else "No valid trained model is available. Run backend/train_model.py first.",
        }

    def classes(self) -> list[str]:
        self._load_if_needed()
        return self._classes

    @staticmethod
    def _class_semantics(class_name: str) -> str:
        tokens = set(class_name.lower().replace("-", "_").split("_"))
        if tokens & _DEFECT_TOKENS:
            return "DEFECT"
        if tokens & _GOOD_TOKENS:
            return "PASS"
        return "UNKNOWN"

    def inspect(self, image: np.ndarray, expected: dict[str, Any] | None, confidence_threshold: float | None = None) -> dict[str, Any]:
        threshold = confidence_threshold if confidence_threshold is not None else config.MODEL_CONFIDENCE_THRESHOLD
        configured = database.get_setting("model_confidence_threshold")
        if confidence_threshold is None and configured:
            try:
                threshold = float(configured)
            except ValueError:
                pass
        if not 0.0 < threshold <= 1.0:
            raise ValueError("Model confidence threshold must be greater than 0 and at most 1.")

        quality = assess_image_quality(image)
        physical_checks = opencv_physical_checks(image)
        model_loaded = self._load_if_needed()
        probabilities: dict[str, float] = {}
        predicted_class = "MODEL UNAVAILABLE"
        confidence = 0.0
        semantics = "UNKNOWN"
        reasons = list(quality["issues"])

        if model_loaded and self._model is not None:
            inputs = np.expand_dims(model_input(image), axis=0)
            values = self._model.predict(inputs, verbose=0)[0]
            values = np.asarray(values, dtype=float)
            if values.size != len(self._classes) or not np.all(np.isfinite(values)):
                raise RuntimeError("The model output does not match the saved class mapping.")
            predicted_index = int(np.argmax(values))
            predicted_class = self._classes[predicted_index]
            confidence = float(values[predicted_index])
            probabilities = {name: round(float(value), 6) for name, value in zip(self._classes, values)}
            semantics = self._class_semantics(predicted_class)
            if confidence < threshold:
                reasons.append(f"Model confidence {confidence:.2%} is below the required {threshold:.2%}.")
            if semantics == "UNKNOWN":
                reasons.append(f"The class '{predicted_class}' has no configured good/defect interpretation.")
        else:
            reasons.append("A trained model is not available.")

        strong_visual_cues = [finding for finding in physical_checks.findings if finding["score"] >= 0.65]
        if strong_visual_cues and semantics == "PASS":
            reasons.extend(f"OpenCV suggests {finding['type'].replace('_', ' ')}; manual recheck is required." for finding in strong_visual_cues)

        if semantics == "DEFECT" and confidence >= threshold and quality["acceptable"]:
            physical_status = "PHYSICAL DEFECT"
        elif semantics == "PASS" and confidence >= threshold and quality["acceptable"] and not strong_visual_cues:
            physical_status = "PASS"
        else:
            physical_status = "RECHECK REQUIRED"

        ocr = extract_label(image)
        label_verification = verify_label(ocr, expected)

        if physical_status == "PHYSICAL DEFECT" and label_verification["status"] == "LABEL MISMATCH":
            final_result = "MULTIPLE DEFECTS"
        elif physical_status == "PHYSICAL DEFECT":
            final_result = "PHYSICAL DEFECT"
        elif label_verification["status"] == "LABEL MISMATCH":
            final_result = "LABEL MISMATCH"
        elif physical_status == "PASS" and label_verification["status"] == "PASS":
            final_result = "GOOD PACKAGE"
        else:
            final_result = "RECHECK REQUIRED"
            reasons.extend(label_verification["issues"])

        return {
            "prediction": {
                "predicted_class": predicted_class,
                "confidence": round(confidence, 6),
                "probabilities": probabilities,
                "threshold": threshold,
                "model_available": model_loaded,
            },
            "quality": quality,
            "physical_checks": {
                "findings": physical_checks.findings,
                "metrics": physical_checks.metrics,
                "note": physical_checks.note,
            },
            "physical_status": physical_status,
            "ocr": ocr,
            "label_verification": label_verification,
            "final_result": final_result,
            "reasons": list(dict.fromkeys(reasons)),
            "limitations": [
                "This is a decision-support system, not a substitute for regulated pharmaceutical quality control.",
                "Classification does not identify exact defect locations unless a separate object-detection model is trained.",
            ],
        }


service = InspectionService()
