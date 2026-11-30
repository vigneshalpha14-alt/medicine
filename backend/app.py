import json
import logging
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from backend import camera, config, database
from backend.image_processing import ImageValidationError, decode_image, encode_jpeg
from backend.label_detection import ocr_available
from backend.predict import service

REPORT_ALLOWLIST = {
    "dataset_report.json",
    "dataset_report.txt",
    "accuracy_report.json",
    "accuracy_report.txt",
    "training_report.txt",
    "training_history.json",
    "accuracy_loss.png",
    "confusion_matrix.png",
    "original_dataset_inventory.json",
    "scoa_dataset_report.txt",
    "scoa_dataset_report.json",
}


class APIError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _safe_relative(path: str) -> str:
    return Path(path).resolve().relative_to(config.RUNTIME_DIR.resolve()).as_posix()


def _store_image(data: bytes, directory: Path) -> tuple[Path, str]:
    image = decode_image(data)
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    path = directory / filename
    path.write_bytes(encode_jpeg(image))
    return path, _safe_relative(str(path))


def _read_upload(upload_id: str) -> bytes:
    upload = database.get_upload(upload_id)
    if not upload:
        raise APIError("Upload ID was not found.", 404)
    path = Path(upload["stored_path"])
    if not path.is_absolute():
        path = config.RUNTIME_DIR / path
    try:
        path.resolve().relative_to(config.UPLOAD_DIR.resolve())
    except ValueError as exc:
        raise APIError("The stored upload path is invalid.", 400) from exc
    if not path.exists():
        raise APIError("The stored upload file is missing.", 404)
    return path.read_bytes()


def _dataset_summary() -> dict[str, Any]:
    path = config.REPORT_DIR / "dataset_report.json"
    if not path.exists():
        return {"available": False, "message": "Run backend/train_model.py to analyze the dataset."}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        scoa_path = config.REPORT_DIR / "scoa_dataset_report.json"
        if scoa_path.exists():
            try:
                data["additional_sources"] = {"scoa": json.loads(scoa_path.read_text(encoding="utf-8"))}
            except (OSError, json.JSONDecodeError):
                data["additional_sources"] = {}
        return {"available": True, "report": data}
    except (OSError, json.JSONDecodeError):
        return {"available": False, "message": "The dataset report could not be read."}


def create_app() -> Flask:
    application = Flask(__name__, static_folder=None)
    application.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    database.initialize_database()

    @application.get("/")
    def index():
        return send_from_directory(config.FRONTEND_DIR, "index.html")

    @application.get("/frontend/<path:filename>")
    def frontend_asset(filename: str):
        if filename not in {"index.html", "style.css", "script.js"}:
            raise APIError("Frontend asset was not found.", 404)
        return send_from_directory(config.FRONTEND_DIR, filename)

    @application.get("/api/status")
    def status():
        available, version = ocr_available()
        return jsonify(
            {
                "status": "running",
                "model": service.model_info(),
                "ocr": {"available": available, "version": version},
                "dataset": _dataset_summary(),
                "camera": camera.camera_status(),
            }
        )

    @application.get("/api/classes")
    def classes():
        return jsonify({"classes": service.classes(), "model_available": service.model_info()["available"]})

    @application.get("/api/dataset")
    def dataset():
        return jsonify(_dataset_summary())

    @application.get("/api/camera/status")
    def camera_status():
        return jsonify(camera.camera_status())

    @application.post("/api/camera/connect")
    def camera_connect():
        data = request.get_json(silent=True) or {}
        try:
            result = camera.connect_camera(
                str(data.get("base_url", "")),
                str(data.get("capture_path", "/capture")),
                str(data.get("stream_path", "/stream")),
            )
        except camera.CameraError as exc:
            database.set_setting("esp32_last_test", "failed")
            return jsonify({"connected": False, "error": str(exc)}), 502
        return jsonify(result)

    @application.post("/api/camera/disconnect")
    def camera_disconnect():
        camera.disconnect_camera()
        return jsonify({"connected": False, "message": "ESP32-CAM marked as disconnected."})

    @application.get("/api/camera/feed")
    def camera_feed():
        try:
            stream = camera.stream_camera()
            first_chunk = next(stream)
        except (camera.CameraError, StopIteration) as exc:
            return jsonify({"error": str(exc) or "The camera returned no stream data."}), 502

        def generate():
            yield first_chunk
            yield from stream

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @application.get("/api/camera/capture")
    def camera_capture():
        try:
            data = camera.fetch_capture()
            decode_image(data)
        except (camera.CameraError, ImageValidationError) as exc:
            return jsonify({"error": str(exc)}), 502
        return Response(data, mimetype="image/jpeg")

    @application.post("/api/upload")
    def upload():
        file = request.files.get("image")
        if file is None or not file.filename:
            raise APIError("Select a JPG, JPEG, PNG, or BMP image to upload.")
        if Path(file.filename).suffix.lower() not in config.ALLOWED_IMAGE_EXTENSIONS:
            raise APIError("Unsupported file type. Use JPG, JPEG, PNG, or BMP.")
        data = file.read()
        try:
            path, relative_path = _store_image(data, config.UPLOAD_DIR / "source")
        except ImageValidationError as exc:
            raise APIError(str(exc)) from exc
        upload_id = uuid.uuid4().hex
        database.save_upload(upload_id, Path(file.filename).name, relative_path)
        return (
            jsonify(
                {
                    "upload_id": upload_id,
                    "filename": path.name,
                    "image_url": f"/api/uploads/{upload_id}",
                    "message": "Image uploaded successfully.",
                }
            ),
            201,
        )

    @application.get("/api/uploads/<upload_id>")
    def uploaded_image(upload_id: str):
        data = _read_upload(upload_id)
        return Response(data, mimetype="image/jpeg")

    @application.post("/api/inspect")
    def inspect():
        file = request.files.get("image")
        upload_id = request.form.get("upload_id", "").strip()
        if file is not None and file.filename:
            if Path(file.filename).suffix.lower() not in config.ALLOWED_IMAGE_EXTENSIONS:
                raise APIError("Unsupported file type. Use JPG, JPEG, PNG, or BMP.")
            data = file.read()
        elif upload_id:
            data = _read_upload(upload_id)
        else:
            raise APIError("Provide an image file or a valid upload_id.")
        try:
            image = decode_image(data)
        except ImageValidationError as exc:
            raise APIError(str(exc)) from exc

        medicine_id = request.form.get("medicine_id", "").strip()
        expected = None
        if medicine_id:
            try:
                expected = database.get_medicine(int(medicine_id))
            except ValueError as exc:
                raise APIError("medicine_id must be an integer.") from exc
            if not expected:
                raise APIError("The selected medicine reference was not found.", 404)

        threshold_value = request.form.get("confidence_threshold", "").strip()
        threshold = None
        if threshold_value:
            try:
                threshold = float(threshold_value)
            except ValueError as exc:
                raise APIError("confidence_threshold must be a number between 0 and 1.") from exc
            if not 0.0 < threshold <= 1.0:
                raise APIError("confidence_threshold must be greater than 0 and at most 1.")

        result = service.inspect(image, expected, threshold)
        path, relative_path = _store_image(encode_jpeg(image), config.INSPECTION_IMAGE_DIR)
        result["image_path"] = relative_path
        result["image_url"] = ""
        inspection_id = database.record_inspection(result)
        result["inspection_id"] = inspection_id
        result["image_url"] = f"/api/inspections/{inspection_id}/image"
        return jsonify(result)

    @application.get("/api/history")
    def history():
        try:
            limit = min(max(int(request.args.get("limit", 50)), 1), 200)
            offset = max(int(request.args.get("offset", 0)), 0)
        except ValueError as exc:
            raise APIError("limit and offset must be integers.") from exc
        return jsonify({"items": database.list_inspections(limit, offset), "limit": limit, "offset": offset})

    @application.get("/api/history/<int:inspection_id>")
    def inspection_detail(inspection_id: int):
        result = database.get_inspection(inspection_id)
        if not result:
            raise APIError("Inspection was not found.", 404)
        result["image_url"] = f"/api/inspections/{inspection_id}/image"
        return jsonify(result)

    @application.get("/api/inspections/<int:inspection_id>/image")
    def inspection_image(inspection_id: int):
        inspection = database.get_inspection(inspection_id)
        if not inspection:
            raise APIError("Inspection was not found.", 404)
        path = config.RUNTIME_DIR / inspection["image_path"]
        try:
            path.resolve().relative_to(config.INSPECTION_IMAGE_DIR.resolve())
        except ValueError as exc:
            raise APIError("Inspection image path is invalid.", 400) from exc
        if not path.exists():
            raise APIError("Inspection image is missing.", 404)
        return send_file(path, mimetype="image/jpeg")

    @application.get("/api/report")
    def report():
        report_data = database.inspection_report()
        accuracy_path = config.REPORT_DIR / "accuracy_report.json"
        if accuracy_path.exists():
            try:
                report_data["training"] = json.loads(accuracy_path.read_text(encoding="utf-8"))
            except json.JSON.JSONDecodeError:
                report_data["training"] = {"available": False}
        else:
            report_data["training"] = {"available": False, "message": "No completed training evaluation is available."}
        report_data["dataset"] = _dataset_summary()
        return jsonify(report_data)

    @application.get("/api/reports/<filename>")
    def report_file(filename: str):
        if filename not in REPORT_ALLOWLIST:
            raise APIError("Report file was not found.", 404)
        path = config.REPORT_DIR / filename
        if not path.exists():
            raise APIError("Report has not been generated yet.", 404)
        return send_file(path)

    @application.get("/api/medicines")
    def medicines():
        return jsonify({"items": database.list_medicines()})

    @application.post("/api/medicines")
    def create_medicine():
        data = request.get_json(silent=True) or {}
        try:
            medicine_id = database.create_medicine(data)
        except ValueError as exc:
            raise APIError(str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise APIError("A reference with this medicine name and batch number already exists.", 409) from exc
        return jsonify(database.get_medicine(medicine_id)), 201

    @application.put("/api/medicines/<int:medicine_id>")
    def update_medicine(medicine_id: int):
        data = request.get_json(silent=True) or {}
        try:
            updated = database.update_medicine(medicine_id, data)
        except ValueError as exc:
            raise APIError(str(exc)) from exc
        except sqlite3.IntegrityError as exc:
            raise APIError("A reference with this medicine name and batch number already exists.", 409) from exc
        if not updated:
            raise APIError("Medicine reference was not found.", 404)
        return jsonify(database.get_medicine(medicine_id))

    @application.delete("/api/medicines/<int:medicine_id>")
    def delete_medicine(medicine_id: int):
        if not database.delete_medicine(medicine_id):
            raise APIError("Medicine reference was not found.", 404)
        return jsonify({"deleted": True, "id": medicine_id})

    @application.get("/api/settings")
    def get_settings():
        return jsonify(
            {
                "model_confidence_threshold": float(database.get_setting("model_confidence_threshold", config.MODEL_CONFIDENCE_THRESHOLD)),
                "ocr_confidence_threshold": config.OCR_CONFIDENCE_THRESHOLD,
                "esp32": camera.configured_camera(),
            }
        )

    @application.put("/api/settings")
    def update_settings():
        data = request.get_json(silent=True) or {}
        if "model_confidence_threshold" in data:
            try:
                value = float(data["model_confidence_threshold"])
            except (TypeError, ValueError) as exc:
                raise APIError("model_confidence_threshold must be a number.") from exc
            if not 0 < value <= 1:
                raise APIError("model_confidence_threshold must be greater than 0 and at most 1.")
            database.set_setting("model_confidence_threshold", str(value))
        return get_settings()

    @application.errorhandler(APIError)
    def api_error(error: APIError):
        return jsonify({"error": str(error)}), error.status_code

    @application.errorhandler(ImageValidationError)
    def image_error(error: ImageValidationError):
        return jsonify({"error": str(error)}), 400

    @application.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "The uploaded image exceeds the 12 MB limit."}), 413

    @application.errorhandler(500)
    def internal_error(error):
        logging.exception("Unhandled API error: %s", error)
        return jsonify({"error": "An internal server error occurred. Check the server log for details."}), 500

    return application


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
