import io
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import camera, config, database
from backend.image_processing import (
    ImageValidationError,
    PhysicalChecks,
    decode_image,
    encode_jpeg,
    model_input,
)
from backend.label_detection import parse_date, verify_label
from backend.predict import InspectionService

FIXTURE = ROOT / "tests" / "fixtures" / "scoa_sample.jpg"
FIXTURE_BYTES = FIXTURE.read_bytes()
TEST_IMAGE_BYTES = encode_jpeg(np.full((128, 128, 3), 180, dtype=np.uint8))


class ConfigurationTests(unittest.TestCase):
    def test_vercel_manifest_includes_runtime_dependencies(self):
        manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        dependencies = {
            requirement.split("==", 1)[0].lower()
            for requirement in manifest["project"]["dependencies"]
        }
        self.assertTrue(
            {"flask", "numpy", "opencv-python-headless", "pillow", "pytesseract", "requests"}.issubset(dependencies)
        )

    def test_invalid_float_environment_values_use_defaults(self):
        for value in ("", " ", "abc", "nan", "inf", "-inf", "0", "-0.1", "1.1"):
            with self.subTest(value=value), patch.dict(os.environ, {"MODEL_CONFIDENCE_THRESHOLD": value}):
                self.assertEqual(config._env_float("MODEL_CONFIDENCE_THRESHOLD", 0.65, 0.0, 1.0), 0.65)

    def test_invalid_integer_environment_values_use_defaults(self):
        for value in ("", " ", "abc", "5.5", "0", "-1"):
            with self.subTest(value=value), patch.dict(os.environ, {"MIN_IMAGES_PER_CLASS": value}):
                self.assertEqual(config._env_int("MIN_IMAGES_PER_CLASS", 5, 1), 5)

    def test_valid_environment_values_are_preserved(self):
        with patch.dict(
            os.environ,
            {
                "MODEL_CONFIDENCE_THRESHOLD": "0.8",
                "OCR_CONFIDENCE_THRESHOLD": "55",
                "MIN_IMAGES_PER_CLASS": "7",
            },
        ):
            self.assertEqual(config._env_float("MODEL_CONFIDENCE_THRESHOLD", 0.65, 0.0, 1.0), 0.8)
            self.assertEqual(config._env_float("OCR_CONFIDENCE_THRESHOLD", 45.0, 0.0, 100.0), 55.0)
            self.assertEqual(config._env_int("MIN_IMAGES_PER_CLASS", 5, 1), 7)

    def test_root_entrypoint_survives_invalid_vercel_environment(self):
        env = os.environ.copy()
        env.update(
            {
                "VERCEL": "1",
                "MODEL_CONFIDENCE_THRESHOLD": "",
                "OCR_CONFIDENCE_THRESHOLD": "not-a-number",
                "MIN_IMAGES_PER_CLASS": "0",
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            env["TMP"] = temporary
            env["TEMP"] = temporary
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; "
                    f"sys.path.insert(0, {str(ROOT)!r}); "
                    "import app; from backend import config; from flask import Flask; "
                    "assert isinstance(app.app, Flask); "
                    "client = app.app.test_client(); "
                    "assert client.get('/').status_code == 200; "
                    "assert client.get('/api/status').status_code == 200; "
                    "assert config.MODEL_CONFIDENCE_THRESHOLD == 0.65; "
                    "assert config.OCR_CONFIDENCE_THRESHOLD == 45.0; "
                    "assert config.MIN_IMAGES_PER_CLASS == 5",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class ImageProcessingTests(unittest.TestCase):
    def test_real_fixture_decodes(self):
        image = decode_image(FIXTURE_BYTES)
        self.assertGreater(image.shape[0], 0)
        self.assertGreater(image.shape[1], 0)
        self.assertEqual(image.shape[2], 3)

    def test_empty_and_invalid_images_are_rejected(self):
        with self.assertRaises(ImageValidationError):
            decode_image(b"")
        with self.assertRaises(ImageValidationError):
            decode_image(b"not an image")

    def test_oversized_image_is_rejected_before_decoding(self):
        with self.assertRaises(ImageValidationError):
            decode_image(b"x" * (config.MAX_UPLOAD_BYTES + 1))

    def test_model_input_shape_and_range(self):
        image = np.full((128, 128, 3), 127, dtype=np.uint8)
        values = model_input(image)
        self.assertEqual(values.shape, (*config.IMAGE_SIZE, 3))
        self.assertEqual(values.dtype, np.float32)
        self.assertGreaterEqual(float(values.min()), -1.0)
        self.assertLessEqual(float(values.max()), 1.0)


class LabelVerificationTests(unittest.TestCase):
    def test_supported_date_formats(self):
        self.assertEqual(parse_date("2025-01-31"), date(2025, 1, 31))
        self.assertEqual(parse_date("31/01/2025"), date(2025, 1, 31))
        self.assertEqual(parse_date("31-Jan-2025"), date(2025, 1, 31))
        self.assertEqual(parse_date("January 2028"), date(2028, 1, 1))
        self.assertIsNone(parse_date("not a date"))

    def test_unavailable_ocr_never_passes(self):
        result = verify_label({"available": False, "issues": ["OCR unavailable"]}, {"medicine_name": "Test"})
        self.assertEqual(result["status"], "RECHECK REQUIRED")

    def test_missing_reference_requires_recheck(self):
        ocr = {"available": True, "confidence": 90, "issues": [], "fields": {}}
        result = verify_label(ocr, None)
        self.assertEqual(result["status"], "RECHECK REQUIRED")

    def test_all_matching_fields_pass(self):
        expected = {
            "medicine_name": "Test Medicine",
            "batch_number": "BATCH-001",
            "manufacturing_date": "2025-01-01",
            "expiry_date": "2028-01-01",
        }
        ocr = {
            "available": True,
            "confidence": 90,
            "issues": [],
            "fields": {
                "medicine_name": "Test Medicine",
                "batch_number": "batch-001",
                "manufacturing_date": "01/01/2025",
                "expiry_date": "01/01/2028",
            },
        }
        self.assertEqual(verify_label(ocr, expected)["status"], "PASS")

    def test_batch_mismatch_is_reported(self):
        expected = {
            "medicine_name": "Test Medicine",
            "batch_number": "BATCH-001",
            "manufacturing_date": "2025-01-01",
            "expiry_date": "2028-01-01",
        }
        ocr = {
            "available": True,
            "confidence": 90,
            "issues": [],
            "fields": {
                "medicine_name": "Test Medicine",
                "batch_number": "BATCH-999",
                "manufacturing_date": "2025-01-01",
                "expiry_date": "2028-01-01",
            },
        }
        result = verify_label(ocr, expected)
        self.assertEqual(result["status"], "LABEL MISMATCH")
        self.assertTrue(any("Batch" in issue for issue in result["issues"]))

    def test_low_ocr_confidence_requires_recheck(self):
        expected = {
            "medicine_name": "Test Medicine",
            "batch_number": "BATCH-001",
            "manufacturing_date": "2025-01-01",
            "expiry_date": "2028-01-01",
        }
        ocr = {
            "available": True,
            "confidence": 10,
            "issues": [],
            "fields": {
                "medicine_name": "Test Medicine",
                "batch_number": "BATCH-001",
                "manufacturing_date": "2025-01-01",
                "expiry_date": "2028-01-01",
            },
        }
        self.assertEqual(verify_label(ocr, expected)["status"], "RECHECK REQUIRED")


class CameraValidationTests(unittest.TestCase):
    def test_valid_local_camera_url(self):
        self.assertEqual(camera._validate_url(" http://192.168.1.50/ "), "http://192.168.1.50")

    def test_unsafe_or_invalid_urls_are_rejected(self):
        invalid = [
            "ftp://192.168.1.50",
            "http://user:pass@192.168.1.50",
            "http://192.168.1.50?token=secret",
            "http://192.168.1.50#fragment",
            "http://192.168.1.50:abc",
            "http://169.254.1.20",
            "http://0.0.0.0",
            "http://224.0.0.1",
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(camera.CameraError):
                camera._validate_url(value)

    def test_invalid_camera_paths_are_rejected(self):
        for value in ("capture", "/../capture", "/capture?x=1", "/capture#x"):
            with self.subTest(value=value), self.assertRaises(camera.CameraError):
                camera._validate_path(value, "/capture")

    def test_unconfigured_capture_and_stream_fail_cleanly(self):
        with patch.object(database, "get_setting", return_value=None):
            with self.assertRaises(camera.CameraError):
                camera.fetch_capture()
            with self.assertRaises(camera.CameraError):
                next(camera.stream_camera())


class InspectionDecisionTests(unittest.TestCase):
    def setUp(self):
        self.service = InspectionService()
        self.image = np.zeros((128, 128, 3), dtype=np.uint8)
        self.quality = {"issues": [], "acceptable": True}
        self.physical = PhysicalChecks(findings=[], metrics={})

    def run_decision(self, class_name, probabilities, label_status, threshold=None, findings=None):
        class FakeModel:
            def predict(self, _inputs, verbose=0):
                return np.asarray([probabilities], dtype=float)

        self.service._model = FakeModel()
        self.service._classes = ["good_package", "defective_package"] if class_name == "good_package" else [class_name, "other"]
        label_result = {"status": label_status, "issues": [] if label_status == "PASS" else ["Label verification failed"], "matched_fields": []}
        physical = PhysicalChecks(findings=findings or [], metrics={})
        with (
            patch.object(self.service, "_load_if_needed", return_value=True),
            patch.object(database, "get_setting", return_value=None),
            patch("backend.predict.assess_image_quality", return_value=self.quality),
            patch("backend.predict.opencv_physical_checks", return_value=physical),
            patch("backend.predict.extract_label", return_value={"available": True, "fields": {}}),
            patch("backend.predict.verify_label", return_value=label_result),
        ):
            return self.service.inspect(self.image, {"medicine_name": "Test"}, threshold)

    def test_verified_good_package(self):
        result = self.run_decision("good_package", [0.95, 0.05], "PASS")
        self.assertEqual(result["final_result"], "GOOD PACKAGE")

    def test_low_model_confidence_requires_recheck(self):
        result = self.run_decision("good_package", [0.70, 0.30], "PASS", threshold=0.90)
        self.assertEqual(result["final_result"], "RECHECK REQUIRED")

    def test_physical_and_label_defects_produce_multiple_defects(self):
        result = self.run_decision("defective_package", [0.95, 0.05], "LABEL MISMATCH")
        self.assertEqual(result["final_result"], "MULTIPLE DEFECTS")

    def test_unknown_class_semantics_require_recheck(self):
        result = self.run_decision("unclassified", [0.95, 0.05], "PASS")
        self.assertEqual(result["final_result"], "RECHECK REQUIRED")

    def test_strong_visual_cue_blocks_good_result(self):
        findings = [{"type": "possible_torn_packaging", "score": 0.9, "reason": "test cue"}]
        result = self.run_decision("good_package", [0.95, 0.05], "PASS", findings=findings)
        self.assertEqual(result["final_result"], "RECHECK REQUIRED")

    def test_zero_threshold_is_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            self.run_decision("good_package", [0.95, 0.05], "PASS", threshold=0.0)


class IsolatedAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        config.BASE_DIR = root
        config.RUNTIME_DIR = root
        config.FRONTEND_DIR = ROOT / "frontend"
        config.RESULT_DIR = root / "results"
        config.DB_PATH = config.RESULT_DIR / "test.sqlite3"
        config.UPLOAD_DIR = root / "uploads"
        config.INSPECTION_IMAGE_DIR = config.UPLOAD_DIR / "inspections"
        config.REPORT_DIR = root / "reports"
        config.MODEL_DIR = root / "models"
        config.MODEL_PATH = config.MODEL_DIR / "medicine_model.keras"
        config.CLASS_NAMES_PATH = config.MODEL_DIR / "class_names.json"
        config.MODEL_METADATA_PATH = config.MODEL_DIR / "model_metadata.json"
        from backend import app as app_module

        cls.app_module = app_module
        cls.application = app_module.create_app()
        cls.application.config.update(TESTING=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        database.initialize_database()
        with database.connection() as conn:
            for table in ("inspections", "uploads", "medicines", "settings"):
                conn.execute(f"DELETE FROM {table}")
        self.client = self.application.test_client()
        self.medicine_payload = {
            "medicine_name": "API Test Medicine",
            "batch_number": "API-BATCH-001",
            "manufacturing_date": "2025-01-01",
            "expiry_date": "2028-01-01",
            "notes": "Automated test",
        }

    def create_medicine(self):
        response = self.client.post("/api/medicines", json=self.medicine_payload)
        self.assertEqual(response.status_code, 201)
        return response.get_json()

    def upload_fixture(self):
        response = self.client.post(
            "/api/upload",
            data={"image": (io.BytesIO(TEST_IMAGE_BYTES), "test.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        return response.get_json()

    def test_status_and_frontend_are_available(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "running")
        self.assertFalse(data["model"]["available"])
        self.assertEqual(data["camera"]["laptop"]["method"], "browser_getUserMedia")

    def test_invalid_uploads_are_rejected(self):
        self.assertEqual(self.client.post("/api/upload").status_code, 400)
        response = self.client.post(
            "/api/upload",
            data={"image": (io.BytesIO(b"text"), "unsafe.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/upload",
            data={"image": (io.BytesIO(b"not an image"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_upload_uses_uuid_and_contained_path(self):
        upload = self.upload_fixture()
        self.assertRegex(upload["filename"], rf"^[0-9a-f]{{32}}\.jpg$")
        row = database.get_upload(upload["upload_id"])
        path = Path(row["stored_path"])
        if not path.is_absolute():
            path = config.BASE_DIR / path
        self.assertTrue(path.resolve().is_relative_to(config.UPLOAD_DIR.resolve()))
        with self.client.get(upload["image_url"]) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "image/jpeg")

    def test_tampered_upload_path_is_rejected(self):
        outside = Path(self.temporary.name) / "outside.jpg"
        outside.write_bytes(TEST_IMAGE_BYTES)
        database.save_upload("tampered", "outside.jpg", str(outside))
        response = self.client.get("/api/uploads/tampered")
        self.assertEqual(response.status_code, 400)

    def test_inspection_history_image_and_report(self):
        medicine = self.create_medicine()
        upload = self.upload_fixture()
        unavailable_ocr = {
            "available": False,
            "status": "UNAVAILABLE",
            "confidence": 0.0,
            "text": "",
            "fields": {},
            "issues": ["Tesseract OCR is unavailable for this test."],
        }
        with patch("backend.predict.extract_label", return_value=unavailable_ocr):
            response = self.client.post(
                "/api/inspect",
                data={"upload_id": upload["upload_id"], "medicine_id": medicine["id"]},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["final_result"], "RECHECK REQUIRED")
        self.assertFalse(result["prediction"]["model_available"])
        self.assertEqual(result["prediction"]["confidence"], 0.0)
        inspection_id = result["inspection_id"]

        history = self.client.get("/api/history").get_json()["items"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["final_result"], "RECHECK REQUIRED")
        detail = self.client.get(f"/api/history/{inspection_id}").get_json()
        self.assertNotIn("image_url", detail["details"])
        with self.client.get(result["image_url"]) as image_response:
            self.assertEqual(image_response.status_code, 200)

        report = self.client.get("/api/report").get_json()
        self.assertEqual(report["summary"]["total"], 1)
        self.assertEqual(report["summary"]["recheck"], 1)
        self.assertEqual(report["summary"]["good"], 0)
        self.assertFalse(report["training"]["available"])

    def test_invalid_confidence_threshold_returns_400(self):
        upload = self.upload_fixture()
        for value in ("0", "-1", "1.1", "nan", "not-a-number"):
            with self.subTest(value=value):
                response = self.client.post(
                    "/api/inspect",
                    data={"upload_id": upload["upload_id"], "confidence_threshold": value},
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 400)

    def test_medicine_crud_and_duplicate_protection(self):
        medicine = self.create_medicine()
        duplicate = self.client.post("/api/medicines", json=self.medicine_payload)
        self.assertEqual(duplicate.status_code, 409)
        update = self.client.put(f"/api/medicines/{medicine['id']}", json={"notes": "Updated"})
        self.assertEqual(update.status_code, 200)
        self.assertEqual(update.get_json()["notes"], "Updated")
        deleted = self.client.delete(f"/api/medicines/{medicine['id']}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.delete(f"/api/medicines/{medicine['id']}").status_code, 404)

    def test_settings_validation(self):
        response = self.client.put("/api/settings", json={"model_confidence_threshold": 0.8})
        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.get_json()["model_confidence_threshold"], 0.8)
        self.assertEqual(self.client.put("/api/settings", json={"model_confidence_threshold": 0}).status_code, 400)

    def test_camera_failure_and_invalid_url_do_not_break_api(self):
        with patch("backend.camera.requests.get") as request_get:
            response = self.client.post("/api/camera/connect", json={"base_url": "ftp://192.168.1.50"})
            self.assertEqual(response.status_code, 502)
            request_get.assert_not_called()
        self.assertEqual(self.client.get("/api/camera/capture").status_code, 502)
        self.assertEqual(self.client.get("/api/camera/feed").status_code, 502)
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)

    def test_scoa_report_is_included_and_downloadable(self):
        config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (config.REPORT_DIR / "dataset_report.json").write_text('{"valid_images": 1444}', encoding="utf-8")
        (config.REPORT_DIR / "scoa_dataset_report.json").write_text('{"image_files": 8532}', encoding="utf-8")
        (config.REPORT_DIR / "scoa_dataset_report.txt").write_text("SCOA report", encoding="utf-8")
        response = self.client.get("/api/dataset")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["report"]["additional_sources"]["scoa"]["image_files"], 8532)
        with self.client.get("/api/reports/scoa_dataset_report.txt") as download:
            self.assertEqual(download.status_code, 200)

    def test_report_paths_are_allowlisted(self):
        self.assertEqual(self.client.get("/api/reports/not-allowed.txt").status_code, 404)
        self.assertEqual(self.client.get("/api/reports/accuracy_report.txt").status_code, 404)

    def test_oversized_request_returns_413(self):
        response = self.client.post(
            "/api/upload",
            data={"image": (io.BytesIO(b"x" * (config.MAX_UPLOAD_BYTES + 1)), "large.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)


class ArchiveCacheTests(unittest.TestCase):
    def test_existing_nested_zip_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "sample.7z").write_bytes(b"archive")
            cache = root / "cache"
            existing_dir = cache / "scoa"
            existing_dir.mkdir(parents=True)
            existing = existing_dir / "SCOA.zip1"
            existing.write_bytes(b"cached archive")

            class FakeArchive:
                def __init__(self, *_args, **_kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def getnames(self):
                    return ["nested/SCOA.zip1"]

                def extract(self, *_args, **_kwargs):
                    raise AssertionError("Existing cache must not be extracted again")

            fake_module = SimpleNamespace(SevenZipFile=FakeArchive)
            from backend.prepare_dataset import prepare_nested_archives

            with patch.dict(sys.modules, {"py7zr": fake_module}), patch.object(config, "DATA_CACHE_DIR", cache):
                files = prepare_nested_archives(dataset)
            self.assertEqual(files, [existing])

    def test_unsafe_archive_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "sample.7z").write_bytes(b"archive")

            class FakeArchive:
                def __init__(self, *_args, **_kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def getnames(self):
                    return ["../escape.zip"]

            fake_module = SimpleNamespace(SevenZipFile=FakeArchive)
            from backend.prepare_dataset import prepare_nested_archives

            with patch.dict(sys.modules, {"py7zr": fake_module}), patch.object(config, "DATA_CACHE_DIR", root / "cache"):
                with self.assertRaises(ValueError):
                    prepare_nested_archives(dataset)


if __name__ == "__main__":
    unittest.main(verbosity=2)
