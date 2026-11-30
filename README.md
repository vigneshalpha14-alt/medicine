# AI-Based Smart Medicine Packaging Inspection and Defect Detection System

A beginner-friendly Flask web application for medicine package image capture, OpenCV visual checks, OCR label comparison, inspection history, and future MobileNetV2 defect classification.

**Current website:** <http://localhost:5000>

> The supplied datasets do not contain image-level packaging-defect classes. Training was attempted once and correctly blocked. No model, accuracy, confusion matrix, or prediction has been fabricated. Inspections currently return `RECHECK REQUIRED` unless all required evidence becomes available.

## 1. What is implemented

- Ten-section responsive dashboard: Home, Live Camera, Image Upload, Medicine Inspection, Defect Results, OCR Verification, Training Accuracy, Inspection History, Reports, and Settings.
- Laptop webcam through browser `getUserMedia`; camera permission is always requested by the browser.
- ESP32-CAM capture and MJPEG proxy with configurable URL and paths.
- Safe JPG/JPEG/PNG/BMP uploads with a 12 MB limit, UUID storage names, image decoding, and path-containment checks.
- SQLite storage for medicine references, uploads, inspections, and settings.
- OpenCV image-quality measurements and visual cues. These cues do not prove or locate defects.
- Tesseract OCR extraction and comparison against a selected medicine reference.
- Final statuses: `GOOD PACKAGE`, `PHYSICAL DEFECT`, `LABEL MISMATCH`, `MULTIPLE DEFECTS`, and `RECHECK REQUIRED`.
- Duplicate-aware dataset analysis and a MobileNetV2 transfer-learning pipeline for future genuinely labeled data.
- Automated tests covering image validation, upload safety, CRUD, inspection decisions, camera failures, OCR verification, archive safety, and API behavior.

## 2. Project structure

```text
medicine/
├── Dataset/                    Original datasets; never modified by the application
├── backend/
│   ├── app.py                  Flask application and API
│   ├── camera.py               ESP32-CAM validation, capture, and MJPEG proxy
│   ├── config.py               Paths, limits, thresholds, and image size
│   ├── database.py             SQLite schema and queries
│   ├── dataset.py              Dataset discovery, annotations, duplicates, and splits
│   ├── image_processing.py     Decoding, enhancement, quality, and OpenCV checks
│   ├── label_detection.py      OCR, field extraction, dates, and reference matching
│   ├── predict.py              Model inference and combined final decision
│   ├── prepare_dataset.py      Safe nested-archive cache extraction and reuse
│   └── train_model.py          MobileNetV2 training and real evaluation
├── frontend/                   Dashboard HTML, CSS, and JavaScript
├── esp32_cam_example/          Arduino firmware example with placeholder credentials
├── models/                     Trained model files appear here only after valid training
├── reports/                    Dataset, training, and test evidence
├── results/                    SQLite database
├── tests/                      Automated tests and a real dataset image fixture
├── uploads/                    UUID-stored upload and inspection images
├── data_cache/                 Generated nested-archive cache; not original data
├── pyproject.toml              Vercel Flask entrypoint
├── vercel.json                 Vercel function configuration
├── requirements.txt            Runtime dependencies
└── requirements-training.txt  Runtime plus dataset analysis and training dependencies
```

## 3. Windows and VS Code setup

### 3.1 Install prerequisites

1. Install **Python 3.11 64-bit** from the official Python website.
2. During installation, select **Add Python to PATH**.
3. Install **Visual Studio Code** and its Python extension.
4. Optional: install **Tesseract OCR** if you need label verification. See section 8.

### 3.2 Open the project and create an environment

Open `C:\Users\ASUS\Documents\medicine` in VS Code, then open a PowerShell terminal in that folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-training.txt
```

If PowerShell blocks script activation, use the Command Prompt terminal instead:

```bat
.venv\Scripts\activate
python -m pip install -r requirements-training.txt
```

TensorFlow is a large dependency and is listed only in `requirements-training.txt`. The web server can still start without a trained model; TensorFlow is imported only when an actual model file is loaded. Vercel installs the smaller runtime-only `requirements.txt`.

### 3.3 Start the website

```powershell
python backend/app.py
```

Open:

```text
http://localhost:5000
```

Stop the server with `Ctrl+C`.

This workspace currently uses a portable Python runtime because the system Python command was unavailable:

```powershell
C:\Users\ASUS\.qoder\tmp\medicine-python\runtime\python.exe backend/app.py
```

The server binds only to `127.0.0.1:5000`. It does not expose the dashboard to the internet.

## 4. Dataset findings and limitations

The original `Dataset` folder was inspected without deletion, overwriting, renaming, or relabeling.

| Source | Images | Available annotations | Classification limitation |
|---|---:|---|---|
| MedPackID | 1,444 | 1,444 YOLO files and 1,444 VOC XML files | Object classes only: 899 `kemasan` and 641 `pil` instances |
| SCOA blister dataset | 8,532 JPEGs | README, license, and manifest; no defect labels | No image-level defect classes, bounding boxes, or split manifests |
| **Total** | **9,976** | Object annotations only for MedPackID | **Not suitable for supervised defect classification** |

MedPackID analysis found 0 corrupted images, 2 exact-duplicate groups, 83 near-duplicate groups including exact matches, and 333 duplicate images. Duplicate analysis was performed on MedPackID; it is not a cross-dataset duplicate claim.

The object classes mean “packaging” and “pill.” They do **not** mean “good package” and “defective package.” Converting them into defect classes would invent labels.

SCOA documentation explicitly states that bounding boxes, split manifests, labels, checkpoints, and experimental records are not included.

Evidence is available in:

- `reports/original_dataset_inventory.json`
- `reports/dataset_report.json`
- `reports/dataset_report.txt`
- `reports/scoa_dataset_report.txt`
- `reports/scoa_dataset_report.json`
- `reports/training_report.txt`

The nested SCOA ZIP is cached under `data_cache/`. This is generated cache, not a replacement for the original dataset. The preparation script now reuses an existing cached ZIP instead of extracting another copy.

## 5. Training with future real labels

Do not rerun training on the unchanged datasets; the existing report already documents the blocker.

When you obtain genuinely labeled images, use actual class folders, for example:

```text
Dataset/
├── good_package/
│   ├── image001.jpg
│   └── ...
└── damaged_package/
    ├── image101.jpg
    └── ...
```

Requirements for honest classification:

- At least two real image-level classes.
- At least five valid images per class.
- Labels that describe the image-level target, not merely “pill” or “packaging.”
- Duplicate and near-duplicate images grouped so they cannot cross training, validation, and test splits.

Run:

```powershell
python backend/train_model.py --epochs 20 --batch-size 16
```

The pipeline uses:

- OpenCV preprocessing and 224×224 MobileNetV2 inputs.
- ImageNet transfer learning with a frozen base model.
- Data augmentation, dropout, early stopping, and best-checkpoint saving.
- A duplicate-aware 70% training / 15% validation / 15% test split.
- Real test accuracy, weighted precision, recall, F1, confusion matrix, and classification report.

Only after successful training will these files be created:

- `models/medicine_model.keras`
- `models/class_names.json`
- `models/model_metadata.json`
- `reports/accuracy_report.json`
- `reports/accuracy_report.txt`
- `reports/training_history.json`
- `reports/accuracy_loss.png`
- `reports/confusion_matrix.png`

A classification model predicts a class for the whole image. It does not draw defect bounding boxes. MedPackID object annotations would require a separate object-detection training pipeline and model.

## 6. Inspection workflow

1. Open **Settings** and add the expected medicine name, batch number, manufacturing date, and expiry date.
2. Open **Live Camera**, **Image Upload**, or use the ESP32-CAM controls.
3. Select an image.
4. Open **Medicine Inspection** and select the expected medicine reference.
5. Set the minimum model confidence if needed.
6. Select **Run inspection**.
7. Review **Defect Results**, **OCR Verification**, and the decision reasons.
8. Open **Inspection History** to view stored evidence or **Reports** for summary counts.

A `GOOD PACKAGE` result requires all of the following:

- A valid trained model.
- A recognized good/defect class with confidence above the threshold.
- Acceptable image quality.
- No strong OpenCV cue requiring recheck.
- Available OCR.
- A selected medicine reference.
- Successful verification of all four required label fields.

Missing evidence, low confidence, unreadable OCR, unknown class semantics, or an unavailable model produces `RECHECK REQUIRED`, never a false good result.

## 7. Cameras

### 7.1 Laptop webcam

- Open the dashboard through `http://localhost:5000`.
- Select **Live Camera → Start camera**.
- The browser asks for permission. The application does not bypass this prompt.
- The live preview remains in the browser. Only a frame you capture is sent to the backend.
- If permission is denied or no camera is available, image upload remains usable.

### 7.2 ESP32-CAM wiring

For a common AI-Thinker ESP32-CAM with a USB programming adapter:

| ESP32-CAM / adapter | USB-TTL connection |
|---|---|
| 5V | 5V |
| GND | GND |
| U0R / RX | USB-TTL TX |
| U0T / TX | USB-TTL RX |
| GPIO0 | GND only while uploading firmware |

Disconnect GPIO0 from GND after uploading, then reset the board. Never apply 5V to a GPIO pin. Check your specific board voltage requirements before wiring.

### 7.3 ESP32-CAM firmware

1. Install the Arduino IDE and the **esp32** board package.
2. Select the correct ESP32 board and serial port.
3. Open `esp32_cam_example/esp32_cam_example.ino`.
4. Replace `YOUR_WIFI_SSID` and `YOUR_WIFI_PASSWORD` with your own local network values.
5. Upload the sketch while GPIO0 is connected to GND.
6. Disconnect GPIO0, reset the board, and open the Serial Monitor at **115200 baud**.
7. Read the DHCP-assigned camera IP from the Serial Monitor.
8. In the dashboard, enter `http://<ESP32_IP>` and keep `/capture` and `/stream` as the paths.

The example provides:

- `GET /capture` — one JPEG image.
- `GET /stream` — an MJPEG `multipart/x-mixed-replace` stream.
- `GET /` — plain-text connection details.

No IP address or Wi-Fi credential is hardcoded in the Flask application.

## 8. OCR and Tesseract

OCR is optional for server startup but required for label verification.

1. Install Tesseract OCR for Windows and include the English language data.
2. Add its installation directory to `PATH`, or set `TESSERACT_CMD`.
3. Restart the Flask server.
4. The dashboard should show `OCR: ready`.

Example PowerShell configuration:

```powershell
$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
python backend/app.py
```

OCR extracts medicine name, batch number, manufacturing date, and expiry date. The backend compares them with the selected SQLite reference. OCR alone does not prove that a medicine label is correct.

## 9. Tests

Run the automated suite:

```powershell
python -m unittest discover -s tests -v
```

The current result is **34 tests passed**. The suite uses temporary database and upload directories and does not alter the original dataset or the live SQLite database.

Browser verification also completed the real-image upload and inspection flow:

- Upload API: HTTP 201.
- Inspection API: HTTP 200 with `RECHECK REQUIRED`.
- History and report counts updated.
- Inspection detail image loaded.
- All ten dashboard sections rendered.
- Mobile navigation worked.
- No browser console errors were observed.

See `reports/test_report.txt` for the recorded test summary.

## 10. Safety and intended use

- Uploaded files are checked by extension and decoded before storage.
- User filenames are not used as server paths.
- Stored upload and inspection paths are constrained to their allowed directories.
- Report downloads use an allowlist.
- Database queries use parameter binding.
- Camera URLs reject credentials, query strings, fragments, invalid ports, and unsafe literal IP types.
- Camera responses are size-bounded.
- OCR output is rendered as text, not executable HTML.
- The application is decision support, not a substitute for regulated pharmaceutical quality control.

## 11. Troubleshooting

**`python` is not recognized**

Install Python 3.11 and add it to PATH, or use the portable runtime command in section 3.3.

**Port 5000 is already in use**

Stop the previous Flask process or change the port in `backend/app.py` and restart.

**Model: unavailable**

This is expected with the supplied datasets. Do not invent labels or accuracy values.

**OCR: unavailable**

Install Tesseract, configure `TESSERACT_CMD`, and restart the server.

**ESP32-CAM connection fails**

Confirm the board and computer are on the same network, use the IP printed by the Serial Monitor, and verify `/capture` returns a JPEG. Laptop webcam and upload remain available.

**Inspection always says RECHECK REQUIRED**

Check model availability, image quality, OCR availability, selected reference, extracted fields, confidence, and the listed decision reasons.

## 12. Vercel deployment

The Vercel Flask entrypoint is configured as `app:app` in `pyproject.toml`; the root `app.py` loads `backend.app:app`. Deploy from the repository root and keep the default Flask preset. `.python-version` pins Vercel to Python 3.12.

Vercel Functions have a read-only application filesystem apart from `/tmp`. The app detects a read-only project directory and falls back to `/tmp/medicine` even when Vercel system environment variables are disabled. Empty, malformed, non-finite, or out-of-range `MODEL_CONFIDENCE_THRESHOLD`, `OCR_CONFIDENCE_THRESHOLD`, and `MIN_IMAGES_PER_CLASS` values also fall back to safe defaults instead of crashing during cold start. On Vercel, the SQLite database and uploaded images are therefore temporary and are not durable across function instances or cold starts. The original local folders are still used when running on localhost.

Vercel installs only `requirements.txt`, which contains runtime packages. Install `requirements-training.txt` locally when dataset analysis or TensorFlow training is required.

Cloud deployment limitations:

- Tesseract is not installed by default, so OCR label verification may remain unavailable.
- A trained model is not deployed because `models/` is ignored; inspection remains `RECHECK REQUIRED` without a genuine trained model.
- Vercel cannot reach an ESP32-CAM on a private local network. Browser webcam capture and image upload remain the usable remote inputs.
- For durable history, uploaded files, OCR, and model inference, use a persistent host with SQLite/file storage or migrate to managed database and object storage.
#   m e d i c i n e  
 #   m e d i c i n e  
 