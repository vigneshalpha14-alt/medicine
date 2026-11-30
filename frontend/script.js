const $ = (id) => document.getElementById(id);
const state = {
  blob: null,
  imageUrl: null,
  source: "No image",
  stream: null,
  result: null,
  medicines: [],
  status: null,
};

const pageTitles = {
  home: "Home Dashboard",
  camera: "Live Camera",
  upload: "Image Upload",
  inspection: "Medicine Inspection",
  results: "Defect Detection Results",
  ocr: "OCR Label Verification",
  training: "Training Accuracy",
  history: "Inspection History",
  reports: "Reports",
  settings: "Settings",
};

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("Content-Type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    throw new Error((data && data.error) || `Request failed with HTTP ${response.status}.`);
  }
  return data;
}

function toast(message, type = "") {
  const element = $("toast");
  element.textContent = message;
  element.className = `toast ${type}`.trim();
  element.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { element.hidden = true; }, 4500);
}

function clear(element) {
  while (element.firstChild) element.removeChild(element.firstChild);
}

function make(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function setBadge(id, text, type = "neutral") {
  const element = $(id);
  element.textContent = text;
  element.className = `badge ${type}`;
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatPercent(value) {
  return value === null || value === undefined || value === "" ? "—" : `${(Number(value) * 100).toFixed(1)}%`;
}

function statusType(result) {
  if (result === "GOOD PACKAGE") return "good";
  if (["PHYSICAL DEFECT", "LABEL MISMATCH", "MULTIPLE DEFECTS"].includes(result)) return "defect";
  return "recheck";
}

function showSection(id) {
  if (!pageTitles[id]) id = "home";
  document.querySelectorAll(".page").forEach((page) => page.classList.toggle("active", page.id === id));
  document.querySelectorAll(".nav-item").forEach((button) => button.classList.toggle("active", button.dataset.section === id));
  $("pageTitle").textContent = pageTitles[id];
  $("sidebar").classList.remove("open");
  history.replaceState(null, "", `#${id}`);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-section]").forEach((button) => {
  button.addEventListener("click", () => showSection(button.dataset.section));
});
document.querySelectorAll("[data-go]").forEach((button) => {
  button.addEventListener("click", () => showSection(button.dataset.go));
});
window.addEventListener("hashchange", () => showSection(location.hash.slice(1) || "home"));
$("menuButton").addEventListener("click", () => $("sidebar").classList.toggle("open"));

async function refreshStatus() {
  try {
    const status = await api("/api/status");
    state.status = status;
    const modelAvailable = status.model.available;
    setBadge("modelBadge", modelAvailable ? "Model: ready" : "Model: unavailable", modelAvailable ? "good" : "recheck");
    setBadge("ocrBadge", status.ocr.available ? "OCR: ready" : "OCR: unavailable", status.ocr.available ? "good" : "recheck");
    $("readinessModel").textContent = modelAvailable ? `${status.model.classes.length} classes loaded` : "Not trained";
    $("readinessOcr").textContent = status.ocr.available ? `Available (${status.ocr.version})` : "Tesseract not available";
    $("serverDot").className = "dot online";
    $("serverLabel").textContent = "Backend online";
    const esp32 = status.camera.esp32;
    $("readinessCamera").textContent = esp32.connected ? "Connected" : esp32.configured ? "Configured, not confirmed" : "Not configured";
    setBadge("esp32Badge", esp32.connected ? "Connected" : "Not connected", esp32.connected ? "good" : "neutral");
    if (esp32.base_url && !$("esp32Url").value) {
      $("esp32Url").value = esp32.base_url;
      $("esp32CapturePath").value = esp32.capture_path || "/capture";
      $("esp32StreamPath").value = esp32.stream_path || "/stream";
    }
    renderDataset(status.dataset);
    const settings = await api("/api/settings");
    $("settingsThreshold").value = settings.model_confidence_threshold;
    $("confidenceInput").value = settings.model_confidence_threshold;
    $("confidenceThresholdLabel").textContent = `Threshold ${(Number(settings.model_confidence_threshold) * 100).toFixed(0)}%`;
  } catch (error) {
    $("serverDot").className = "dot offline";
    $("serverLabel").textContent = "Backend offline";
    setBadge("modelBadge", "Model: unknown", "neutral");
    setBadge("ocrBadge", "OCR: unknown", "neutral");
    toast(error.message, "error");
  }
}

function renderDataset(dataset) {
  const container = $("datasetSummary");
  clear(container);
  if (!dataset.available) {
    container.append(make("p", "muted", dataset.message || "Dataset report unavailable."));
    $("readinessNotice").textContent = "Run the training script to analyze the existing Dataset. No accuracy is shown until real training completes.";
    return;
  }
  const report = dataset.report;
  const rows = [
    ["MedPackID valid images", report.valid_images ?? "—"],
    ["SCOA JPEGs", report.additional_sources?.scoa?.image_files ?? "—"],
    ["Labeled classification images", report.labeled_images ?? "—"],
    ["Image-level classes", report.class_count ?? 0],
    ["Corrupted images", report.corrupted_images ?? "—"],
    ["Exact duplicate groups", report.duplicates?.exact_duplicate_groups ?? "—"],
    ["Near-duplicate groups", report.duplicates?.near_duplicate_groups_including_exact ?? "—"],
    ["Split status", report.split_status ?? "—"],
  ];
  for (const [label, value] of rows) {
    const row = make("div", "readiness-row");
    row.append(make("span", "", label), make("strong", "", String(value)));
    container.append(row);
  }
  const classNames = Object.keys(report.class_counts || {});
  if (classNames.length) {
    const row = make("div", "readiness-row");
    row.append(make("span", "", "Classes"), make("strong", "", classNames.map((name) => `${name}: ${report.class_counts[name]}`).join(", ")));
    container.append(row);
  } else {
    const row = make("div", "readiness-row");
    row.append(make("span", "", "Classes"), make("strong", "", "No labeled defect classes"));
    container.append(row);
  }
  $("readinessNotice").textContent = report.recommendation || "Dataset analysis completed.";
}

async function loadMedicines() {
  const data = await api("/api/medicines");
  state.medicines = data.items;
  const select = $("medicineSelect");
  const selected = select.value;
  clear(select);
  const placeholder = make("option", "", "Select a reference");
  placeholder.value = "";
  select.append(placeholder);
  for (const medicine of state.medicines) {
    const option = make("option", "", `${medicine.medicine_name} — ${medicine.batch_number}`);
    option.value = medicine.id;
    select.append(option);
  }
  if (state.medicines.some((medicine) => String(medicine.id) === selected)) select.value = selected;
  $("readinessReferences").textContent = `${state.medicines.length} configured`;
  $("medicineCountBadge").textContent = `${state.medicines.length} record${state.medicines.length === 1 ? "" : "s"}`;
  renderMedicines();
}

function renderMedicines() {
  const body = $("medicineBody");
  clear(body);
  if (!state.medicines.length) {
    const row = make("tr");
    const cell = make("td", "muted", "No expected medicine references configured.");
    cell.colSpan = 6;
    row.append(cell);
    body.append(row);
    return;
  }
  for (const medicine of state.medicines) {
    const row = make("tr");
    for (const value of [medicine.medicine_name, medicine.batch_number, medicine.manufacturing_date, medicine.expiry_date, medicine.notes || "—"]) {
      row.append(make("td", "", value));
    }
    const actions = make("td");
    const edit = make("button", "table-action", "Edit");
    edit.addEventListener("click", () => editMedicine(medicine));
    const remove = make("button", "table-action", "Delete");
    remove.addEventListener("click", () => deleteMedicine(medicine));
    actions.append(edit, remove);
    row.append(actions);
    body.append(row);
  }
}

function editMedicine(medicine) {
  $("medicineId").value = medicine.id;
  $("medicineName").value = medicine.medicine_name;
  $("medicineBatch").value = medicine.batch_number;
  $("medicineManufacturing").value = medicine.manufacturing_date;
  $("medicineExpiry").value = medicine.expiry_date;
  $("medicineNotes").value = medicine.notes || "";
  showSection("settings");
  $("medicineName").focus();
}

async function deleteMedicine(medicine) {
  if (!confirm(`Delete the reference for ${medicine.medicine_name}, batch ${medicine.batch_number}?`)) return;
  try {
    await api(`/api/medicines/${medicine.id}`, { method: "DELETE" });
    toast("Medicine reference deleted.", "success");
    await loadMedicines();
  } catch (error) {
    toast(error.message, "error");
  }
}

function resetMedicineForm() {
  $("medicineForm").reset();
  $("medicineId").value = "";
}

$("medicineForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = $("medicineId").value;
  const payload = {
    medicine_name: $("medicineName").value.trim(),
    batch_number: $("medicineBatch").value.trim(),
    manufacturing_date: $("medicineManufacturing").value,
    expiry_date: $("medicineExpiry").value,
    notes: $("medicineNotes").value.trim(),
  };
  try {
    await api(id ? `/api/medicines/${id}` : "/api/medicines", {
      method: id ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    resetMedicineForm();
    toast("Medicine reference saved.", "success");
    await loadMedicines();
  } catch (error) {
    toast(error.message, "error");
  }
});
$("resetMedicineForm").addEventListener("click", resetMedicineForm);

$("settingsForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await api("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_confidence_threshold: Number($("settingsThreshold").value) }),
    });
    $("confidenceInput").value = $("settingsThreshold").value;
    toast("Inspection threshold saved.", "success");
  } catch (error) {
    toast(error.message, "error");
  }
});

function clearInspectionResult() {
  state.result = null;
  $("finalResultCard").className = "final-result pending";
  $("finalResult").textContent = "NO INSPECTION";
  $("finalReason").textContent = "Select an image and run an inspection.";
  for (const id of ["predictedClass", "predictionConfidence", "physicalStatus", "qualityStatus", "sharpnessLabel", "ocrMedicineName", "ocrBatch", "ocrManufacturing", "ocrExpiry", "ocrConfidence", "labelVerificationStatus"]) $(id).textContent = "—";
  $("ocrRawText").textContent = "No text extracted.";
  $("ocrStatusBadge").textContent = "No result";
  $("ocrStatusBadge").className = "badge neutral";
  $("probabilityList").replaceChildren(make("p", "muted", "No prediction available."));
  $("physicalMetrics").replaceChildren(make("p", "muted", "No image processed."));
  $("physicalFindings").replaceChildren();
  $("reasonList").replaceChildren(make("li", "muted", "No inspection result yet."));
  $("ocrIssues").replaceChildren(make("li", "muted", "No OCR result yet."));
}

function setCurrentImage(blob, source, filename = "capture.jpg") {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.blob = blob;
  state.source = source;
  state.imageUrl = URL.createObjectURL(blob);
  state.filename = filename;
  $("inspectionImage").src = state.imageUrl;
  $("inspectionImage").hidden = false;
  $("inspectionPlaceholder").hidden = true;
  $("imageSourceBadge").textContent = source;
  $("inspectButton").disabled = false;
  clearInspectionResult();
  if (source === "Image upload") {
    $("uploadImage").src = state.imageUrl;
    $("uploadPreview").hidden = false;
    $("uploadFileName").textContent = filename;
    $("uploadFileSize").textContent = `${(blob.size / 1024).toFixed(1)} KB`;
  } else if (source.includes("camera") || source.includes("ESP32")) {
    $("cameraCapturedImage").src = state.imageUrl;
    $("cameraCapturedImage").hidden = false;
    $("cameraCapturedPlaceholder").hidden = true;
  }
}

async function handleFile(file) {
  if (!file) return;
  if (!/\.(jpe?g|png|bmp)$/i.test(file.name)) {
    toast("Choose a JPG, JPEG, PNG, or BMP image.", "error");
    return;
  }
  if (file.size > 12 * 1024 * 1024) {
    toast("The image exceeds the 12 MB limit.", "error");
    return;
  }
  setCurrentImage(file, "Image upload", file.name);
  try {
    const form = new FormData();
    form.append("image", file);
    await api("/api/upload", { method: "POST", body: form });
  } catch (error) {
    toast(`Preview loaded, but upload failed: ${error.message}`, "error");
  }
}

$("chooseImage").addEventListener("click", () => $("imageInput").click());
$("replaceImage").addEventListener("click", () => $("imageInput").click());
$("imageInput").addEventListener("change", () => handleFile($("imageInput").files[0]));
$("dropZone").addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    $("imageInput").click();
  }
});
["dragenter", "dragover"].forEach((name) => $("dropZone").addEventListener(name, (event) => {
  event.preventDefault();
  $("dropZone").classList.add("dragging");
}));
["dragleave", "drop"].forEach((name) => $("dropZone").addEventListener(name, (event) => {
  event.preventDefault();
  $("dropZone").classList.remove("dragging");
}));
$("dropZone").addEventListener("drop", (event) => handleFile(event.dataTransfer.files[0]));

$("startWebcam").addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("This browser does not support webcam access. Use image upload instead.", "error");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    $("webcamVideo").srcObject = state.stream;
    await $("webcamVideo").play();
    $("webcamPlaceholder").hidden = true;
    $("startWebcam").disabled = true;
    $("stopWebcam").disabled = false;
    $("captureWebcam").disabled = false;
  } catch (error) {
    toast(`Camera permission or connection failed: ${error.message}`, "error");
  }
});

function stopWebcam() {
  if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
  state.stream = null;
  $("webcamVideo").srcObject = null;
  $("webcamPlaceholder").hidden = false;
  $("startWebcam").disabled = false;
  $("stopWebcam").disabled = true;
  $("captureWebcam").disabled = true;
}
$("stopWebcam").addEventListener("click", stopWebcam);

$("captureWebcam").addEventListener("click", () => {
  const video = $("webcamVideo");
  if (!video.videoWidth || !video.videoHeight) {
    toast("The webcam has not produced a frame yet.", "error");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (blob) setCurrentImage(blob, "Laptop webcam", `webcam-${Date.now()}.jpg`);
  }, "image/jpeg", 0.92);
});

function showEsp32Feed() {
  const feed = $("esp32Feed");
  feed.hidden = false;
  $("esp32Placeholder").hidden = true;
  feed.src = `/api/camera/feed?ts=${Date.now()}`;
}
$("esp32Feed").addEventListener("error", () => {
  $("esp32Feed").hidden = true;
  $("esp32Placeholder").hidden = false;
  $("esp32Message").textContent = "The ESP32-CAM stream could not be loaded. Capture may still work; check the stream path and camera connection.";
});

$("esp32Form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const result = await api("/api/camera/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_url: $("esp32Url").value.trim(),
        capture_path: $("esp32CapturePath").value.trim(),
        stream_path: $("esp32StreamPath").value.trim(),
      }),
    });
    $("esp32Message").textContent = result.message;
    setBadge("esp32Badge", "Connected", "good");
    showEsp32Feed();
    await refreshStatus();
  } catch (error) {
    $("esp32Message").textContent = error.message;
    toast(error.message, "error");
  }
});

$("disconnectEsp32").addEventListener("click", async () => {
  try {
    await api("/api/camera/disconnect", { method: "POST" });
    $("esp32Feed").hidden = true;
    $("esp32Feed").removeAttribute("src");
    $("esp32Placeholder").hidden = false;
    $("esp32Message").textContent = "ESP32-CAM disconnected.";
    await refreshStatus();
  } catch (error) {
    toast(error.message, "error");
  }
});
$("refreshEsp32Feed").addEventListener("click", showEsp32Feed);

$("captureEsp32").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/camera/capture");
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error || "Camera capture failed.");
    }
    const blob = await response.blob();
    setCurrentImage(blob, "ESP32-CAM", `esp32-${Date.now()}.jpg`);
    await inspectCurrent();
  } catch (error) {
    toast(error.message, "error");
  }
});

async function inspectCurrent() {
  if (!state.blob) {
    toast("Upload or capture an image first.", "error");
    return;
  }
  const medicineId = $("medicineSelect").value;
  if (!medicineId) {
    toast("Select an expected medicine reference before inspection.", "error");
    showSection("inspection");
    return;
  }
  const form = new FormData();
  form.append("image", state.blob, state.filename || "inspection.jpg");
  form.append("medicine_id", medicineId);
  form.append("confidence_threshold", $("confidenceInput").value);
  $("inspectButton").disabled = true;
  $("inspectButton").textContent = "Inspecting…";
  try {
    const result = await api("/api/inspect", { method: "POST", body: form });
    state.result = result;
    renderResult(result);
    await Promise.all([loadHistory(), loadReport()]);
    toast(`Inspection #${result.inspection_id}: ${result.final_result}`, statusType(result.final_result) === "good" ? "success" : "");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    $("inspectButton").disabled = false;
    $("inspectButton").textContent = "Run inspection";
  }
}

$("inspectForm").addEventListener("submit", (event) => {
  event.preventDefault();
  inspectCurrent();
});

function renderResult(result) {
  const type = statusType(result.final_result);
  $("finalResultCard").className = `final-result ${type}`;
  $("finalResult").textContent = result.final_result;
  $("finalReason").textContent = (result.reasons || []).slice(0, 2).join(" ") || "Inspection completed.";
  $("predictedClass").textContent = result.prediction.predicted_class;
  $("predictionConfidence").textContent = formatPercent(result.prediction.confidence);
  $("confidenceThresholdLabel").textContent = `Threshold ${(Number(result.prediction.threshold) * 100).toFixed(0)}%`;
  $("physicalStatus").textContent = result.physical_status;
  $("qualityStatus").textContent = result.quality.acceptable ? "Acceptable" : "Recheck";
  $("sharpnessLabel").textContent = `Sharpness ${result.quality.sharpness}`;

  const probabilities = $("probabilityList");
  clear(probabilities);
  const entries = Object.entries(result.prediction.probabilities || {});
  if (!entries.length) probabilities.append(make("p", "muted", "No model probabilities are available."));
  for (const [name, value] of entries.sort((left, right) => right[1] - left[1])) {
    const row = make("div", "probability-row");
    const label = make("div", "probability-label");
    label.append(make("span", "", name), make("strong", "", formatPercent(value)));
    const track = make("div", "probability-track");
    const fill = make("div", "probability-fill");
    fill.style.width = `${Math.max(0, Math.min(100, Number(value) * 100))}%`;
    track.append(fill);
    row.append(label, track);
    probabilities.append(row);
  }

  const metrics = $("physicalMetrics");
  clear(metrics);
  const metricNames = {
    edge_density: "Edge density",
    irregular_contours: "Irregular contours",
    dark_region_ratio: "Dark region ratio",
    seal_edge_continuity: "Seal continuity",
  };
  for (const [key, label] of Object.entries(metricNames)) {
    const metric = make("div", "metric");
    metric.append(make("span", "", label), make("strong", "", String(result.physical_checks.metrics[key] ?? "—")));
    metrics.append(metric);
  }
  const findings = $("physicalFindings");
  clear(findings);
  for (const finding of result.physical_checks.findings || []) {
    findings.append(make("div", "finding", `${finding.type.replaceAll("_", " ")} — ${finding.reason}`));
  }

  const reasons = $("reasonList");
  clear(reasons);
  if (!(result.reasons || []).length) reasons.append(make("li", "", "No decision issues were reported."));
  for (const reason of result.reasons || []) reasons.append(make("li", "", reason));

  const fields = result.ocr.fields || {};
  $("ocrMedicineName").textContent = fields.medicine_name || "—";
  $("ocrBatch").textContent = fields.batch_number || "—";
  $("ocrManufacturing").textContent = fields.manufacturing_date || "—";
  $("ocrExpiry").textContent = fields.expiry_date || "—";
  $("ocrConfidence").textContent = result.ocr.available ? `${result.ocr.confidence}%` : "Unavailable";
  $("ocrRawText").textContent = result.ocr.text || "No readable text extracted.";
  $("ocrStatusBadge").textContent = result.ocr.status;
  $("ocrStatusBadge").className = `badge ${result.ocr.status === "TEXT EXTRACTED" ? "good" : "recheck"}`;
  $("labelVerificationStatus").textContent = result.label_verification.status;
  const issues = $("ocrIssues");
  clear(issues);
  const issueValues = result.label_verification.issues || [];
  if (!issueValues.length) issues.append(make("li", "", "All required fields matched the reference."));
  for (const issue of issueValues) issues.append(make("li", "", issue));
}

async function loadHistory() {
  try {
    const data = await api("/api/history?limit=100");
    renderHistory(data.items);
  } catch (error) {
    toast(error.message, "error");
  }
}

function renderHistory(items) {
  const recent = $("recentList");
  clear(recent);
  if (!items.length) recent.append(make("p", "muted", "No inspections recorded yet."));
  for (const item of items.slice(0, 5)) {
    const row = make("div", "recent-item");
    row.append(make("strong", "", item.medicine_name || item.predicted_defect), make("span", `badge ${statusType(item.final_result)}`, item.final_result));
    row.append(make("small", "", `#${item.id} · ${formatDate(item.created_at)}`), make("small", "", formatPercent(item.confidence)));
    recent.append(row);
  }
  const body = $("historyBody");
  clear(body);
  if (!items.length) {
    const row = make("tr");
    const cell = make("td", "muted", "No inspection history available.");
    cell.colSpan = 7;
    row.append(cell);
    body.append(row);
    return;
  }
  for (const item of items) {
    const row = make("tr");
    for (const value of [`#${item.id}`, formatDate(item.created_at), item.medicine_name || "—", item.predicted_defect, formatPercent(item.confidence)]) row.append(make("td", "", value));
    const statusCell = make("td");
    statusCell.append(make("span", `badge ${statusType(item.final_result)}`, item.final_result));
    row.append(statusCell);
    const actionCell = make("td");
    const view = make("button", "table-action", "View");
    view.addEventListener("click", () => viewInspection(item.id));
    actionCell.append(view);
    row.append(actionCell);
    body.append(row);
  }
}

async function viewInspection(id) {
  try {
    const data = await api(`/api/history/${id}`);
    $("modalTitle").textContent = `Inspection #${id} — ${data.final_result}`;
    $("modalContent").textContent = JSON.stringify(data.details, null, 2);
    $("modalImage").src = data.image_url;
    $("modalImage").hidden = false;
    $("detailModal").hidden = false;
  } catch (error) {
    toast(error.message, "error");
  }
}

$("closeModal").addEventListener("click", () => { $("detailModal").hidden = true; });
$("detailModal").addEventListener("click", (event) => { if (event.target === $("detailModal")) $("detailModal").hidden = true; });
$("refreshHistory").addEventListener("click", loadHistory);

async function loadReport() {
  try {
    const report = await api("/api/report");
    const summary = report.summary;
    $("reportAverage").textContent = formatPercent(summary.average_confidence);
    $("reportGood").textContent = summary.good || 0;
    $("reportDefects").textContent = (summary.physical || 0) + (summary.label || 0) + (summary.multiple || 0);
    $("reportRecheck").textContent = summary.recheck || 0;
    $("totalInspections").textContent = summary.total || 0;
    $("goodInspections").textContent = summary.good || 0;
    $("defectInspections").textContent = (summary.physical || 0) + (summary.label || 0) + (summary.multiple || 0);
    $("recheckInspections").textContent = summary.recheck || 0;
    renderDistribution(summary);
    renderTraining(report.training);
  } catch (error) {
    toast(error.message, "error");
  }
}

function renderDistribution(summary) {
  const container = $("reportDistribution");
  clear(container);
  const total = summary.total || 0;
  if (!total) {
    container.append(make("p", "muted", "No inspection data."));
    return;
  }
  const values = [
    ["GOOD PACKAGE", summary.good || 0, "good"],
    ["PHYSICAL DEFECT", summary.physical || 0, "defect"],
    ["LABEL MISMATCH", summary.label || 0, "defect"],
    ["MULTIPLE DEFECTS", summary.multiple || 0, "defect"],
    ["RECHECK REQUIRED", summary.recheck || 0, "recheck"],
  ];
  for (const [label, count, type] of values) {
    const row = make("div", "distribution-row");
    const track = make("div", "distribution-track");
    const fill = make("div", `distribution-fill ${type}`);
    fill.style.width = `${(count / total) * 100}%`;
    track.append(fill);
    row.append(make("span", "", label), track, make("strong", "", String(count)));
    container.append(row);
  }
}

function renderTraining(training) {
  const trainingAvailable = Boolean(training && training.available !== false && training.class_names);
  document.querySelectorAll("[data-training-report]").forEach((link) => {
    link.hidden = !trainingAvailable;
  });
  if (!trainingAvailable) {
    $("trainingModelState").textContent = "Not trained";
    $("testAccuracy").textContent = "—";
    $("testF1").textContent = "—";
    $("testSamples").textContent = "—";
    $("classificationReport").textContent = training?.message || "No completed test evaluation is available. The existing datasets do not provide defect class labels.";
    $("accuracyPlot").hidden = true;
    $("confusionPlot").hidden = true;
    return;
  }
  $("trainingModelState").textContent = "Completed";
  $("testAccuracy").textContent = formatPercent(training.accuracy);
  $("testF1").textContent = Number(training.f1_weighted).toFixed(4);
  $("testSamples").textContent = training.test_samples;
  $("classificationReport").textContent = training.classification_report;
  $("accuracyPlot").src = `/api/reports/accuracy_loss.png?ts=${Date.now()}`;
  $("confusionPlot").src = `/api/reports/confusion_matrix.png?ts=${Date.now()}`;
  $("accuracyPlot").hidden = false;
  $("confusionPlot").hidden = false;
}

$("refreshReadiness").addEventListener("click", async () => {
  await Promise.all([refreshStatus(), loadMedicines()]);
});
$("refreshReport").addEventListener("click", loadReport);
$("accuracyPlot").addEventListener("error", () => { $("accuracyPlot").hidden = true; });
$("confusionPlot").addEventListener("error", () => { $("confusionPlot").hidden = true; });

async function initialize() {
  showSection(location.hash.slice(1) || "home");
  await Promise.all([refreshStatus(), loadMedicines(), loadHistory(), loadReport()]);
}

initialize();
