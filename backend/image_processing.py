from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import config


class ImageValidationError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise ImageValidationError("The image file is empty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ImageValidationError("The image exceeds the 12 MB upload limit.")
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ImageValidationError("The file is not a valid JPG, JPEG, PNG, or BMP image.")
    return image


def resize_and_enhance(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ImageValidationError("No image pixels were provided.")
    resized = cv2.resize(image, config.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    denoised = cv2.bilateralFilter(resized, d=5, sigmaColor=45, sigmaSpace=45)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def model_input(image: np.ndarray) -> np.ndarray:
    enhanced = resize_and_enhance(image)
    normalized = enhanced.astype(np.float32) / 255.0
    return np.clip(normalized * 2.0 - 1.0, -1.0, 1.0)


def assess_image_quality(image: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    issues = []
    if min(width, height) < 96:
        issues.append("Image resolution is below 96 pixels.")
    if sharpness < 35.0:
        issues.append("Image appears blurred.")
    if brightness < 45.0:
        issues.append("Image is underexposed.")
    if brightness > 220.0:
        issues.append("Image is overexposed.")
    if contrast < 18.0:
        issues.append("Image has low contrast.")
    return {
        "width": width,
        "height": height,
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "issues": issues,
        "acceptable": not issues,
    }


@dataclass
class PhysicalChecks:
    findings: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    note: str = "OpenCV checks are visual cues only; they do not locate or prove defects."


def opencv_physical_checks(image: np.ndarray) -> PhysicalChecks:
    enhanced = resize_and_enhance(image)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 70, 180)
    edge_density = float(np.count_nonzero(edges) / edges.size)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    irregular = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 80 or area > 0.7 * edges.size:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.18:
            irregular += 1

    dark = cv2.threshold(blurred, 55, 255, cv2.THRESH_BINARY_INV)[1]
    dark_ratio = float(np.count_nonzero(dark) / dark.size)

    seal_band = gray[int(gray.shape[0] * 0.08):int(gray.shape[0] * 0.25), :]
    seal_edges = cv2.Canny(seal_band, 90, 200)
    horizontal = cv2.morphologyEx(
        seal_edges,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)),
    )
    seal_continuity = float(np.count_nonzero(horizontal) / max(1, horizontal.size))

    findings = []
    if edge_density > 0.13 and irregular >= 8:
        findings.append(
            {
                "type": "possible_torn_packaging",
                "score": round(min(edge_density / 0.25, 1.0), 3),
                "reason": "High edge density and many irregular contours.",
            }
        )
    if dark_ratio > 0.32:
        findings.append(
            {
                "type": "possible_cracked_packaging",
                "score": round(min(dark_ratio / 0.5, 1.0), 3),
                "reason": "Large dark regions may indicate cracks or heavy shadows.",
            }
        )
    if seal_continuity < 0.006:
        findings.append(
            {
                "type": "possible_broken_seal",
                "score": round(min((0.012 - seal_continuity) / 0.012, 1.0), 3),
                "reason": "The expected upper seal edge is not continuous.",
            }
        )

    return PhysicalChecks(
        findings=findings,
        metrics={
            "edge_density": round(edge_density, 4),
            "irregular_contours": irregular,
            "dark_region_ratio": round(dark_ratio, 4),
            "seal_edge_continuity": round(seal_continuity, 4),
        },
    )


def encode_jpeg(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ImageValidationError("The image could not be encoded for storage.")
    return encoded.tobytes()
