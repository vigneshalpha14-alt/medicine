import ipaddress
from typing import Any, Iterator
from urllib.parse import urljoin, urlsplit

import requests

from . import config, database

_DEFAULT_CAPTURE_PATH = "/capture"
_DEFAULT_STREAM_PATH = "/stream"


class CameraError(ValueError):
    pass


def _validate_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise CameraError("Enter the ESP32-CAM base URL, for example http://192.168.1.50.")
    url = url.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise CameraError("The camera URL must use http:// or https:// and include a hostname or IP address.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise CameraError("Camera URLs must not contain credentials, query strings, or fragments.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise CameraError("The camera URL contains an invalid port.") from exc
    if not 1 <= port <= 65535:
        raise CameraError("The camera URL contains an invalid port.")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        address = None
    if address and (address.is_link_local or address.is_unspecified or address.is_multicast):
        raise CameraError("Link-local, unspecified, and multicast camera addresses are not allowed.")
    return url


def _validate_path(path: str, default: str) -> str:
    value = (path or default).strip()
    if not value.startswith("/") or ".." in value or "?" in value or "#" in value:
        raise CameraError("Camera paths must be absolute URL paths without '..', queries, or fragments.")
    return value


def _read_limited(response: requests.Response, limit: int = config.MAX_UPLOAD_BYTES) -> bytes:
    chunks = []
    total = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise CameraError("The camera response exceeds the 12 MB image limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def configured_camera() -> dict[str, Any] | None:
    base_url = database.get_setting("esp32_base_url")
    if not base_url:
        return None
    return {
        "base_url": base_url,
        "capture_path": database.get_setting("esp32_capture_path", _DEFAULT_CAPTURE_PATH),
        "stream_path": database.get_setting("esp32_stream_path", _DEFAULT_STREAM_PATH),
    }


def connect_camera(base_url: str, capture_path: str = _DEFAULT_CAPTURE_PATH, stream_path: str = _DEFAULT_STREAM_PATH) -> dict[str, Any]:
    base_url = _validate_url(base_url)
    capture_path = _validate_path(capture_path, _DEFAULT_CAPTURE_PATH)
    stream_path = _validate_path(stream_path, _DEFAULT_STREAM_PATH)
    url = urljoin(base_url + "/", capture_path.lstrip("/"))
    try:
        with requests.get(url, timeout=(3, 5), stream=True) as response:
            if response.status_code != 200:
                raise CameraError(f"Camera returned HTTP {response.status_code} from {capture_path}.")
            content_type = response.headers.get("Content-Type", "").lower()
            data = _read_limited(response)
            if not data.startswith(b"\xff\xd8\xff") and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise CameraError("The capture endpoint did not return a JPEG or PNG image.")
            if content_type and not content_type.startswith("image/"):
                raise CameraError(f"The capture endpoint returned an unexpected content type: {content_type}.")
    except requests.RequestException as exc:
        raise CameraError(f"Could not connect to the ESP32-CAM: {exc}") from exc

    database.set_setting("esp32_base_url", base_url)
    database.set_setting("esp32_capture_path", capture_path)
    database.set_setting("esp32_stream_path", stream_path)
    database.set_setting("esp32_last_test", "passed")
    return {
        "connected": True,
        "base_url": base_url,
        "capture_path": capture_path,
        "stream_path": stream_path,
        "bytes_received": len(data),
        "message": "ESP32-CAM capture endpoint responded with a valid image.",
    }


def camera_status() -> dict[str, Any]:
    camera = configured_camera()
    return {
        "esp32": {
            "configured": bool(camera),
            "connected": bool(camera and database.get_setting("esp32_last_test") == "passed"),
            "last_test": database.get_setting("esp32_last_test", "not_tested"),
            **(camera or {}),
        },
        "laptop": {
            "method": "browser_getUserMedia",
            "permission": "required",
            "note": "The browser asks permission before the laptop webcam is opened.",
        },
        "upload": {"available": True},
    }


def disconnect_camera() -> None:
    database.set_setting("esp32_last_test", "disconnected")


def fetch_capture() -> bytes:
    camera = configured_camera()
    if not camera:
        raise CameraError("No ESP32-CAM is configured.")
    url = urljoin(camera["base_url"] + "/", camera["capture_path"].lstrip("/"))
    try:
        with requests.get(url, timeout=(3, 8), stream=True) as response:
            if response.status_code != 200:
                raise CameraError(f"Camera returned HTTP {response.status_code}.")
            return _read_limited(response)
    except requests.RequestException as exc:
        database.set_setting("esp32_last_test", "failed")
        raise CameraError(f"Could not retrieve an image from the ESP32-CAM: {exc}") from exc


def stream_camera() -> Iterator[bytes]:
    camera = configured_camera()
    if not camera:
        raise CameraError("No ESP32-CAM is configured.")
    url = urljoin(camera["base_url"] + "/", camera["stream_path"].lstrip("/"))
    try:
        with requests.get(url, timeout=(3, 15), stream=True) as response:
            if response.status_code != 200:
                raise CameraError(f"Camera stream returned HTTP {response.status_code}.")
            content_type = response.headers.get("Content-Type", "").lower()
            if "multipart/x-mixed-replace" not in content_type:
                raise CameraError("The stream endpoint did not return an MJPEG multipart stream.")
            for chunk in response.iter_content(chunk_size=16 * 1024):
                if chunk:
                    yield chunk
    except requests.RequestException as exc:
        database.set_setting("esp32_last_test", "failed")
        raise CameraError(f"ESP32-CAM stream failed: {exc}") from exc


def probe_opencv_camera(index: int = 0) -> dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(index)
    try:
        opened = bool(capture.isOpened())
        if not opened:
            return {"available": False, "message": f"OpenCV could not open local camera index {index}."}
        success, frame = capture.read()
        return {
            "available": success and frame is not None,
            "message": "OpenCV camera frame captured." if success else "Camera opened but returned no frame.",
        }
    finally:
        capture.release()
