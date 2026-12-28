"""Runtime configuration. Secrets and the camera address come from .env, never from code."""
import os
from typing import Optional, Tuple

from dotenv import load_dotenv

load_dotenv()


def camera_url() -> str:
    """Build the RTSP URL from CAMERA_* variables. Credentials are optional."""
    host = os.environ.get("CAMERA_HOST")
    if not host:
        raise RuntimeError("CAMERA_HOST is not set. Copy .env.example to .env and fill it in.")
    port = os.environ.get("CAMERA_RTSP_PORT", "554")
    path = os.environ.get("CAMERA_RTSP_PATH", "/live/ch00_0")
    user = os.environ.get("CAMERA_USER", "")
    password = os.environ.get("CAMERA_PASSWORD", "")
    auth = f"{user}:{password}@" if user else ""
    return f"rtsp://{auth}{host}:{port}{path}"


def redacted(url: str) -> str:
    """Hide credentials so the URL is safe to print or log."""
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def camera_rotation() -> Optional[int]:
    """Clockwise degrees that turn the picture the right way up, or None to detect it."""
    text = os.environ.get("CAMERA_ROTATE", "auto").strip().lower()
    if text in ("", "auto"):
        return None
    degrees = int(text) if text.isdigit() else -1
    if degrees not in (0, 90, 180, 270):
        raise RuntimeError("CAMERA_ROTATE must be auto, 0, 90, 180 or 270")
    return degrees


def room_model() -> str:
    """CLIP model used for room labels: a Hugging Face id or a local folder."""
    return os.environ.get("ROOM_MODEL", "openai/clip-vit-base-patch32")
