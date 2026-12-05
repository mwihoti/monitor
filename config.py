"""Runtime configuration. Secrets and the camera address come from .env, never from code."""
import os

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


def room_model() -> str:
    """CLIP model used for room labels: a Hugging Face id or a local folder."""
    return os.environ.get("ROOM_MODEL", "openai/clip-vit-base-patch32")
