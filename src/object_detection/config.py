"""Configuration settings for the object detection package and API."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "weights" / "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    """Parse comma-separated CORS origins from the environment."""
    if not raw:
        return ("*",)
    origins = tuple(origin.strip() for origin in raw.split(",") if origin.strip())
    return origins or ("*",)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with sensible defaults."""

    model_path: Path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    default_confidence: float = float(
        os.getenv("CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE))
    )
    cors_origins: tuple[str, ...] = _parse_cors_origins(os.getenv("CORS_ORIGINS"))
    api_title: str = "Object Detection API"
    api_version: str = "0.1.0"


settings = Settings()
