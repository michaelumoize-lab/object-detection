"""End-to-end API tests for the FastAPI object detection service."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from object_detection.api import app

SAMPLE_IMAGE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_bus.jpg"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide a TestClient with FastAPI lifespan events executed."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_path"].endswith("yolov8n.pt")


def test_detect_json_endpoint(client: TestClient) -> None:
    with SAMPLE_IMAGE_PATH.open("rb") as image_file:
        response = client.post(
            "/detect",
            files={"file": ("sample_bus.jpg", image_file, "image/jpeg")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["image_width"] == 810
    assert payload["image_height"] == 1080
    assert payload["count"] == len(payload["detections"])
    assert payload["count"] > 0

    labels = {item["class_name"] for item in payload["detections"]}
    assert "bus" in labels
    assert "person" in labels


def test_detect_respects_confidence_threshold(client: TestClient) -> None:
    with SAMPLE_IMAGE_PATH.open("rb") as image_file:
        response = client.post(
            "/detect?conf=0.8",
            files={"file": ("sample_bus.jpg", image_file, "image/jpeg")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert all(item["confidence"] >= 0.8 for item in payload["detections"])


def test_detect_image_endpoint_returns_jpeg(client: TestClient) -> None:
    with SAMPLE_IMAGE_PATH.open("rb") as image_file:
        response = client.post(
            "/detect/image",
            files={"file": ("sample_bus.jpg", image_file, "image/jpeg")},
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content.startswith(b"\xff\xd8")
    assert len(response.content) > 1000


def test_detect_rejects_empty_file(client: TestClient) -> None:
    response = client.post(
        "/detect",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400


def test_detect_rejects_corrupt_image(client: TestClient) -> None:
    response = client.post(
        "/detect",
        files={"file": ("bad.jpg", b"not-a-real-image", "image/jpeg")},
    )
    assert response.status_code == 400


def test_detect_rejects_unsupported_media_type(client: TestClient) -> None:
    response = client.post(
        "/detect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_detect_rejects_out_of_range_confidence(client: TestClient) -> None:
    with SAMPLE_IMAGE_PATH.open("rb") as image_file:
        response = client.post(
            "/detect?conf=1.5",
            files={"file": ("sample_bus.jpg", image_file, "image/jpeg")},
        )
    assert response.status_code == 422


def test_cors_headers_for_frontend_origin(client: TestClient) -> None:
    preflight = client.options(
        "/detect",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "*"

    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "*"
