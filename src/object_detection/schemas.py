"""Pydantic schemas for the FastAPI object detection endpoints."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str
    model_loaded: bool
    model_path: str


class BoundingBoxSchema(BaseModel):
    """Axis-aligned bounding box coordinates in pixels."""

    x1: float
    y1: float
    x2: float
    y2: float


class DetectionSchema(BaseModel):
    """Single detected object."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBoxSchema


class DetectionResponse(BaseModel):
    """Response payload for JSON object detection."""

    image_width: int
    image_height: int
    count: int
    detections: list[DetectionSchema]
