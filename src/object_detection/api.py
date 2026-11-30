"""FastAPI application exposing YOLOv8 object detection endpoints."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TypeVar

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from object_detection.config import settings
from object_detection.detector import InvalidImageError, ObjectDetector
from object_detection.schemas import (
    BoundingBoxSchema,
    DetectionResponse,
    DetectionSchema,
    HealthResponse,
)

T = TypeVar("T")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the YOLO model once on startup and clear it on shutdown."""
    app.state.detector = ObjectDetector()
    try:
        yield
    finally:
        app.state.detector = None


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_detector(request: Request) -> ObjectDetector:
    """Retrieve the loaded ObjectDetector instance from application state."""
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(status_code=503, detail="Object detector model is not loaded.")
    return detector


async def _read_image_bytes(file: UploadFile) -> bytes:
    """Validate upload content type and read raw bytes."""
    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. Upload an image file.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return image_bytes


async def _run_inference(
    file: UploadFile,
    fn: Callable[[bytes], T],
) -> T:
    """Read uploaded image bytes and execute inference in a worker thread."""
    image_bytes = await _read_image_bytes(file)
    try:
        return await run_in_threadpool(fn, image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(request: Request) -> HealthResponse:
    """Report service and model readiness."""
    detector = getattr(request.app.state, "detector", None)
    return HealthResponse(
        status="ok" if detector is not None else "degraded",
        model_loaded=detector is not None,
        model_path=str(settings.model_path),
    )


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects(
    file: UploadFile = File(...),
    conf: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional confidence threshold between 0.0 and 1.0.",
    ),
    detector: ObjectDetector = Depends(get_detector),
) -> DetectionResponse:
    """Run object detection on an uploaded image and return structured JSON detections."""
    result = await _run_inference(file, lambda data: detector.detect(data, conf=conf))
    return DetectionResponse(
        image_width=result.image_width,
        image_height=result.image_height,
        count=len(result.detections),
        detections=[
            DetectionSchema(
                class_id=item.class_id,
                class_name=item.class_name,
                confidence=item.confidence,
                box=BoundingBoxSchema(
                    x1=item.box.x1,
                    y1=item.box.y1,
                    x2=item.box.x2,
                    y2=item.box.y2,
                ),
            )
            for item in result.detections
        ],
    )


@app.post(
    "/detect/image",
    responses={200: {"content": {"image/jpeg": {}}}},
    tags=["Detection"],
)
async def detect_objects_image(
    file: UploadFile = File(...),
    conf: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional confidence threshold between 0.0 and 1.0.",
    ),
    detector: ObjectDetector = Depends(get_detector),
) -> Response:
    """Run object detection on an uploaded image and return an annotated JPEG."""
    annotated_bytes = await _run_inference(
        file, lambda data: detector.annotate(data, conf=conf)
    )
    return Response(content=annotated_bytes, media_type="image/jpeg")
