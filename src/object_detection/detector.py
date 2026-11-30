"""Reusable YOLOv8 object detection service."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from object_detection.config import settings


class InvalidImageError(ValueError):
    """Raised when input bytes cannot be decoded into a valid image."""


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class DetectionItem:
    """Single detected object with class metadata, confidence, and bounding box."""

    class_id: int
    class_name: str
    confidence: float
    box: BoundingBox


@dataclass(frozen=True)
class DetectionResult:
    """Structured detection output for a single image."""

    image_width: int
    image_height: int
    detections: list[DetectionItem]


class ObjectDetector:
    """Wraps a Ultralytics YOLO model for image-byte inference and annotation."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        default_confidence: float | None = None,
    ) -> None:
        """Initialize and load the YOLO weights once."""
        self.model_path = Path(model_path) if model_path is not None else settings.model_path
        self.default_confidence = (
            default_confidence
            if default_confidence is not None
            else settings.default_confidence
        )
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {self.model_path}")

        self._model = YOLO(str(self.model_path))

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes into a BGR OpenCV array."""
        if not image_bytes:
            raise InvalidImageError("Uploaded image is empty.")

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise InvalidImageError("Could not decode image bytes.")
        return image

    def _resolve_confidence(self, conf: float | None) -> float:
        """Return validated confidence threshold."""
        threshold = self.default_confidence if conf is None else conf
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0.")
        return threshold

    def _predict_frame(self, frame: np.ndarray, conf: float | None = None) -> object:
        """Validate a BGR OpenCV frame and run single-frame YOLO inference."""
        if frame is None or frame.size == 0:
            raise InvalidImageError("Input frame is empty.")
        threshold = self._resolve_confidence(conf)
        results = self._model(frame, conf=threshold, verbose=False)
        return results[0]

    @staticmethod
    def _extract_result(frame: np.ndarray, result: object) -> DetectionResult:
        """Convert a YOLO result into a structured DetectionResult."""
        height, width = frame.shape[:2]

        detections: list[DetectionItem] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            names = result.names
            for xyxy, score, cls_idx in zip(
                boxes.xyxy.tolist(),
                boxes.conf.tolist(),
                boxes.cls.tolist(),
            ):
                class_id = int(cls_idx)
                detections.append(
                    DetectionItem(
                        class_id=class_id,
                        class_name=str(names.get(class_id, class_id)),
                        confidence=round(float(score), 4),
                        box=BoundingBox(
                            x1=round(float(xyxy[0]), 2),
                            y1=round(float(xyxy[1]), 2),
                            x2=round(float(xyxy[2]), 2),
                            y2=round(float(xyxy[3]), 2),
                        ),
                    )
                )

        return DetectionResult(
            image_width=width,
            image_height=height,
            detections=detections,
        )

    def detect_frame(self, frame: np.ndarray, conf: float | None = None) -> DetectionResult:
        """Run object detection on an OpenCV BGR frame and return structured detections."""
        result = self._predict_frame(frame, conf=conf)
        return self._extract_result(frame, result)

    def detect(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Run object detection on raw image bytes and return structured detections."""
        return self.detect_frame(self.decode_image(image_bytes), conf=conf)

    def annotate_frame(self, frame: np.ndarray, conf: float | None = None) -> np.ndarray:
        """Run object detection on an OpenCV BGR frame and return the annotated frame."""
        result = self._predict_frame(frame, conf=conf)
        return result.plot()

    def annotate(self, image_bytes: bytes, conf: float | None = None) -> bytes:
        """Run object detection and return a JPEG-encoded annotated image."""
        annotated_frame = self.annotate_frame(self.decode_image(image_bytes), conf=conf)
        success, encoded = cv2.imencode(".jpg", annotated_frame)
        if not success:
            raise RuntimeError("Failed to encode annotated image as JPEG.")
        return encoded.tobytes()
