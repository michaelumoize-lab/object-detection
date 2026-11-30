"""Tests for frame-level detection and webcam helper error handling."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from object_detection.detector import InvalidImageError, ObjectDetector
from object_detection.webcam import run_webcam

SAMPLE_IMAGE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_bus.jpg"


def test_detect_and_annotate_frame() -> None:
    detector = ObjectDetector()
    frame = cv2.imread(str(SAMPLE_IMAGE_PATH))
    assert frame is not None

    result = detector.detect_frame(frame)
    assert result.image_width == 810
    assert result.image_height == 1080
    assert len(result.detections) > 0

    annotated = detector.annotate_frame(frame)
    assert annotated.shape == frame.shape


def test_empty_frame_raises_invalid_image_error() -> None:
    detector = ObjectDetector()
    with pytest.raises(InvalidImageError):
        detector.annotate_frame(np.empty((0, 0, 3), dtype=np.uint8))


def test_run_webcam_raises_when_camera_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyCapture:
        def isOpened(self) -> bool:
            return False

    monkeypatch.setattr(cv2, "VideoCapture", lambda _idx: DummyCapture())
    with pytest.raises(RuntimeError, match="Could not open webcam"):
        run_webcam(camera_index=99)


def test_run_webcam_flips_frame_before_annotation(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_frame = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    captured_frames: list[np.ndarray] = []

    class DummyCapture:
        def __init__(self) -> None:
            self.calls = 0

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.calls += 1
            if self.calls == 1:
                return True, sample_frame.copy()
            return False, None

        def release(self) -> None:
            pass

    class DummyDetector:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
            captured_frames.append(frame.copy())
            return frame

    monkeypatch.setattr("object_detection.webcam.ObjectDetector", DummyDetector)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _idx: DummyCapture())
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _delay: ord("q"))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    run_webcam(camera_index=0)
    assert len(captured_frames) == 1
    assert np.array_equal(captured_frames[0], cv2.flip(sample_frame, 1))
