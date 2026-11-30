"""Local OpenCV webcam runner for real-time YOLOv8 object detection."""

import argparse
import time
from pathlib import Path

import cv2

from object_detection.detector import ObjectDetector

WINDOW_TITLE = "YOLOv8 Live Object Detection (press 'q' or Esc to quit)"


def run_webcam(
    camera_index: int = 0,
    conf: float | None = None,
    model_path: Path | str | None = None,
    flip: bool = True,
) -> None:
    """Open the local webcam and render live YOLOv8 detections in an OpenCV window."""
    detector = ObjectDetector(model_path=model_path, default_confidence=conf)
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open webcam at camera index {camera_index}.")

    prev_time = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            if flip:
                frame = cv2.flip(frame, 1)

            annotated = detector.annotate_frame(frame)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow(WINDOW_TITLE, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Parse CLI arguments and start local webcam detection."""
    parser = argparse.ArgumentParser(
        description="Run live YOLOv8 object detection on a local webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold between 0.0 and 1.0 (default: config value).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to YOLO weights (.pt).",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirror flip of the webcam feed.",
    )
    args = parser.parse_args()
    run_webcam(
        camera_index=args.camera,
        conf=args.conf,
        model_path=args.model,
        flip=not args.no_flip,
    )


if __name__ == "__main__":
    main()
