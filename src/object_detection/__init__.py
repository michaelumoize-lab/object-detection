"""Object detection package and CLI entrypoint."""

import os

import uvicorn


def main() -> None:
    """Start the FastAPI object detection server."""
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("object_detection.api:app", host=host, port=port)

