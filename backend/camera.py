"""Shared, thread-safe access to the Nikon D5200 HDMI capture device.

Exactly one ``cv2.VideoCapture`` is owned by the process.  Both the video feed
and the manual OCR scan read frames from this manager; OCR never opens a
camera of its own.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2

try:  # support both "python app.py" and "python -m backend.app"
    from .config import (
        CAMERA_BACKEND,
        CAMERA_HEIGHT,
        CAMERA_INDEX,
        CAMERA_NAME,
        CAMERA_WIDTH,
    )
except ImportError:  # pragma: no cover - exercised by the documented launch mode
    from config import (
        CAMERA_BACKEND,
        CAMERA_HEIGHT,
        CAMERA_INDEX,
        CAMERA_NAME,
        CAMERA_WIDTH,
    )

LOGGER = logging.getLogger(__name__)


class CameraManager:
    """Owns the capture device and exposes the most recent frame as a copy."""

    def __init__(self) -> None:
        self._capture: cv2.VideoCapture | None = None
        self._frame = None
        self._thread: threading.Thread | None = None

        self._frame_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._running = threading.Event()

    @property
    def running(self) -> bool:
        return self._running.is_set()

    @property
    def name(self) -> str:
        return CAMERA_NAME

    def start(self) -> bool:
        """Open the configured camera and start the capture thread once."""

        with self._lifecycle_lock:
            if self.running:
                return True

            backend = cv2.CAP_DSHOW if CAMERA_BACKEND == "DSHOW" else cv2.CAP_MSMF

            capture = None
            try:
                capture = cv2.VideoCapture(CAMERA_INDEX, backend)
                if not capture.isOpened():
                    LOGGER.error(
                        "[CAMERA] Could not open capture device index %s.",
                        CAMERA_INDEX,
                    )
                    capture.release()
                    return False

                capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

                # Prime the device so the first manual scan has a frame ready.
                first_frame = None
                for _ in range(10):
                    ok, candidate = capture.read()
                    if ok and candidate is not None and candidate.size:
                        first_frame = candidate
                        break
                    time.sleep(0.05)

                if first_frame is None:
                    LOGGER.error(
                        "[CAMERA] Capture device opened but returned no frames."
                    )
                    capture.release()
                    return False

                with self._frame_lock:
                    self._frame = first_frame

                self._capture = capture
                self._running.set()
                self._thread = threading.Thread(
                    target=self._capture_loop,
                    name="NikonCameraCapture",
                    daemon=True,
                )
                self._thread.start()

                height, width = first_frame.shape[:2]
                LOGGER.info("[CAMERA] Started at %sx%s.", width, height)
                return True

            except Exception:
                LOGGER.exception("[CAMERA] Failed to start the capture device.")
                if capture is not None:
                    capture.release()
                self._capture = None
                self._running.clear()
                return False

    def _capture_loop(self) -> None:
        while self._running.is_set():
            capture = self._capture
            if capture is None:
                break
            try:
                ok, frame = capture.read()
            except Exception:
                LOGGER.exception("[CAMERA] Frame read raised an exception.")
                break

            if ok and frame is not None and frame.size:
                with self._frame_lock:
                    self._frame = frame
            else:
                # Avoid a hot loop when the device temporarily stops producing.
                time.sleep(0.02)

    def get_frame(self):
        """Return a copy of the latest frame, or ``None``."""

        with self._frame_lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stop(self) -> None:
        """Stop the capture thread and release the device."""

        with self._lifecycle_lock:
            self._running.clear()

            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

            capture = self._capture
            self._capture = None
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    LOGGER.exception("[CAMERA] Failed to release the capture device.")

            self._thread = None

            with self._frame_lock:
                self._frame = None

            LOGGER.info("[CAMERA] Stopped.")


_shared_camera: CameraManager | None = None
_shared_camera_lock = threading.Lock()


def get_camera_manager() -> CameraManager:
    """Return the single process-wide camera manager."""

    global _shared_camera
    with _shared_camera_lock:
        if _shared_camera is None:
            _shared_camera = CameraManager()
        return _shared_camera
