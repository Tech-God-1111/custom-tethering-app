"""Flask application for the Nikon AI Camera dashboard.

OCR is strictly manual and one-shot:

* ``GET  /api/camera/metadata`` reads cached state and never runs OCR.
* ``POST /api/camera/metadata/scan`` takes one frame and runs one OCR pass.
* ``POST /api/camera/metadata/confirm`` confirms only the latest scan ID.
* ``POST /api/ai/ask`` never runs OCR and receives confirmed metadata only.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

try:  # support both "python app.py" and "python -m backend.app"
    from .ai_client import NVIDIAAPIError
    from .ai_coordinator import AICoordinator
    from .camera import get_camera_manager
    from .config import (
        CAMERA_HEIGHT,
        CAMERA_NAME,
        CAMERA_WIDTH,
        DEBUG,
        FRONTEND_DIR,
        HOST,
        PORT,
    )
    from .metadata_reader import MetadataReader
    from .metadata_store import MetadataStore, ScanError
except ImportError:  # pragma: no cover - documented launch mode
    from ai_client import NVIDIAAPIError
    from ai_coordinator import AICoordinator
    from camera import get_camera_manager
    from config import (
        CAMERA_HEIGHT,
        CAMERA_NAME,
        CAMERA_WIDTH,
        DEBUG,
        FRONTEND_DIR,
        HOST,
        PORT,
    )
    from metadata_reader import MetadataReader
    from metadata_store import MetadataStore, ScanError

LOGGER = logging.getLogger(__name__)


def create_app(
    *,
    camera_manager=None,
    metadata_store: Optional[MetadataStore] = None,
    ai_coordinator=None,
    reader_factory: Optional[Callable[[], MetadataReader]] = None,
) -> Flask:
    """Application factory.  Dependencies can be injected for tests."""

    app = Flask(__name__, static_folder=None)

    camera = camera_manager if camera_manager is not None else get_camera_manager()
    store = metadata_store if metadata_store is not None else MetadataStore()

    coordinator = ai_coordinator
    ai_initialization_error = None
    if coordinator is None:
        try:
            coordinator = AICoordinator()
            LOGGER.info("[AI] Coordinator initialized.")
        except Exception as error:  # missing key is a normal offline state
            ai_initialization_error = _public_error(error)
            LOGGER.warning("[AI] Coordinator unavailable: %s", ai_initialization_error)

    reader_holder: dict[str, object] = {"reader": None}
    reader_lock = threading.Lock()

    def get_reader():
        """Initialize RapidOCR lazily on the first manual scan only."""

        reader = reader_holder.get("reader")
        if reader is not None:
            return reader
        with reader_lock:
            reader = reader_holder.get("reader")
            if reader is None:
                factory = reader_factory or MetadataReader
                reader = factory()
                reader_holder["reader"] = reader
            return reader

    def camera_is_running() -> bool:
        return bool(getattr(camera, "running", False))

    def cached_payload() -> dict:
        payload = store.snapshot()
        payload["ocr_ready"] = reader_holder.get("reader") is not None
        return payload

    # ------------------------------------------------------------------
    # Frontend
    # ------------------------------------------------------------------

    @app.get("/")
    def dashboard():
        response = send_from_directory(FRONTEND_DIR, "index.html")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/css/<path:filename>")
    def css_files(filename: str):
        response = send_from_directory(FRONTEND_DIR / "css", filename)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/js/<path:filename>")
    def js_files(filename: str):
        response = send_from_directory(FRONTEND_DIR / "js", filename)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/favicon.ico")
    def favicon():
        return Response(status=204)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------

    @app.get("/api/camera/status")
    def camera_status():
        running = camera_is_running()
        frame = camera.get_frame() if running else None
        connected = bool(running and frame is not None)

        if frame is not None:
            height, width = frame.shape[:2]
            resolution = f"{width}x{height}"
        else:
            width, height = CAMERA_WIDTH, CAMERA_HEIGHT
            resolution = None

        return jsonify(
            {
                "connected": connected,
                "running": running,
                "name": CAMERA_NAME,
                "resolution": resolution,
                "configured_resolution": f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
                "width": width,
                "height": height,
                "message": (
                    "Camera connected"
                    if connected
                    else ("Camera is starting" if running else "Camera is disconnected")
                ),
            }
        )

    @app.post("/api/camera/start")
    def start_camera():
        if camera_is_running():
            return jsonify({"success": True, "message": "Camera is already running."})
        try:
            success = bool(camera.start())
        except Exception as error:  # hardware failures stay out of the browser
            LOGGER.exception("[CAMERA] Start failed.")
            return (
                jsonify(
                    {
                        "success": False,
                        "message": f"Unable to start the camera: {_public_error(error)}",
                    }
                ),
                500,
            )

        if not success:
            return (
                jsonify(
                    {
                        "success": False,
                        "message": (
                            "Unable to connect to camera index 1 (DSHOW). Check the "
                            "HDMI capture device and close other camera applications."
                        ),
                    }
                ),
                500,
            )
        return jsonify({"success": True, "message": "Camera connected successfully."})

    @app.post("/api/camera/stop")
    def stop_camera():
        try:
            camera.stop()
        except Exception as error:
            LOGGER.exception("[CAMERA] Stop failed.")
            return (
                jsonify(
                    {
                        "success": False,
                        "message": f"Unable to stop the camera: {_public_error(error)}",
                    }
                ),
                500,
            )
        return jsonify({"success": True, "message": "Camera stopped."})

    # ------------------------------------------------------------------
    # Manual one-shot OCR metadata
    # ------------------------------------------------------------------

    @app.get("/api/camera/metadata")
    def camera_metadata():
        # Cached state only. Deliberately does not take a frame or touch OCR.
        return jsonify(cached_payload())

    @app.post("/api/camera/metadata/scan")
    def camera_metadata_scan():
        if not camera_is_running():
            return (
                jsonify(
                    {
                        **cached_payload(),
                        "success": False,
                        "error": (
                            "The camera is not running. Start the camera before "
                            "reading its settings."
                        ),
                    }
                ),
                409,
            )

        def read_once():
            # One frame from the shared manager, then one OCR pass.
            frame = camera.get_frame()
            if frame is None:
                raise ScanError(
                    "No camera frame is available yet. Wait for the live view and "
                    "try READ AGAIN.",
                    409,
                )
            try:
                reader = get_reader()
            except Exception as error:
                raise ScanError(
                    "The OCR engine could not be initialized. Install the backend "
                    f"requirements and restart. ({_public_error(error)})",
                    503,
                ) from error
            return reader.scan(frame)

        try:
            payload = store.run_scan(read_once)
        except ScanError as error:
            failed = cached_payload()
            failed.update(success=False, error=str(error))
            return jsonify(failed), error.status_code
        except Exception as error:  # defensive: never leak a traceback to the UI
            LOGGER.exception("[OCR] Unexpected scan failure.")
            failed = cached_payload()
            failed.update(success=False, error=_public_error(error))
            return jsonify(failed), 500

        payload.update(
            success=True,
            message="One frame scanned. Review the values before confirming.",
        )
        return jsonify(payload)

    @app.post("/api/camera/metadata/confirm")
    def camera_metadata_confirm():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return (
                jsonify(
                    {
                        **cached_payload(),
                        "success": False,
                        "error": "A JSON body containing scan_id is required.",
                    }
                ),
                400,
            )

        try:
            payload = store.confirm(data.get("scan_id"))
        except ScanError as error:
            failed = cached_payload()
            failed.update(success=False, error=str(error))
            return jsonify(failed), error.status_code

        payload.update(
            success=True,
            message="Settings confirmed. They will be attached to AI questions.",
        )
        return jsonify(payload)

    @app.post("/api/camera/metadata/reset")
    def camera_metadata_reset():
        payload = store.reset()
        payload.update(success=True, message="Camera settings cleared.")
        return jsonify(payload)

    # ------------------------------------------------------------------
    # AI
    # ------------------------------------------------------------------

    @app.get("/api/ai/status")
    def ai_status():
        if coordinator is None:
            return (
                jsonify(
                    {
                        "available": False,
                        "initialized": False,
                        "message": "AI coordinator is unavailable.",
                        "error": ai_initialization_error,
                    }
                ),
                503,
            )

        try:
            state = coordinator.status()
        except Exception as error:
            LOGGER.exception("[AI] Status failed.")
            return (
                jsonify(
                    {
                        "available": False,
                        "initialized": True,
                        "error": _public_error(error),
                    }
                ),
                500,
            )

        return jsonify(
            {
                "available": True,
                "initialized": True,
                "cloud_model": state.get("cloud_model"),
                "cloud_model_configured": True,
                "fallback_model": state.get("fallback_model"),
                "fallback_enabled": state.get("fallback_enabled", False),
                "cloud_api_verified": False,
                "api_key_configured": state.get("api_key_configured", True),
                "local_qwen_v2": state.get("local_qwen_v2", "pending"),
                "knowledge_base": state.get("knowledge_base", {}),
                "message": "AI coordinator ready; the API is verified on request.",
            }
        )

    @app.post("/api/ai/ask")
    def ask_ai():
        if coordinator is None:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "AI coordinator is unavailable.",
                        "details": ai_initialization_error,
                    }
                ),
                503,
            )

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "A valid JSON body is required."}), 400

        question = data.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"success": False, "error": "Please enter a photography question."}), 400
        question = question.strip()
        if len(question) > 4000:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "The question is too long. Keep it under 4000 characters.",
                    }
                ),
                400,
            )

        # Only a user-confirmed result may reach the model. Never trust a
        # metadata object supplied by the browser and never run OCR here.
        confirmed_metadata = store.confirmed_metadata()

        frame = camera.get_frame()
        image_bytes = None
        if frame is not None:
            try:
                ok, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                if ok:
                    image_bytes = encoded.tobytes()
            except Exception:
                LOGGER.exception("[AI] Frame encoding failed; continuing without image.")

        try:
            result = coordinator.ask(
                question,
                image=image_bytes,
                camera_metadata=confirmed_metadata,
            )
        except ValueError as error:
            return jsonify({"success": False, "error": _public_error(error)}), 400
        except NVIDIAAPIError as error:
            LOGGER.warning("[AI] Provider request failed: %s", error)
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "NVIDIA NIM could not complete the request.",
                        "details": _public_error(error),
                    }
                ),
                502,
            )
        except Exception as error:
            LOGGER.exception("[AI] Request failed.")
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Nikon AI could not complete the request.",
                        "details": _public_error(error),
                    }
                ),
                502,
            )

        result["frame_attached"] = image_bytes is not None
        result["settings_confirmed"] = confirmed_metadata is not None
        return jsonify(result)

    # ------------------------------------------------------------------
    # Video stream
    # ------------------------------------------------------------------

    def generate_frames():
        try:
            while True:
                frame = camera.get_frame()
                if frame is None:
                    time.sleep(0.08)
                    continue

                ok, buffer = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                if not ok:
                    time.sleep(0.02)
                    continue

                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
                # Yield control so a single client cannot monopolize a CPU core.
                time.sleep(0.01)
        except GeneratorExit:
            return

    @app.get("/video_feed")
    def video_feed():
        response = Response(
            generate_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    app.extensions["nikon_camera"] = camera
    app.extensions["nikon_metadata_store"] = store
    app.extensions["nikon_ai"] = coordinator
    app.extensions["nikon_reader_holder"] = reader_holder
    return app


def _public_error(error: Exception) -> str:
    """Return a bounded message with no secrets or API key material."""

    message = " ".join(str(error).split())
    try:
        try:
            from .config import NVIDIA_API_KEY
        except ImportError:
            from config import NVIDIA_API_KEY

        if NVIDIA_API_KEY:
            message = message.replace(NVIDIA_API_KEY, "[REDACTED]")
    except Exception:
        pass
    return message[:500] or type(error).__name__


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    print("=" * 54)
    print("        NIKON AI CAMERA TETHERING SYSTEM")
    print("=" * 54)
    print("\nStarting camera...")
    if app.extensions["nikon_camera"].start():
        print("[CAMERA] Nikon D5200 connected.")
    else:
        print("[CAMERA] Camera unavailable; use Start Camera in the dashboard.")

    print("[OCR] Manual one-shot mode only - no background scanning.")
    coordinator = app.extensions["nikon_ai"]
    if coordinator is not None:
        print(f"[AI] Model: {coordinator.client.model}")
        print("[AI] Only user-confirmed metadata is attached to questions.")
        print("[AI] Qwen LoRA V2: pending (not integrated).")
    else:
        print("[AI] Coordinator offline; check backend/.env.")

    print(f"\nDashboard: http://{HOST}:{PORT}")
    try:
        app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)
    finally:
        app.extensions["nikon_camera"].stop()
