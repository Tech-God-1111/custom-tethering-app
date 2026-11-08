"""Backend tests with mocked camera, OCR engine and AI coordinator.

Run from backend/:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from ai_client import NVIDIAAPIError, NVIDIAClient  # noqa: E402
from ai_coordinator import AICoordinator  # noqa: E402
from knowledge_base import KnowledgeBase  # noqa: E402
from metadata_reader import MetadataReader  # noqa: E402
from metadata_store import MetadataStore  # noqa: E402

PRIMARY_MODEL = "mistralai/mistral-large-4-1t-a52b"
FALLBACK_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


def make_frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


class FakeCamera:
    def __init__(self, *, running=False, frame=None):
        self.running = running
        self.frame = frame
        self.start_calls = 0
        self.stop_calls = 0

    def start(self):
        self.start_calls += 1
        self.running = True
        if self.frame is None:
            self.frame = make_frame()
        return True

    def stop(self):
        self.stop_calls += 1
        self.running = False
        self.frame = None

    def get_frame(self):
        if not self.running or self.frame is None:
            return None
        return self.frame.copy()


class FakeReader:
    def __init__(self):
        self.calls = 0
        self.last_frame = None
        self.fail = False
        self.result = {
            "camera": "Nikon D5200",
            "mode": "Manual",
            "shutter_speed": "1/250",
            "aperture": "f/2.8",
            "iso": 800,
            "exposure_compensation": "+0.3 EV",
            "field_confidence": {
                "mode": 0.93,
                "shutter_speed": 0.91,
                "aperture": 0.88,
                "iso": 0.86,
                "exposure_compensation": 0.80,
            },
            "raw_text": ["M", "1/250", "F2.8", "ISO 800", "+0.3 EV"],
            "detected_fields": [
                "mode",
                "shutter_speed",
                "aperture",
                "iso",
                "exposure_compensation",
            ],
            "missing_fields": [],
        }

    def scan(self, frame):
        self.calls += 1
        self.last_frame = frame
        if self.fail:
            raise RuntimeError("simulated OCR failure")
        # Return a defensive copy.
        copied = dict(self.result)
        copied["field_confidence"] = dict(self.result["field_confidence"])
        copied["raw_text"] = list(self.result["raw_text"])
        return copied


class FakeCoordinator:
    model = "fake/mistral-test-model"

    def __init__(self):
        self.calls = []

    def ask(self, question, *, image=None, camera_metadata=None):
        self.calls.append(
            {
                "question": question,
                "image": image,
                "camera_metadata": camera_metadata,
            }
        )
        return {
            "success": True,
            "model": self.model,
            "answer": "Use a faster shutter speed.",
            "image_analysis": image is not None,
            "camera_metadata_used": camera_metadata is not None,
            "settings_confirmed": camera_metadata is not None,
            "knowledge_base_used": True,
            "advisory_only": True,
            "notice": None,
        }

    def status(self):
        return {
            "cloud_model": self.model,
            "cloud_model_configured": True,
            "fallback_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "fallback_enabled": True,
            "api_key_configured": True,
            "local_qwen_v2": "pending - LoRA is not bundled or integrated",
            "knowledge_base": {
                "available": False,
                "documents": 0,
                "names": [],
                "directory": "test",
            },
        }


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.camera = FakeCamera(running=True, frame=make_frame())
        self.reader = FakeReader()
        self.coordinator = FakeCoordinator()
        self.store = MetadataStore()
        self.app = create_app(
            camera_manager=self.camera,
            metadata_store=self.store,
            ai_coordinator=self.coordinator,
            reader_factory=lambda: self.reader,
        )
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()

    def scan(self):
        return self.client.post("/api/camera/metadata/scan")

    def scan_ok(self):
        response = self.scan()
        self.assertEqual(response.status_code, 200, response.get_json())
        data = response.get_json()
        self.assertEqual(data["status"], "review")
        return data

    def confirm(self, scan_id):
        return self.client.post(
            "/api/camera/metadata/confirm", json={"scan_id": scan_id}
        )

    # ------------------------------------------------------------------
    # Camera endpoints
    # ------------------------------------------------------------------

    def test_camera_status_start_and_stop(self):
        data = self.client.get("/api/camera/status").get_json()
        self.assertTrue(data["connected"])
        self.assertTrue(data["running"])
        self.assertEqual(data["resolution"], "1280x720")
        self.assertEqual(data["name"], "Nikon D5200")

        stop = self.client.post("/api/camera/stop")
        self.assertEqual(stop.status_code, 200)
        self.assertFalse(self.client.get("/api/camera/status").get_json()["running"])

        start = self.client.post("/api/camera/start")
        self.assertEqual(start.status_code, 200)
        self.assertTrue(start.get_json()["success"])
        self.assertEqual(self.camera.start_calls, 1)

        status = self.client.get("/api/camera/status").get_json()
        self.assertTrue(status["connected"])
        self.assertEqual(status["resolution"], "1280x720")

    def test_camera_connected_requires_a_frame(self):
        self.camera.frame = None
        data = self.client.get("/api/camera/status").get_json()
        self.assertFalse(data["connected"])
        self.assertTrue(data["running"])
        self.assertEqual(data["configured_resolution"], "1280x720")

    # ------------------------------------------------------------------
    # One-shot OCR
    # ------------------------------------------------------------------

    def test_get_metadata_is_cached_only_and_never_initializes_ocr(self):
        data = self.client.get("/api/camera/metadata").get_json()
        self.assertEqual(data["status"], "waiting")
        self.assertFalse(data["confirmed"])
        self.assertEqual(data["scan_id"], None)
        self.assertFalse(data["ocr_ready"])
        self.assertIsNone(self.app.extensions["nikon_reader_holder"]["reader"])
        self.assertEqual(self.reader.calls, 0)

        # Repeated reads stay cached.
        self.client.get("/api/camera/metadata")
        self.assertEqual(self.reader.calls, 0)
        self.assertIsNone(self.app.extensions["nikon_reader_holder"]["reader"])

    def test_scan_runs_exactly_one_ocr_pass(self):
        data = self.scan_ok()
        self.assertEqual(self.reader.calls, 1)
        self.assertEqual(data["values"]["iso"], 800)
        self.assertEqual(data["field_confidence"]["aperture"], 0.88)
        self.assertIsNotNone(data["scan_id"])

        # GET must not add another OCR pass.
        cached = self.client.get("/api/camera/metadata").get_json()
        self.assertEqual(self.reader.calls, 1)
        self.assertEqual(cached["scan_id"], data["scan_id"])

    def test_scan_requires_running_camera_without_running_ocr(self):
        self.camera.running = False
        response = self.scan()
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.reader.calls, 0)
        self.assertEqual(
            self.client.get("/api/camera/metadata").get_json()["status"], "waiting"
        )

    def test_scan_without_a_frame_marks_failed(self):
        self.camera.frame = None
        response = self.scan()
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.reader.calls, 0)

        data = self.client.get("/api/camera/metadata").get_json()
        self.assertEqual(data["status"], "failed")
        self.assertFalse(data["confirmed"])
        self.assertTrue(data["error"])

    def test_ocr_failure_marks_failed_and_blocks_confirmation(self):
        first = self.scan_ok()
        self.assertEqual(self.confirm(first["scan_id"]).status_code, 200)

        self.reader.fail = True
        response = self.scan()
        self.assertEqual(response.status_code, 500)

        data = self.client.get("/api/camera/metadata").get_json()
        self.assertEqual(data["status"], "failed")
        self.assertFalse(data["confirmed"])
        self.assertIsNone(data.get("confirmed_values"))
        self.assertEqual(
            self.confirm(data["scan_id"]).status_code, 409
        )

    def test_confirm_current_scan(self):
        scan = self.scan_ok()
        response = self.confirm(scan["scan_id"])
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["confirmed"])
        self.assertEqual(data["status"], "confirmed")
        self.assertEqual(data["confirmed_values"]["iso"], 800)
        self.assertEqual(self.reader.calls, 1)

    def test_confirm_requires_scan_id(self):
        response = self.client.post("/api/camera/metadata/confirm", json={})
        self.assertEqual(response.status_code, 400)

    def test_confirm_without_a_scan_is_rejected(self):
        response = self.confirm("scan-does-not-exist")
        self.assertEqual(response.status_code, 409)

    def test_old_scan_id_cannot_confirm_a_newer_scan(self):
        first = self.scan_ok()
        second = self.scan_ok()
        self.assertNotEqual(first["scan_id"], second["scan_id"])
        self.assertEqual(self.reader.calls, 2)

        stale = self.confirm(first["scan_id"])
        self.assertEqual(stale.status_code, 409)
        self.assertFalse(stale.get_json()["confirmed"])

        current = self.confirm(second["scan_id"])
        self.assertEqual(current.status_code, 200)
        self.assertTrue(current.get_json()["confirmed"])

    def test_new_scan_invalidates_previous_confirmation(self):
        first = self.scan_ok()
        self.assertEqual(self.confirm(first["scan_id"]).status_code, 200)
        self.assertTrue(
            self.client.get("/api/camera/metadata").get_json()["confirmed"]
        )

        second = self.scan_ok()
        self.assertNotEqual(first["scan_id"], second["scan_id"])

        data = self.client.get("/api/camera/metadata").get_json()
        self.assertEqual(data["status"], "review")
        self.assertFalse(data["confirmed"])
        self.assertIsNone(data["confirmed_values"])
        self.assertEqual(data["values"]["iso"], 800)

        # The confirmed record was replaced, so the old ID is no longer valid.
        self.assertEqual(self.confirm(first["scan_id"]).status_code, 409)
        self.assertEqual(self.confirm(second["scan_id"]).status_code, 200)

    def test_reset_clears_candidate_and_confirmed(self):
        scan = self.scan_ok()
        self.confirm(scan["scan_id"])
        response = self.client.post("/api/camera/metadata/reset")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "waiting")
        self.assertFalse(data["confirmed"])
        self.assertIsNone(data["scan_id"])
        self.assertTrue(all(value is None for value in data["values"].values()))
        self.assertEqual(self.confirm(scan["scan_id"]).status_code, 409)

    # ------------------------------------------------------------------
    # AI
    # ------------------------------------------------------------------

    def test_ai_status_reports_qwen_pending(self):
        response = self.client.get("/api/ai/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["available"])
        self.assertIn("pending", data["local_qwen_v2"].lower())
        self.assertTrue(data["fallback_enabled"])
        self.assertEqual(
            data["fallback_model"], "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
        )
        self.assertNotIn("NVIDIA_API_KEY", data)
        self.assertNotIn("sk-", str(data))

    def test_ai_request_does_not_run_ocr_and_uses_confirmed_metadata(self):
        scan = self.scan_ok()
        self.confirm(scan["scan_id"])
        calls_before = self.reader.calls

        response = self.client.post(
            "/api/ai/ask", json={"question": "How do I stop motion blur?"}
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(self.reader.calls, calls_before)

        call = self.coordinator.calls[-1]
        self.assertEqual(call["question"], "How do I stop motion blur?")
        self.assertIsNotNone(call["image"])
        self.assertIsInstance(call["image"], bytes)
        self.assertGreater(len(call["image"]), 0)
        self.assertIsNotNone(call["camera_metadata"])
        self.assertEqual(call["camera_metadata"]["iso"], 800)
        self.assertEqual(call["camera_metadata"]["source"], "user-confirmed manual OCR scan")

        result = response.get_json()
        self.assertTrue(result["settings_confirmed"])
        self.assertTrue(result["frame_attached"])

    def test_ai_without_confirmation_gets_no_metadata(self):
        response = self.client.post("/api/ai/ask", json={"question": "What is ISO?"})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertIsNone(self.coordinator.calls[-1]["camera_metadata"])
        self.assertFalse(response.get_json()["settings_confirmed"])
        self.assertEqual(self.reader.calls, 0)

    def test_ai_ignores_client_supplied_metadata(self):
        response = self.client.post(
            "/api/ai/ask",
            json={
                "question": "Use these settings, right?",
                "camera_metadata": {
                    "mode": "Manual",
                    "iso": 6400,
                    "aperture": "f/1.4",
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.coordinator.calls[-1]["camera_metadata"])
        self.assertFalse(response.get_json()["settings_confirmed"])

    def test_ai_after_reset_gets_no_metadata(self):
        scan = self.scan_ok()
        self.confirm(scan["scan_id"])
        self.client.post("/api/camera/metadata/reset")
        response = self.client.post("/api/ai/ask", json={"question": "What now?"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.coordinator.calls[-1]["camera_metadata"])

    def test_ai_requires_a_question(self):
        response = self.client.post("/api/ai/ask", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(self.coordinator.calls), 0)

    # ------------------------------------------------------------------
    # Frontend delivery
    # ------------------------------------------------------------------

    def test_frontend_assets_are_served(self):
        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        html = index.get_data(as_text=True)
        for element_id in (
            "scanBtn",
            "readAgainBtn",
            "confirmBtn",
            "resetBtn",
            "ocrStatusText",
            "metadataPanel",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("WAITING FOR MANUAL SCAN", html)

        js = self.client.get("/js/app.js")
        self.assertEqual(js.status_code, 200)
        source = js.get_data(as_text=True)
        self.assertIn("/api/camera/metadata/scan", source)
        self.assertIn("/api/camera/metadata/confirm", source)
        self.assertIn("/api/camera/metadata/reset", source)
        self.assertIn("/api/ai/ask", source)
        self.assertNotIn("setInterval(refreshMetadata", source)
        self.assertNotIn("setInterval(scanMetadata", source)
        self.assertNotIn("setInterval(refreshMetadata,", source)

        css = self.client.get("/css/style.css")
        self.assertEqual(css.status_code, 200)


class MetadataReaderParsingTests(unittest.TestCase):
    @staticmethod
    def detection(text, confidence=0.95, x=100, y=200):
        return {
            "text": text,
            "confidence": confidence,
            "position": {
                "center_x": x,
                "center_y": y,
                "left": x - 20,
                "right": x + 20,
                "top": y - 10,
                "bottom": y + 10,
                "nx": x / 1280.0,
                "ny": y / 720.0,
            },
        }

    @staticmethod
    def norm_detection(text, confidence, nx, ny):
        return {
            "text": text,
            "confidence": confidence,
            "position": {
                "center_x": nx * 1280.0,
                "center_y": ny * 720.0,
                "left": nx * 1280.0 - 20,
                "right": nx * 1280.0 + 20,
                "top": ny * 720.0 - 10,
                "bottom": ny * 720.0 + 10,
                "nx": nx,
                "ny": ny,
            },
        }

    def test_d5200_screenshot_layout_reads_every_field(self):
        """Regression for the supplied Nikon D5200 information display.

        The mode letter and the shutter/aperture values are in the upper
        half, while "AUTO" belongs to white balance and "-3.0" is flash
        compensation.  Only "-1.7" (right-hand +/- cell) is exposure
        compensation.
        """

        detections = [
            self.norm_detection("M", 0.97, 0.18, 0.10),
            self.norm_detection("2000", 0.72, 0.30, 0.17),
            self.norm_detection("250", 0.70, 0.34, 0.23),
            self.norm_detection("1/5", 0.92, 0.264, 0.312),
            self.norm_detection("1", 0.65, 0.35, 0.44),
            self.norm_detection("F 5.6", 0.93, 0.503, 0.309),
            self.norm_detection("ISO", 0.85, 0.732, 0.248),
            self.norm_detection("1000", 0.90, 0.731, 0.300),
            self.norm_detection("1600", 0.70, 0.780, 0.330),
            self.norm_detection("3.1K", 0.85, 0.770, 0.600),
            self.norm_detection("AUTO", 0.95, 0.710, 0.700),   # WB
            self.norm_detection("A", 0.80, 0.620, 0.700),      # ADL
            self.norm_detection("ISO", 0.82, 0.810, 0.680),
            self.norm_detection("1000", 0.90, 0.810, 0.735),
            self.norm_detection("-3.0", 0.88, 0.720, 0.860),   # flash comp.
            self.norm_detection("-1.7", 0.87, 0.800, 0.860),   # exposure comp.
        ]
        parsed = MetadataReader.extract_metadata(detections)

        self.assertEqual(parsed["mode"], "Manual")
        self.assertEqual(parsed["shutter_speed"], "1/5")
        self.assertEqual(parsed["aperture"], "f/5.6")
        self.assertEqual(parsed["iso"], 1000)
        self.assertEqual(parsed["exposure_compensation"], "-1.7 EV")
        self.assertEqual(len(parsed["detected_fields"]), 5)

    def test_wb_auto_and_adl_a_are_not_the_shooting_mode(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.norm_detection("AUTO", 0.99, 0.710, 0.700),
                self.norm_detection("A", 0.95, 0.620, 0.700),
                self.norm_detection("NORM", 0.90, 0.300, 0.700),
            ]
        )
        self.assertIsNone(parsed["mode"])

    def test_mode_letter_must_be_in_the_top_left_region(self):
        top_left = MetadataReader.extract_metadata(
            [self.norm_detection("A", 0.92, 0.12, 0.10)]
        )
        self.assertEqual(top_left["mode"], "Aperture Priority")

        top_right_icon = MetadataReader.extract_metadata(
            [self.norm_detection("S", 0.92, 0.70, 0.10)]
        )
        self.assertIsNone(top_right_icon["mode"])

    def test_auto_mode_in_the_mode_position_is_still_recognised(self):
        parsed = MetadataReader.extract_metadata(
            [self.norm_detection("AUTO", 0.93, 0.20, 0.10)]
        )
        self.assertEqual(parsed["mode"], "Auto")

    def test_flash_compensation_alone_is_not_exposure_compensation(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.norm_detection("ISO", 0.82, 0.810, 0.680),
                self.norm_detection("1000", 0.90, 0.810, 0.735),
                self.norm_detection("-3.0", 0.90, 0.720, 0.860),
            ]
        )
        self.assertIsNone(parsed["exposure_compensation"])

    def test_single_exposure_value_aligned_with_iso_is_accepted(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.norm_detection("ISO", 0.82, 0.810, 0.680),
                self.norm_detection("1000", 0.90, 0.810, 0.735),
                self.norm_detection("-1.7", 0.90, 0.800, 0.860),
            ]
        )
        self.assertEqual(parsed["exposure_compensation"], "-1.7 EV")

    def test_compensation_pair_prefers_the_right_hand_cell(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.norm_detection("-3.0", 0.90, 0.720, 0.860),
                self.norm_detection("-1.7", 0.80, 0.800, 0.860),
            ]
        )
        self.assertEqual(parsed["exposure_compensation"], "-1.7 EV")

    def test_signed_value_elsewhere_is_not_exposure_compensation(self):
        parsed = MetadataReader.extract_metadata(
            [self.norm_detection("-1.7", 0.99, 0.300, 0.860)]
        )
        self.assertIsNone(parsed["exposure_compensation"])

    def test_icon_fused_compensation_values_are_recognised(self):
        # Real RapidOCR output from the supplied screenshot can fuse the
        # graphic icons with the numbers.
        parsed = MetadataReader.extract_metadata(
            [
                self.norm_detection("纽-3.0", 0.86, 0.780, 0.826),
                self.norm_detection("2-1.7", 0.88, 0.922, 0.824),
            ]
        )
        self.assertEqual(parsed["exposure_compensation"], "-1.7 EV")

    def test_signed_value_inside_a_long_text_line_is_not_compensation(self):
        parsed = MetadataReader.extract_metadata(
            [self.norm_detection("flash compensation -3.0", 0.99, 0.800, 0.860)]
        )
        self.assertIsNone(parsed["exposure_compensation"])

    def test_scan_ocrs_the_full_frame_once_and_keeps_top_positions(self):
        calls = []

        def engine(image):
            calls.append(image.shape)
            height, width = image.shape[:2]
            box = [
                [width * 0.10, height * 0.05],
                [width * 0.20, height * 0.05],
                [width * 0.20, height * 0.15],
                [width * 0.10, height * 0.15],
            ]
            return ([[box, "M", 0.98]], 0.0)

        reader = MetadataReader(ocr_engine=engine)
        result = reader.scan(np.zeros((720, 1280, 3), dtype=np.uint8))

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], (900, 1600, 3))
        self.assertEqual(result["mode"], "Manual")

    def test_all_fields_are_parsed(self):
        detections = [
            self.detection("M", 0.95, 10, 20),
            self.detection("1/250", 0.93, 100, 200),
            self.detection("F5.6", 0.9, 200, 200),
            self.detection("ISO 800", 0.88, 300, 200),
            self.detection("+0.3 EV", 0.85, 400, 200),
        ]
        parsed = MetadataReader.extract_metadata(detections)
        self.assertEqual(parsed["mode"], "Manual")
        self.assertEqual(parsed["shutter_speed"], "1/250")
        self.assertEqual(parsed["aperture"], "f/5.6")
        self.assertEqual(parsed["iso"], 800)
        self.assertEqual(parsed["exposure_compensation"], "+0.3 EV")
        self.assertEqual(len(parsed["detected_fields"]), 5)

    def test_combined_tokens_are_parsed(self):
        detections = [
            self.detection("M 1 / 320 F4 ISO1600 +0.7EV", 0.8, 300, 400),
        ]
        parsed = MetadataReader.extract_metadata(detections)
        self.assertEqual(parsed["shutter_speed"], "1/320")
        self.assertEqual(parsed["aperture"], "f/4")
        self.assertEqual(parsed["iso"], 1600)
        self.assertEqual(parsed["exposure_compensation"], "+0.7 EV")

    def test_missing_values_stay_none(self):
        parsed = MetadataReader.extract_metadata([])
        for field in (
            "mode",
            "shutter_speed",
            "aperture",
            "iso",
            "exposure_compensation",
        ):
            self.assertIsNone(parsed[field])
        self.assertEqual(parsed["detected_fields"], [])
        self.assertEqual(len(parsed["missing_fields"]), 5)

    def test_iso_is_not_invented_without_a_label(self):
        parsed = MetadataReader.extract_metadata(
            [self.detection("800", 0.99, 500, 200)]
        )
        self.assertIsNone(parsed["iso"])

    def test_decimals_are_not_invented_as_exposure_compensation(self):
        parsed = MetadataReader.extract_metadata(
            [self.detection("0.3", 0.99, 500, 200)]
        )
        self.assertIsNone(parsed["exposure_compensation"])

    def test_aperture_decimal_is_not_a_shutter_speed(self):
        parsed = MetadataReader.extract_metadata(
            [self.detection("2.8", 0.99, 500, 200)]
        )
        self.assertIsNone(parsed["shutter_speed"])

    def test_separate_iso_label_and_value(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.detection("ISO", 0.8, 100, 200),
                self.detection("640", 0.9, 160, 200),
            ]
        )
        self.assertEqual(parsed["iso"], 640)

    def test_far_away_number_is_not_iso(self):
        parsed = MetadataReader.extract_metadata(
            [
                self.detection("ISO", 0.8, 10, 200),
                self.detection("640", 0.9, 1100, 200),
            ]
        )
        self.assertIsNone(parsed["iso"])

    def test_full_second_shutter_requires_quote(self):
        parsed = MetadataReader.extract_metadata(
            [self.detection('2.5"', 0.9, 100, 200)]
        )
        self.assertEqual(parsed["shutter_speed"], '2.5"')


class AICoordinatorFormattingTests(unittest.TestCase):
    def test_no_confirmation_is_reported_unavailable(self):
        text = AICoordinator._format_metadata(None)
        self.assertIn("UNAVAILABLE", text)
        self.assertIn("Do not assume or invent", text)

    def test_confirmed_scan_with_no_values_is_reported_unavailable(self):
        text = AICoordinator._format_metadata(
            {
                "mode": None,
                "shutter_speed": None,
                "aperture": None,
                "iso": None,
                "exposure_compensation": None,
                "field_confidence": {},
            }
        )
        self.assertIn("UNAVAILABLE", text)

    def test_confirmed_values_are_formatted(self):
        text = AICoordinator._format_metadata(
            {
                "mode": "Manual",
                "shutter_speed": "1/250",
                "aperture": "f/2.8",
                "iso": 800,
                "exposure_compensation": "+0.3 EV",
                "field_confidence": {"iso": 0.9},
            }
        )
        self.assertIn("Shutter speed: 1/250", text)
        self.assertIn("ISO: 800", text)
        self.assertIn("0.90", text)


class FakeDetailedClient:
    model = PRIMARY_MODEL
    fallback_model = FALLBACK_MODEL
    api_key_configured = True

    def __init__(self):
        self.calls = []

    def chat_detailed(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return {
            "answer": "Fallback answer.",
            "model": self.fallback_model,
            "primary_model": self.model,
            "fallback_model": self.fallback_model,
            "fallback_used": True,
            "fallback_reason": "HTTP 503",
            "image_attached": True,
            "image_fallback": False,
            "notice": "Mistral was unavailable, so Nemotron answered.",
        }


class AICoordinatorFallbackTests(unittest.TestCase):
    def test_ask_reports_the_answering_model_and_fallback_state(self):
        client = FakeDetailedClient()
        with tempfile.TemporaryDirectory() as directory:
            coordinator = AICoordinator(
                client=client, knowledge_base=KnowledgeBase(directory)
            )
            result = coordinator.ask(
                "How do I freeze a bird in flight?",
                image=b"jpeg-bytes",
                camera_metadata=None,
            )
            status = coordinator.status()

        self.assertEqual(result["model"], FALLBACK_MODEL)
        self.assertEqual(result["primary_model"], PRIMARY_MODEL)
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["fallback_model"], FALLBACK_MODEL)
        self.assertEqual(status["fallback_model"], FALLBACK_MODEL)
        self.assertTrue(status["fallback_enabled"])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["image"], b"jpeg-bytes")


class KnowledgeBaseTests(unittest.TestCase):
    def test_empty_directory_never_crashes(self):
        with tempfile.TemporaryDirectory() as directory:
            kb = KnowledgeBase(directory)
            self.assertFalse(kb.status()["available"])
            context = kb.build_context("bird in flight")
            self.assertIn("No local photography reference notes", context)

    def test_markdown_notes_are_used(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "notes.md").write_text(
                "Bird photography benefits from a fast shutter speed.", encoding="utf-8"
            )
            kb = KnowledgeBase(directory)
            self.assertTrue(kb.status()["available"])
            self.assertIn("fast shutter speed", kb.build_context("bird shutter"))


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.ok = 200 <= status_code < 300

    def json(self):
        if self._payload is None:
            raise ValueError("No JSON")
        return self._payload


class NVIDIAClientTests(unittest.TestCase):
    def make_client(self, post, **kwargs):
        options = {
            "api_key": "sk-test-secret",
            "base_url": "https://integrate.api.nvidia.com/v1",
            "http_post": post,
            "fallback_model": FALLBACK_MODEL,
        }
        options.update(kwargs)
        return NVIDIAClient(**options)

    def test_endpoint_normalization(self):
        client = NVIDIAClient(
            api_key="sk-test-secret",
            base_url="https://integrate.api.nvidia.com/v1",
            http_post=lambda *a, **k: FakeResponse(200, {"choices": []}),
        )
        self.assertEqual(
            client.endpoint,
            "https://integrate.api.nvidia.com/v1/chat/completions",
        )
        full = NVIDIAClient(
            api_key="sk-test-secret",
            base_url="https://x/v1/chat/completions",
            http_post=lambda *a, **k: FakeResponse(200, {"choices": []}),
        )
        self.assertEqual(full.endpoint, "https://x/v1/chat/completions")

    def test_missing_api_key_is_rejected(self):
        with self.assertRaises(ValueError):
            NVIDIAClient(api_key="", http_post=lambda *a, **k: None)

    def test_image_payload_and_text_response(self):
        captured = {}

        def post(url, headers, json, timeout):
            captured.update({"url": url, "headers": headers, "json": json})
            return FakeResponse(
                200,
                {"choices": [{"message": {"content": "  Good answer.  "}}]},
            )

        client = self.make_client(post)
        result = client.chat_detailed(
            "Question", system_prompt="System", image=b"jpeg-bytes"
        )
        self.assertEqual(result["answer"], "Good answer.")
        self.assertTrue(result["image_attached"])
        self.assertFalse(result["fallback_used"])
        self.assertEqual(result["model"], PRIMARY_MODEL)
        user_parts = captured["json"]["messages"][-1]["content"]
        self.assertEqual(user_parts[0]["type"], "text")
        self.assertTrue(user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test-secret")

    def test_primary_failure_uses_nemotron_fallback(self):
        responses = [
            FakeResponse(
                503, {"error": {"message": "Mistral is temporarily unavailable"}}
            ),
            FakeResponse(
                200, {"choices": [{"message": {"content": "Fallback answer."}}]}
            ),
        ]
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return responses.pop(0)

        client = self.make_client(
            post, fallback_max_tokens=8192, fallback_reasoning_budget=4096
        )
        result = client.chat_detailed("Question", image=b"jpeg-bytes")

        self.assertEqual(result["answer"], "Fallback answer.")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["model"], FALLBACK_MODEL)
        self.assertEqual(result["primary_model"], PRIMARY_MODEL)
        self.assertEqual(result["fallback_model"], FALLBACK_MODEL)
        self.assertTrue(result["image_attached"])
        self.assertIn("fallback", result["notice"].lower())
        self.assertEqual(len(calls), 2)

        payload = calls[1]
        self.assertEqual(payload["model"], FALLBACK_MODEL)
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertEqual(payload["reasoning_budget"], 4096)
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("chat_template_kwargs", payload)
        content = payload["messages"][-1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_auth_failure_does_not_trigger_fallback(self):
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return FakeResponse(401, {"error": {"message": "Invalid key"}})

        client = self.make_client(post)
        with self.assertRaises(NVIDIAAPIError):
            client.chat_detailed("Question")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], PRIMARY_MODEL)

    def test_image_rejection_without_fallback_retries_text_only(self):
        responses = [
            FakeResponse(
                400,
                {"error": {"message": "Model does not support image input"}},
            ),
            FakeResponse(
                200, {"choices": [{"message": {"content": "Text only answer."}}]}
            ),
        ]
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return responses.pop(0)

        client = self.make_client(post, fallback_model="")
        result = client.chat_detailed("Question", image=b"jpeg-bytes")

        self.assertEqual(result["answer"], "Text only answer.")
        self.assertFalse(result["image_attached"])
        self.assertTrue(result["image_fallback"])
        self.assertFalse(result["fallback_used"])
        self.assertIsNotNone(result["notice"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["model"], PRIMARY_MODEL)
        self.assertIsInstance(calls[1]["messages"][-1]["content"], str)

    def test_primary_image_rejection_uses_fallback_with_image(self):
        responses = [
            FakeResponse(
                400,
                {"error": {"message": "Model does not support image input"}},
            ),
            FakeResponse(
                200, {"choices": [{"message": {"content": "Vision fallback."}}]}
            ),
        ]
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return responses.pop(0)

        client = self.make_client(post)
        result = client.chat_detailed("Question", image=b"jpeg-bytes")

        self.assertTrue(result["fallback_used"])
        self.assertTrue(result["image_attached"])
        self.assertFalse(result["image_fallback"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["model"], FALLBACK_MODEL)
        self.assertIsInstance(calls[1]["messages"][-1]["content"], list)

    def test_fallback_image_rejection_retries_text_only(self):
        responses = [
            FakeResponse(
                400, {"error": {"message": "image input is not supported"}}
            ),
            FakeResponse(
                400, {"error": {"message": "image input is not supported"}}
            ),
            FakeResponse(
                200, {"choices": [{"message": {"content": "Text fallback."}}]}
            ),
        ]
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return responses.pop(0)

        client = self.make_client(post)
        result = client.chat_detailed("Question", image=b"jpeg-bytes")

        self.assertEqual(result["answer"], "Text fallback.")
        self.assertTrue(result["fallback_used"])
        self.assertFalse(result["image_attached"])
        self.assertTrue(result["image_fallback"])
        self.assertIn("frame", result["notice"].lower())
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[2]["model"], FALLBACK_MODEL)
        self.assertIsInstance(calls[2]["messages"][-1]["content"], str)

    def test_text_only_question_uses_fallback(self):
        responses = [
            FakeResponse(500, {"error": {"message": "primary down"}}),
            FakeResponse(
                200, {"choices": [{"message": {"content": "Fallback text."}}]}
            ),
        ]
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return responses.pop(0)

        client = self.make_client(post)
        result = client.chat_detailed("Question")

        self.assertTrue(result["fallback_used"])
        self.assertFalse(result["image_attached"])
        self.assertIsInstance(calls[1]["messages"][-1]["content"], str)

    def test_both_models_failing_does_not_expose_the_api_key(self):
        responses = [
            FakeResponse(
                500, {"error": {"message": "Mistral down with sk-test-secret"}}
            ),
            FakeResponse(
                429, {"error": {"message": "Fallback limited sk-test-secret"}}
            ),
        ]

        def post(url, headers, json, timeout):
            return responses.pop(0)

        client = self.make_client(post)
        with self.assertRaises(NVIDIAAPIError) as raised:
            client.chat_detailed("Question")

        message = str(raised.exception)
        self.assertIn("Mistral Large 4", message)
        self.assertIn("Nemotron 3 Nano Omni", message)
        self.assertNotIn("sk-test-secret", message)
        self.assertNotIn("sk-test-secret", raised.exception.provider_detail or "")

    def test_fallback_can_be_disabled(self):
        calls = []

        def post(url, headers, json, timeout):
            calls.append(json)
            return FakeResponse(503, {"error": {"message": "primary down"}})

        client = self.make_client(post, fallback_model="")
        with self.assertRaises(NVIDIAAPIError):
            client.chat_detailed("Question")
        self.assertEqual(len(calls), 1)

    def test_provider_detail_never_exposes_the_api_key(self):
        def post(url, headers, json, timeout):
            return FakeResponse(
                401,
                {"error": {"message": "Invalid key sk-test-secret supplied"}},
            )

        client = self.make_client(post)
        with self.assertRaises(NVIDIAAPIError) as raised:
            client.chat_detailed("Question")
        self.assertNotIn("sk-test-secret", str(raised.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
