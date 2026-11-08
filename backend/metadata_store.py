"""Thread-safe state for manual OCR scans and explicit user confirmation.

State machine::

    waiting -> scanning -> review -> confirmed
                       \\-> failed

Starting a new scan always clears the previous candidate and confirmation.
Only the most recent scan ID can be confirmed.
"""

from __future__ import annotations

import copy
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

try:  # support both "python app.py" and "python -m backend.app"
    from .metadata_reader import FIELDS
except ImportError:  # pragma: no cover
    from metadata_reader import FIELDS

CAMERA_NAME = "Nikon D5200"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_values() -> dict[str, None]:
    return {field: None for field in FIELDS}


class ScanError(RuntimeError):
    """A manual scan could not be completed."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


class MetadataStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()

        self._counter = 0
        self._scan_id: str | None = None
        self._status = "waiting"
        self._candidate: dict[str, Any] | None = None
        self._confirmed: dict[str, Any] | None = None
        self._confirmed_at: str | None = None
        self._error: str | None = None
        self._updated_at: str | None = None

    # ------------------------------------------------------------------
    # Scan / confirm / reset
    # ------------------------------------------------------------------

    def run_scan(self, read_once: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run one caller-supplied scan function while holding the scan lock.

        ``read_once`` is responsible for taking one frame from the shared
        camera and running one OCR pass.  This store never touches the camera.
        """

        with self._scan_lock:
            with self._lock:
                self._counter += 1
                self._scan_id = f"scan-{self._counter}-{uuid.uuid4().hex[:8]}"
                self._status = "scanning"
                self._candidate = None
                # A new scan immediately invalidates an earlier confirmation.
                self._confirmed = None
                self._confirmed_at = None
                self._error = None
                self._updated_at = _utc_now()

            try:
                raw_result = read_once()
                candidate = self._normalize_candidate(raw_result)
            except Exception as error:  # noqa: BLE001 - surfaced as API state
                status_code = error.status_code if isinstance(error, ScanError) else 500
                user_message = self._safe_error_message(error)
                with self._lock:
                    self._status = "failed"
                    self._candidate = None
                    self._error = user_message
                    self._updated_at = _utc_now()
                if isinstance(error, ScanError):
                    raise
                raise ScanError(user_message, status_code) from error

            with self._lock:
                self._candidate = candidate
                self._status = "review"
                self._error = None
                self._updated_at = _utc_now()
                return self._snapshot_locked()

    def confirm(self, scan_id: str | None) -> dict[str, Any]:
        if not isinstance(scan_id, str) or not scan_id.strip():
            raise ScanError("A scan_id from the latest scan is required.", 400)

        with self._lock:
            if self._scan_id is None:
                raise ScanError("No camera settings have been scanned yet.", 409)
            if scan_id != self._scan_id:
                raise ScanError(
                    "That scan is no longer current. Read the camera settings again.",
                    409,
                )
            if self._status == "scanning":
                raise ScanError("The current scan has not finished yet.", 409)
            if self._status == "failed" or self._candidate is None:
                raise ScanError(
                    "The latest scan failed; read the camera settings again.", 409
                )

            if self._status != "confirmed":
                self._confirmed = copy.deepcopy(self._candidate)
                self._confirmed_at = _utc_now()
                self._status = "confirmed"
                self._updated_at = self._confirmed_at

            return self._snapshot_locked()

    def reset(self) -> dict[str, Any]:
        # Wait for an in-flight scan, then clear all visible readings.
        with self._scan_lock:
            with self._lock:
                self._scan_id = None
                self._status = "waiting"
                self._candidate = None
                self._confirmed = None
                self._confirmed_at = None
                self._error = None
                self._updated_at = _utc_now()
                return self._snapshot_locked()

    # ------------------------------------------------------------------
    # Read-only access
    # ------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return cached state only. This never triggers OCR."""

        with self._lock:
            return self._snapshot_locked()

    def confirmed_metadata(self) -> dict[str, Any] | None:
        """Return metadata for the AI only when the user has confirmed it."""

        with self._lock:
            if self._status != "confirmed" or self._confirmed is None:
                return None
            confirmed = copy.deepcopy(self._confirmed)
            scan_id = self._scan_id
            confirmed_at = self._confirmed_at
        return {
            "camera": CAMERA_NAME,
            **{field: confirmed["values"].get(field) for field in FIELDS},
            "field_confidence": dict(confirmed.get("field_confidence", {})),
            "scan_id": scan_id,
            "confirmed_at": confirmed_at,
            "source": "user-confirmed manual OCR scan",
        }

    @property
    def has_confirmed(self) -> bool:
        with self._lock:
            return self._status == "confirmed" and self._confirmed is not None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_candidate(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            raise ScanError("OCR returned an unexpected result.", 500)

        values = {}
        for field in FIELDS:
            value = result.get(field)
            values[field] = value if value is not None else None

        confidence = {}
        raw_confidence = result.get("field_confidence")
        if isinstance(raw_confidence, dict):
            for field in FIELDS:
                value = raw_confidence.get(field)
                if isinstance(value, (int, float)):
                    confidence[field] = round(float(value), 3)

        raw_text = result.get("raw_text")
        if not isinstance(raw_text, list):
            raw_text = []

        return {
            "values": values,
            "field_confidence": confidence,
            "raw_text": [str(item) for item in raw_text][:200],
            "detected_fields": [field for field in FIELDS if values[field] is not None],
            "missing_fields": [field for field in FIELDS if values[field] is None],
        }

    def _snapshot_locked(self) -> dict[str, Any]:
        source = "none"
        values = _empty_values()
        confidence: dict[str, float] = {}
        raw_text: list[str] = []

        if self._status == "confirmed" and self._confirmed is not None:
            source = "confirmed"
            values = dict(self._confirmed["values"])
            confidence = dict(self._confirmed.get("field_confidence", {}))
            raw_text = list(self._confirmed.get("raw_text", []))
        elif self._candidate is not None:
            source = "candidate"
            values = dict(self._candidate["values"])
            confidence = dict(self._candidate.get("field_confidence", {}))
            raw_text = list(self._candidate.get("raw_text", []))

        confirmed_values = None
        if self._confirmed is not None:
            confirmed_values = dict(self._confirmed["values"])

        return {
            "camera": CAMERA_NAME,
            "status": self._status,
            "scan_id": self._scan_id,
            "values": values,
            "values_source": source,
            "field_confidence": confidence,
            "raw_text": raw_text,
            "detected_fields": [field for field in FIELDS if values[field] is not None],
            "missing_fields": [field for field in FIELDS if values[field] is None],
            "confirmed": self._status == "confirmed",
            "confirmed_values": confirmed_values,
            "confirmed_at": self._confirmed_at,
            "error": self._error,
            "updated_at": self._updated_at,
        }

    @staticmethod
    def _safe_error_message(error: Exception) -> str:
        if isinstance(error, ScanError):
            message = str(error)
        else:
            message = f"OCR scan failed: {type(error).__name__}: {error}"
        message = " ".join(message.split())
        return message[:300] or "The manual scan failed."
