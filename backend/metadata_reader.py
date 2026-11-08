"""One-shot OCR reading of the Nikon D5200 shooting-information display.

This module never opens a camera and never starts a worker.  The application
supplies exactly one frame from the shared :class:`CameraManager`; RapidOCR
runs one pass over that frame and the parsed values are returned to the caller.

Unreadable fields are returned as ``None``.  They are never guessed.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

FIELDS = (
    "mode",
    "shutter_speed",
    "aperture",
    "iso",
    "exposure_compensation",
)

MODE_NAMES = {
    "M": "Manual",
    "A": "Aperture Priority",
    "S": "Shutter Priority",
    "P": "Program",
    "AUTO": "Auto",
    "MANUAL": "Manual",
    "APERTURE": "Aperture Priority",
    "SHUTTER": "Shutter Priority",
    "PROGRAM": "Program",
}

# Conservative thresholds: a wrong setting is worse than "NOT DETECTED".
MODE_MIN_CONFIDENCE = 0.60
SHUTTER_MIN_CONFIDENCE = 0.55
APERTURE_MIN_CONFIDENCE = 0.55
ISO_MIN_CONFIDENCE = 0.50
EXPOSURE_MIN_CONFIDENCE = 0.55

# On the Nikon D5200 information display the shooting mode is the large
# letter in the top-left corner (M, A, S, P or AUTO).  The bottom rows also
# contain words such as "AUTO" (white balance) and a single "A" (Active D-
# Lighting), so a mode candidate must be found in this top-left region.
MODE_REGION_X_MAX = 0.55
MODE_REGION_Y_MAX = 0.40

# The exposure-compensation cell is the right-most cell of the lower status
# rows and sits directly below the ISO cell.  These bounds keep the fallback
# away from the top dial area.
LOWER_REGION_Y_MIN = 0.50
EXPOSURE_REGION_X_MIN = 0.60


class MetadataReader:
    """Runs RapidOCR once for a single supplied frame."""

    # OCR the whole information display: the shutter and aperture dials are
    # in the upper half, so cropping to the bottom rows hid them completely.
    FRAME_SCALE = 1.25

    def __init__(self, ocr_engine: Any | None = None) -> None:
        if ocr_engine is None:
            # Imported lazily so the Flask application can start and report a
            # useful status even if the OCR engine has not been installed.
            from rapidocr_onnxruntime import RapidOCR

            print("[OCR] Initializing RapidOCR (manual one-shot mode)...")
            ocr_engine = RapidOCR()
            print("[OCR] Engine ready.")
        self._engine = ocr_engine

    def read_text(self, frame) -> list[dict[str, Any]]:
        """OCR the full Nikon information display of one frame, once."""

        if frame is None:
            return []
        if getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 2 or frame.shape[1] < 2:
            raise ValueError("The supplied frame is not a valid colour image.")

        import cv2

        height, width = frame.shape[:2]
        if frame.size == 0:
            return []

        enlarged = cv2.resize(
            frame,
            None,
            fx=self.FRAME_SCALE,
            fy=self.FRAME_SCALE,
            interpolation=cv2.INTER_CUBIC,
        )

        # Exactly one OCR engine invocation per call, over the full display.
        raw_output = self._engine(enlarged)

        # rapidocr-onnxruntime returns (result, elapsed); tolerate newer
        # wrappers that may return the result list directly.
        result = raw_output[0] if isinstance(raw_output, tuple) else raw_output
        detections: list[dict[str, Any]] = []

        for item in result or []:
            if not item or len(item) < 3:
                continue
            box, text, score = item[0], item[1], item[2]
            if not box or len(box) < 1:
                continue
            clean_text = str(text).strip()
            if not clean_text:
                continue
            try:
                confidence = float(score)
            except (TypeError, ValueError):
                continue

            original_box = [
                [float(point[0]) / self.FRAME_SCALE, float(point[1]) / self.FRAME_SCALE]
                for point in box
            ]
            detections.append(
                {
                    "text": clean_text,
                    "confidence": max(0.0, min(1.0, confidence)),
                    "position": self._position(
                        original_box, frame_width=width, frame_height=height
                    ),
                }
            )

        return detections

    @staticmethod
    def _position(
        box: Iterable[Iterable[float]],
        *,
        frame_width: float | None = None,
        frame_height: float | None = None,
    ) -> dict[str, float]:
        points = [[float(p[0]), float(p[1])] for p in box]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        position = {
            "center_x": center_x,
            "center_y": center_y,
            "left": min(xs),
            "right": max(xs),
            "top": min(ys),
            "bottom": max(ys),
        }
        # Normalised coordinates let the parsers distinguish the top-left
        # shooting-mode letter from identically-spelled labels in the lower
        # status rows without hard-coding a capture resolution.
        if frame_width and frame_height:
            position["nx"] = center_x / float(frame_width)
            position["ny"] = center_y / float(frame_height)
        return position

    def scan(self, frame) -> dict[str, Any]:
        """OCR and parse one frame. This is the only public scan entry point."""

        detections = self.read_text(frame)
        return self.extract_metadata(detections)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def extract_metadata(detections: list[dict[str, Any]]) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "camera": "Nikon D5200",
            **{field: None for field in FIELDS},
            "field_confidence": {},
            "raw_text": [str(d.get("text", "")) for d in detections],
            "detected_fields": [],
            "missing_fields": [],
        }

        mode = MetadataReader._parse_mode(detections)
        shutter = MetadataReader._parse_shutter(detections)
        aperture = MetadataReader._parse_aperture(detections)
        iso = MetadataReader._parse_iso(detections)
        exposure = MetadataReader._parse_exposure_compensation(detections)

        for field, parsed in (
            ("mode", mode),
            ("shutter_speed", shutter),
            ("aperture", aperture),
            ("iso", iso),
            ("exposure_compensation", exposure),
        ):
            if parsed is not None:
                value, confidence = parsed
                metadata[field] = value
                metadata["field_confidence"][field] = round(confidence, 3)

        metadata["detected_fields"] = [
            field for field in FIELDS if metadata[field] is not None
        ]
        metadata["missing_fields"] = [
            field for field in FIELDS if metadata[field] is None
        ]
        return metadata

    @staticmethod
    def _parse_mode(detections):
        candidates = []
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < MODE_MIN_CONFIDENCE:
                continue

            token = re.sub(r"[^A-Z]", "", str(detection.get("text", "")).upper())
            if token not in MODE_NAMES:
                continue

            position = detection.get("position") or {}
            nx = position.get("nx")
            ny = position.get("ny")
            # Position is required for this field.  Without it an "AUTO"
            # white-balance value or the single "A" of Active D-Lighting
            # would be reported as the shooting mode.
            if nx is None or ny is None:
                continue
            if nx > MODE_REGION_X_MAX or ny > MODE_REGION_Y_MAX:
                continue

            candidates.append((MODE_NAMES[token], confidence))

        if not candidates:
            return None

        # Prefer the strongest top-left candidate; the large mode letter is
        # normally the most confident detection in that area.
        return max(candidates, key=lambda item: item[1])

    @staticmethod
    def _parse_shutter(detections):
        candidates = []

        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < SHUTTER_MIN_CONFIDENCE:
                continue

            text = str(detection.get("text", "")).replace("\\", "/")
            text = text.replace("⁄", "/").replace("∕", "/").replace("″", '"')
            compact = re.sub(r"\s+", "", text).upper()

            fraction = re.search(r"(?<!\d)(1/\d{1,5})(?!\d)", compact)
            if fraction:
                candidates.append((fraction.group(1), confidence))
                continue

            if re.search(r"\bBULB\b", text.upper()):
                candidates.append(("BULB", confidence))
                continue
            if re.search(r"\bTIME\b", text.upper()):
                candidates.append(("TIME", confidence))
                continue

            # Full-second values must carry an explicit quote/second marker,
            # otherwise a decimal aperture could be mistaken for a shutter.
            seconds = re.fullmatch(r"(\d{1,2}(?:\.\d)?)\"", compact)
            if seconds:
                candidates.append((seconds.group(1) + '"', confidence))
                continue

            # Nikon also displays values such as 0"8 for 0.8 seconds.
            nikon_seconds = re.fullmatch(r"(\d)\"(\d)", compact)
            if nikon_seconds:
                candidates.append(
                    (f'{nikon_seconds.group(1)}.{nikon_seconds.group(2)}"', confidence)
                )

        if not candidates:
            return None
        return max(candidates, key=lambda item: item[1])

    @staticmethod
    def _parse_aperture(detections):
        candidates = []
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < APERTURE_MIN_CONFIDENCE:
                continue
            text = str(detection.get("text", "")).upper().replace(",", ".")
            match = re.search(r"(?<![A-Z0-9])F\s*/?\s*(\d{1,2}(?:\.\d)?)(?![\d.])", text)
            if match:
                candidates.append(("f/" + match.group(1), confidence))

        if not candidates:
            return None
        return max(candidates, key=lambda item: item[1])

    @staticmethod
    def _parse_iso(detections):
        candidates = []

        # Direct "ISO 800" / "ISO800" tokens.
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < ISO_MIN_CONFIDENCE:
                continue
            text = str(detection.get("text", "")).upper().replace(",", "")
            match = re.search(r"\bISO\s*[:=]?\s*(\d{2,5})\b", text)
            if match:
                value = int(match.group(1))
                if 50 <= value <= 25600:
                    candidates.append((value, confidence))

        if candidates:
            return max(candidates, key=lambda item: item[1])

        # Separate ISO label and value, accepted only when they are close
        # together on the display.  Without a label, a number is not ISO.
        labels = [
            detection
            for detection in detections
            if re.sub(r"[^A-Z]", "", str(detection.get("text", "")).upper()) == "ISO"
            and float(detection.get("confidence", 0.0)) >= 0.45
        ]
        if not labels:
            return None

        numbers = []
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < ISO_MIN_CONFIDENCE:
                continue
            token = re.sub(r"\s+", "", str(detection.get("text", "")))
            if re.fullmatch(r"\d{2,5}", token):
                value = int(token)
                if 50 <= value <= 25600:
                    numbers.append((value, confidence, detection.get("position", {})))

        if not numbers:
            return None

        best = None
        for label in labels:
            label_position = label.get("position", {})
            for value, confidence, position in numbers:
                if not position or not label_position:
                    continue
                dx = abs(position["center_x"] - label_position["center_x"])
                dy = abs(position["center_y"] - label_position["center_y"])
                if dx <= 240 and dy <= 140:
                    # The ISO value sits directly below its label.  The dial
                    # ring carries other valid ISO numbers, so proximity must
                    # outweigh raw OCR confidence.
                    distance = (dx / 240.0) ** 2 + (dy / 140.0) ** 2
                    pair_confidence = min(float(label["confidence"]), confidence)
                    score = pair_confidence * 0.25 - distance
                    if best is None or score > best[0]:
                        best = (score, value, pair_confidence)

        if best is None:
            return None
        return best[1], best[2]

    @staticmethod
    def _parse_exposure_compensation(detections):
        candidates = []

        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < EXPOSURE_MIN_CONFIDENCE:
                continue

            text = str(detection.get("text", "")).upper().replace(",", ".")
            text = text.replace("−", "-").replace("–", "-")
            compact = re.sub(r"\s+", "", text)

            # "+0.3 EV", "EV +0.3", "EV0.0", including when OCR groups
            # neighbouring display fields into one text box.
            match = re.search(r"([+-]?\d(?:\.\d)?)EV", compact)
            if not match:
                match = re.search(r"EV([+-]?\d(?:\.\d)?)", compact)
            if match:
                candidates.append((MetadataReader._format_ev(match.group(1)), confidence))

        if candidates:
            return max(candidates, key=lambda item: item[1])

        # Fallback: an EV/EXP label close to a decimal number.  This still
        # requires visible label evidence; no label means no reading.
        labels = [
            detection
            for detection in detections
            if re.search(r"\b(EV|EXP|COMP)\b", str(detection.get("text", "")).upper())
        ]
        if labels:
            numbers = []
            for detection in detections:
                confidence = float(detection.get("confidence", 0.0))
                if confidence < EXPOSURE_MIN_CONFIDENCE:
                    continue
                token = re.sub(r"\s+", "", str(detection.get("text", "")).replace(",", "."))
                if re.fullmatch(r"[+-]?\d(?:\.\d)?", token):
                    try:
                        if -5.0 <= float(token) <= 5.0:
                            numbers.append((token, confidence, detection.get("position", {})))
                    except ValueError:
                        continue

            best = None
            for label in labels:
                label_position = label.get("position", {})
                for token, confidence, position in numbers:
                    if not position or not label_position:
                        continue
                    dx = abs(position["center_x"] - label_position["center_x"])
                    dy = abs(position["center_y"] - label_position["center_y"])
                    if dx <= 240 and dy <= 140:
                        score = confidence + min(label["confidence"], confidence)
                        if best is None or score > best[0]:
                            best = (score, token, min(label["confidence"], confidence))

            if best is not None:
                return MetadataReader._format_ev(best[1]), best[2]

        # Nikon's information display often shows compensation as a graphic
        # (flash: lightning in a +/- box, exposure: +/- box) followed by a
        # bare signed number such as "-3.0" or "-1.7".  Those two cells sit
        # next to each other in the lower-right corner; only the right-hand
        # value is exposure compensation.  Never take a lone signed number
        # from anywhere else in the frame.
        signed = []
        for detection in detections:
            confidence = float(detection.get("confidence", 0.0))
            if confidence < EXPOSURE_MIN_CONFIDENCE:
                continue
            token = MetadataReader._signed_ev_token(str(detection.get("text", "")))
            if token is None:
                continue
            position = detection.get("position") or {}
            nx = position.get("nx")
            ny = position.get("ny")
            if nx is None or ny is None:
                continue
            signed.append((token, confidence, float(nx), float(ny)))

        if not signed:
            return None

        pairs = []
        for right in signed:
            token_r, confidence_r, nx_r, ny_r = right
            if nx_r < EXPOSURE_REGION_X_MIN or ny_r < LOWER_REGION_Y_MIN:
                continue
            for left in signed:
                if left is right:
                    continue
                _, _, nx_l, ny_l = left
                dx = nx_r - nx_l
                dy = abs(ny_r - ny_l)
                if 0.02 <= dx <= 0.20 and dy <= 0.03:
                    pairs.append(right)

        if pairs:
            value = max(pairs, key=lambda item: (item[3], item[2]))
            return MetadataReader._format_ev(value[0]), value[1]

        # A single visible compensation value is accepted only when it is
        # aligned below the lower ISO header/value cell.  A lone flash
        # compensation value sits about one cell to the left and is rejected.
        iso_anchors = []
        for detection in detections:
            position = detection.get("position") or {}
            nx = position.get("nx")
            ny = position.get("ny")
            if nx is None or ny is None or ny < LOWER_REGION_Y_MIN:
                continue
            if "ISO" in str(detection.get("text", "")).upper():
                iso_anchors.append((float(nx), float(ny)))

        best = None
        for token, confidence, nx, ny in signed:
            if nx < EXPOSURE_REGION_X_MIN or ny < LOWER_REGION_Y_MIN:
                continue
            for anchor_x, anchor_y in iso_anchors:
                if 0.03 <= ny - anchor_y <= 0.35 and abs(nx - anchor_x) <= 0.05:
                    score = confidence - abs(nx - anchor_x)
                    if best is None or score > best[0]:
                        best = (score, token, confidence)

        if best is None:
            return None
        return MetadataReader._format_ev(best[1]), best[2]

    @staticmethod
    def _signed_ev_token(text: str) -> str | None:
        """Return "+1.3" style tokens only; never plain numbers.

        OCR sometimes fuses the compensation icon with its value, producing
        tokens such as ``"2-1.7"`` or ``"细-3.0"``.  A single signed value
        inside a short token is still safe; long lines of text are not.
        """

        compact = re.sub(
            r"\s+", "", str(text).upper().replace(",", ".").replace("−", "-").replace("–", "-")
        )
        match = re.fullmatch(r"([+-]\d(?:\.\d)?)", compact)
        if match:
            return match.group(1)

        embedded = re.findall(r"([+-]\d(?:\.\d)?)", compact)
        if len(embedded) == 1 and len(compact) <= 10:
            return embedded[0]
        return None

    @staticmethod
    def _format_ev(token: str) -> str:
        return f"{token} EV"
