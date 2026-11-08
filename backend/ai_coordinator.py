"""Coordinates the question, confirmed camera settings, frame and local notes."""

from __future__ import annotations

from typing import Any, Optional

try:  # support both launch modes
    from .ai_client import NVIDIAClient
    from .config import LOCAL_QWEN_V2_STATUS
    from .knowledge_base import KnowledgeBase
except ImportError:  # pragma: no cover
    from ai_client import NVIDIAClient
    from config import LOCAL_QWEN_V2_STATUS
    from knowledge_base import KnowledgeBase

FIELD_LABELS = {
    "mode": "Shooting mode",
    "shutter_speed": "Shutter speed",
    "aperture": "Aperture",
    "iso": "ISO",
    "exposure_compensation": "Exposure compensation",
}

SYSTEM_PROMPT = """You are Nikon AI, a careful photography assistant for a Nikon D5200.

Rules:
1. The only current camera settings you may treat as real are the ones the
   photographer explicitly confirmed after a manual OCR scan. If no confirmed
   settings are supplied, say that the current settings are unavailable and do
   not guess them.
2. A value marked NOT DETECTED is unknown. Never fill it in with an assumption.
3. If a camera frame is supplied, inspect only what is visibly present. Never
   invent scene details, subject matter, or settings that cannot be read.
4. Distinguish general photographic guidance from verified D5200-specific
   facts. Use local reference notes for D5200-specific claims.
5. Recommendations are advisory. You cannot change the camera, and you must
   never claim or imply that you changed shutter speed, aperture, ISO, mode, or
   exposure compensation.
6. Explain the most useful first adjustment and its trade-offs. Give practical
   starting values only when they are appropriate.
"""


class AICoordinator:
    def __init__(
        self,
        *,
        client: Optional[NVIDIAClient] = None,
        knowledge_base: Optional[KnowledgeBase] = None,
    ) -> None:
        self.client = client or NVIDIAClient()
        self.knowledge_base = knowledge_base or KnowledgeBase()

    @staticmethod
    def _format_metadata(metadata: Optional[dict[str, Any]]) -> str:
        if not metadata:
            return (
                "Current camera settings: UNAVAILABLE. The photographer has not "
                "confirmed a manual camera-settings reading for this conversation. "
                "Do not assume or invent mode, shutter speed, aperture, ISO, or "
                "exposure compensation."
            )

        if all(metadata.get(field) is None for field in FIELD_LABELS):
            return (
                "Current camera settings: UNAVAILABLE. The photographer confirmed a "
                "manual scan, but none of the five settings could be read. Do not "
                "assume or invent mode, shutter speed, aperture, ISO, or exposure "
                "compensation."
            )

        lines = [
            "User-confirmed Nikon D5200 settings from the latest manual single-frame scan:"
        ]
        confidence = metadata.get("field_confidence", {})
        for key, label in FIELD_LABELS.items():
            value = metadata.get(key)
            if value is None:
                lines.append(f"- {label}: NOT DETECTED (unknown; do not infer)")
                continue
            score = confidence.get(key)
            suffix = (
                f" (OCR confidence {score:.2f})"
                if isinstance(score, (int, float))
                else ""
            )
            lines.append(f"- {label}: {value}{suffix}")

        lines.append(
            "These are the only settings you may describe as current. The "
            "photographer confirmed them; recommendations remain advisory."
        )
        return "\n".join(lines)

    def ask(
        self,
        question: str,
        *,
        image: Any = None,
        camera_metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please provide a photography question.")

        references = self.knowledge_base.build_context(question)
        metadata_context = self._format_metadata(camera_metadata)

        prompt = f"""Photographer's question:
{question.strip()}

{metadata_context}

Relevant local Nikon reference notes:
{references}

Answer the question using the confirmed settings and the camera frame when
available. Start with the single most useful adjustment and explain why, then
mention the main trade-off. If the current settings are unavailable or a
needed value was NOT DETECTED, say so plainly. Never claim that you changed the
camera.
"""

        if hasattr(self.client, "chat_detailed"):
            detailed = self.client.chat_detailed(
                prompt,
                system_prompt=SYSTEM_PROMPT,
                image=image,
                max_tokens=1400,
                temperature=(
                    0.6 if "nemotron" in getattr(self.client, "model", "").lower() else 0.3
                ),
            )
            answer = detailed["answer"]
            image_attached = bool(detailed.get("image_attached"))
            notice = detailed.get("notice")
            model = detailed.get("model", getattr(self.client, "model", "unknown"))
            primary_model = detailed.get(
                "primary_model", getattr(self.client, "model", None)
            )
            fallback_used = bool(detailed.get("fallback_used"))
            fallback_model = detailed.get("fallback_model")
            fallback_reason = detailed.get("fallback_reason")
        else:  # simple test doubles / alternate clients
            answer = self.client.chat(
                prompt,
                system_prompt=SYSTEM_PROMPT,
                image=image,
                max_tokens=1400,
                temperature=0.3,
            )
            image_attached = image is not None
            notice = None
            model = getattr(self.client, "model", "unknown")
            primary_model = getattr(self.client, "model", None)
            fallback_used = False
            fallback_model = getattr(self.client, "fallback_model", None) or None
            fallback_reason = None

        return {
            "success": True,
            "model": model,
            "primary_model": primary_model,
            "fallback_used": fallback_used,
            "fallback_model": fallback_model,
            "fallback_reason": fallback_reason,
            "answer": answer,
            "image_analysis": image_attached,
            "camera_metadata_used": camera_metadata is not None,
            "settings_confirmed": camera_metadata is not None,
            "knowledge_base_used": self.knowledge_base.status()["available"],
            "advisory_only": True,
            "notice": notice,
        }

    def status(self) -> dict[str, Any]:
        fallback_model = getattr(self.client, "fallback_model", None) or None
        return {
            "cloud_model": self.client.model,
            "cloud_model_ready": True,
            "fallback_model": fallback_model,
            "fallback_enabled": fallback_model is not None,
            "api_key_configured": bool(
                getattr(self.client, "api_key_configured", True)
            ),
            "local_qwen_v2": LOCAL_QWEN_V2_STATUS,
            "knowledge_base": self.knowledge_base.status(),
        }
