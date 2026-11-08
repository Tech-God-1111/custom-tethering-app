"""NVIDIA NIM chat client with an automatic model fallback.

Mistral Large is the primary model.  If it is unavailable, the same request is
retried once with Nemotron 3 Nano Omni (configurable through ``.env``).

The API key is loaded from ``backend/.env`` through :mod:`config`.  It is never
returned to the browser and is redacted from error messages.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Optional

import requests

try:  # support both launch modes
    from .config import (
        NVIDIA_API_KEY,
        NVIDIA_BASE_URL,
        NVIDIA_FALLBACK_MAX_TOKENS,
        NVIDIA_FALLBACK_MODEL,
        NVIDIA_FALLBACK_REASONING_BUDGET,
        NVIDIA_MODEL,
        NVIDIA_NEMOTRON_THINKING,
        NVIDIA_REASONING_EFFORT,
        NVIDIA_TIMEOUT_SECONDS,
    )
except ImportError:  # pragma: no cover
    from config import (
        NVIDIA_API_KEY,
        NVIDIA_BASE_URL,
        NVIDIA_FALLBACK_MAX_TOKENS,
        NVIDIA_FALLBACK_MODEL,
        NVIDIA_FALLBACK_REASONING_BUDGET,
        NVIDIA_MODEL,
        NVIDIA_NEMOTRON_THINKING,
        NVIDIA_REASONING_EFFORT,
        NVIDIA_TIMEOUT_SECONDS,
    )

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_FALLBACK_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


class NVIDIAAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        provider_detail: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_detail = provider_detail


class NVIDIAClient:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        fallback_max_tokens: Optional[int] = None,
        fallback_reasoning_budget: Optional[int] = None,
        timeout: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        nemotron_thinking: Optional[bool] = None,
        http_post=None,
    ) -> None:
        self.api_key = (NVIDIA_API_KEY if api_key is None else api_key).strip()
        self.base_url = (NVIDIA_BASE_URL if base_url is None else base_url).strip()
        self.model = (NVIDIA_MODEL if model is None else model).strip() or DEFAULT_MODEL

        fallback = (
            NVIDIA_FALLBACK_MODEL if fallback_model is None else fallback_model
        ).strip()
        self.fallback_model = (
            fallback if fallback.lower() != self.model.lower() else ""
        )
        self.fallback_max_tokens = int(
            NVIDIA_FALLBACK_MAX_TOKENS
            if fallback_max_tokens is None
            else fallback_max_tokens
        )
        self.fallback_reasoning_budget = int(
            NVIDIA_FALLBACK_REASONING_BUDGET
            if fallback_reasoning_budget is None
            else fallback_reasoning_budget
        )

        self.timeout = int(NVIDIA_TIMEOUT_SECONDS if timeout is None else timeout)
        self.reasoning_effort = (
            NVIDIA_REASONING_EFFORT if reasoning_effort is None else reasoning_effort
        ).strip().lower()
        self.nemotron_thinking = (
            NVIDIA_NEMOTRON_THINKING
            if nemotron_thinking is None
            else bool(nemotron_thinking)
        )
        self._http_post = http_post or requests.post

        self.endpoint = self._normalize_endpoint(self.base_url or DEFAULT_BASE_URL)

        if not self.api_key or self.api_key == "YOUR_EXISTING_NVIDIA_API_KEY":
            raise ValueError(
                "NVIDIA_API_KEY is missing. Copy backend/.env.example to "
                "backend/.env and add your own key there."
            )
        if self.reasoning_effort not in {"low", "medium", "high"}:
            raise ValueError("NVIDIA_REASONING_EFFORT must be low, medium, or high.")
        if self.timeout <= 0:
            raise ValueError("NVIDIA_TIMEOUT_SECONDS must be a positive integer.")
        if self.fallback_max_tokens <= 0:
            raise ValueError("NVIDIA_FALLBACK_MAX_TOKENS must be a positive integer.")
        if self.fallback_reasoning_budget <= 0:
            raise ValueError(
                "NVIDIA_FALLBACK_REASONING_BUDGET must be a positive integer."
            )

    @property
    def api_key_configured(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _normalize_endpoint(base_url: str) -> str:
        """Accept either the API root (``.../v1``) or a full chat URL."""

        cleaned = base_url.strip().rstrip("/")
        if cleaned.endswith("/chat/completions"):
            return cleaned
        return cleaned + "/chat/completions"

    @staticmethod
    def _image_to_data_url(image: Any, mime_type: Optional[str] = None) -> str:
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            raw = path.read_bytes()
            guessed = mimetypes.guess_type(path.name)[0]
        elif isinstance(image, (bytes, bytearray)):
            raw = bytes(image)
            guessed = None
        else:
            raise TypeError("image must be a path or JPEG/PNG bytes.")

        if not raw:
            raise ValueError("The supplied image is empty.")
        mime = mime_type or guessed or "image/jpeg"
        if not mime.startswith("image/"):
            raise ValueError("The supplied MIME type must be an image type.")
        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _sanitize(self, text: str) -> str:
        cleaned = str(text)
        if self.api_key:
            cleaned = cleaned.replace(self.api_key, "[REDACTED]")
        return " ".join(cleaned.split())[:700]

    def _payload(
        self,
        prompt: str,
        system_prompt: Optional[str],
        image: Any,
        image_mime_type: Optional[str],
        max_tokens: int,
        temperature: Optional[float],
        *,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        selected_model = (model or self.model).strip()
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image is None:
            user_content: Any = prompt
        else:
            user_content = [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": self._image_to_data_url(image, image_mime_type)
                    },
                },
            ]
        messages.append({"role": "user", "content": user_content})

        lowered = selected_model.lower()
        is_omni_reasoning = "nemotron-3-nano-omni" in lowered
        is_nemotron = "nemotron" in lowered
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
        }

        if is_omni_reasoning:
            # Nemotron 3 Nano Omni reasoning endpoint.  Give it room for its
            # reasoning budget while keeping the final answer concise.
            payload["max_tokens"] = max(max_tokens, self.fallback_max_tokens)
            payload["reasoning_budget"] = self.fallback_reasoning_budget
            payload["temperature"] = 0.6
            payload["top_p"] = 0.95
        elif is_nemotron:
            payload["temperature"] = 0.6 if temperature is None else temperature
            payload["top_p"] = 0.95
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.nemotron_thinking
            }
        else:
            payload["temperature"] = 0.3 if temperature is None else temperature
            payload["top_p"] = 1
            payload["reasoning_effort"] = self.reasoning_effort

        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        try:
            response = self._http_post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.Timeout as error:
            raise NVIDIAAPIError(
                f"NVIDIA NIM did not respond within {self.timeout} seconds."
            ) from error
        except requests.RequestException as error:
            raise NVIDIAAPIError(
                "Could not reach NVIDIA NIM. Check your internet connection "
                f"and endpoint. ({self._sanitize(str(error))})"
            ) from error

        if not response.ok:
            provider_message = self._sanitize(
                self._provider_error_message(response)
            )
            raise NVIDIAAPIError(
                f"NVIDIA NIM returned HTTP {response.status_code}: {provider_message}",
                status_code=response.status_code,
                provider_detail=provider_message,
            )

        try:
            data = response.json()
            message = data["choices"][0]["message"]
            answer = message.get("content")
            if answer is None:
                answer = message.get("reasoning_content")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise NVIDIAAPIError(
                "NVIDIA returned an unexpected response format."
            ) from error

        if isinstance(answer, list):
            answer = "\n".join(
                str(block.get("text", ""))
                for block in answer
                if isinstance(block, dict)
            )

        if not isinstance(answer, str) or not answer.strip():
            raise NVIDIAAPIError(
                "NVIDIA returned an empty assistant response. Check that the "
                "configured model is available to your API key."
            )

        return {"answer": answer.strip()}

    @staticmethod
    def _provider_error_message(response) -> str:
        try:
            body = response.json()
        except ValueError:
            return " ".join(str(response.text or "").split())[:600] or "No details."

        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if message:
                    return " ".join(str(message).split())[:600]
            elif isinstance(error, str) and error.strip():
                return " ".join(error.split())[:600]
            for key in ("detail", "message"):
                value = body.get(key)
                if value:
                    return " ".join(str(value).split())[:600]
        return " ".join(str(body).split())[:600]

    @staticmethod
    def _looks_like_image_rejection(detail: str) -> bool:
        lowered = detail.lower()
        return any(
            hint in lowered
            for hint in (
                "image",
                "vision",
                "multimodal",
                "image_url",
                "content type",
                "unsupported content",
            )
        )

    @staticmethod
    def _is_image_rejection(error: NVIDIAAPIError) -> bool:
        return (
            error.status_code in {400, 415, 422}
            and NVIDIAClient._looks_like_image_rejection(error.provider_detail)
        )

    def _can_fallback(self, error: NVIDIAAPIError) -> bool:
        """Authentication failures will fail with every model, so do not retry."""

        return bool(self.fallback_model) and error.status_code not in {401, 403}

    @staticmethod
    def _model_label(model: str) -> str:
        lowered = (model or "").lower()
        if "mistral" in lowered:
            return "Mistral Large 4"
        if "nemotron-3-nano-omni" in lowered:
            return "Nemotron 3 Nano Omni"
        if "nemotron" in lowered:
            return "Nemotron"
        return (model or "NVIDIA model").split("/")[-1]

    def _attempt(
        self,
        model: str,
        prompt: str,
        *,
        system_prompt: Optional[str],
        image: Any,
        image_mime_type: Optional[str],
        max_tokens: int,
        temperature: Optional[float],
        allow_text_retry: bool,
    ) -> tuple[str, bool, Optional[str]]:
        """Run one model, retrying without the frame if that model rejects it."""

        used_image = image is not None
        try:
            result = self._post(
                self._payload(
                    prompt,
                    system_prompt,
                    image,
                    image_mime_type,
                    max_tokens,
                    temperature,
                    model=model,
                )
            )
            return result["answer"], used_image, None
        except NVIDIAAPIError as error:
            if not (
                used_image
                and allow_text_retry
                and self._is_image_rejection(error)
            ):
                raise

            # Some text-only models reject image_url content.  Retry this
            # model once with text only; the answer is explicitly marked as
            # not having used the frame.
            notice = (
                "The configured model rejected the camera image, so this answer "
                "used the question and confirmed settings only."
            )
            text_only_prompt = (
                prompt
                + "\n\n[System note: no camera frame was attached because the "
                "configured model does not accept image input. Do not describe "
                "scene details as if you had seen them.]"
            )
            result = self._post(
                self._payload(
                    text_only_prompt,
                    system_prompt,
                    None,
                    None,
                    max_tokens,
                    temperature,
                    model=model,
                )
            )
            return result["answer"], False, notice

    def _combined_error(
        self,
        primary_error: NVIDIAAPIError,
        fallback_error: NVIDIAAPIError,
    ) -> NVIDIAAPIError:
        def brief(error: NVIDIAAPIError) -> str:
            if error.status_code is not None:
                return f"HTTP {error.status_code}"
            return self._sanitize(str(error))[:140]

        message = (
            f"{self._model_label(self.model)} failed ({brief(primary_error)}); "
            f"the fallback {self._model_label(self.fallback_model)} also failed "
            f"({brief(fallback_error)})."
        )
        detail = " | ".join(
            (
                "primary: "
                + (primary_error.provider_detail or self._sanitize(str(primary_error))),
                "fallback: "
                + (fallback_error.provider_detail or self._sanitize(str(fallback_error))),
            )
        )[:700]
        return NVIDIAAPIError(
            message,
            status_code=fallback_error.status_code or primary_error.status_code,
            provider_detail=detail,
        )

    def chat_detailed(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        image: Any = None,
        image_mime_type: Optional[str] = None,
        max_tokens: int = 1400,
        temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Request one completion, falling back to the configured second model."""

        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")

        fallback_used = False
        fallback_reason: Optional[str] = None
        model_used = self.model

        try:
            answer, used_image, notice = self._attempt(
                self.model,
                prompt,
                system_prompt=system_prompt,
                image=image,
                image_mime_type=image_mime_type,
                max_tokens=max_tokens,
                temperature=temperature,
                # If a fallback exists, try it with the image before dropping
                # the image from the primary model.
                allow_text_retry=not self.fallback_model,
            )
        except NVIDIAAPIError as primary_error:
            if not self._can_fallback(primary_error):
                raise

            fallback_reason = self._sanitize(str(primary_error))
            try:
                answer, used_image, _ = self._attempt(
                    self.fallback_model,
                    prompt,
                    system_prompt=system_prompt,
                    image=image,
                    image_mime_type=image_mime_type,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    allow_text_retry=True,
                )
            except NVIDIAAPIError as fallback_error:
                raise self._combined_error(primary_error, fallback_error) from fallback_error

            fallback_used = True
            model_used = self.fallback_model
            notice = (
                f"{self._model_label(self.model)} was unavailable, so "
                f"{self._model_label(self.fallback_model)} answered as the "
                "fallback model."
            )
            if image is not None and not used_image:
                notice += " The camera frame could not be attached."

        return {
            "answer": answer,
            "model": model_used,
            "primary_model": self.model,
            "fallback_model": self.fallback_model or None,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "image_attached": used_image,
            "image_fallback": bool(image is not None and not used_image),
            "notice": notice,
        }

    def chat(self, prompt: str, **kwargs) -> str:
        """Compatibility wrapper returning only the answer text."""

        return self.chat_detailed(prompt, **kwargs)["answer"]
