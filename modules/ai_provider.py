"""Configurable, secure AI provider layer for MeetMind AI (Phase 4).

Supports:
- Google Gemini REST API (``gemini``)
- OpenAI REST API (``openai``)
- Any OpenAI-compatible chat completions endpoint (``openai_compatible``)

Security guarantees:
- API keys are read strictly from environment variables (never hardcoded or returned).
- Timeout handling and exponential-backoff retries apply only to transient failures.
- If a provider is unavailable or misconfigured, explicit exceptions are raised;
  fake AI results are never generated.
"""

from abc import ABC, abstractmethod
import base64
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

import config

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class AIProviderError(RuntimeError):
    """Raised when the configured AI provider cannot complete a request."""

    def __init__(self, message: str, status_code: int = 503, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class AIResponseValidationError(ValueError):
    """Raised when an AI provider returns non-JSON or schema-invalid output."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping markdown code fences if present."""
    if not raw_text or not raw_text.strip():
        raise AIResponseValidationError("AI provider returned an empty response.")

    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt recovery only when text wraps a single top-level JSON object
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace == -1 or last_brace <= first_brace:
            raise AIResponseValidationError("AI provider did not return valid JSON.")
        try:
            parsed = json.loads(cleaned[first_brace : last_brace + 1])
        except json.JSONDecodeError as exc:
            raise AIResponseValidationError(f"AI provider returned malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise AIResponseValidationError("Expected a JSON object from the AI provider.")
    return parsed


def resolve_provider_name() -> str:
    """Resolve the active AI provider from environment configuration."""
    configured = os.getenv("AI_PROVIDER", config.DEFAULT_AI_PROVIDER).strip().lower()
    if configured in {"gemini", "openai", "openai_compatible"}:
        return configured
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return "gemini"


def get_ai_provider_status() -> dict[str, Any]:
    """Return safe, non-secret status metadata describing AI provider readiness."""
    provider = resolve_provider_name()
    model_override = os.getenv("AI_MODEL", config.AI_MODEL_OVERRIDE).strip()

    if provider == "gemini":
        api_key_present = bool(os.getenv("GEMINI_API_KEY", "").strip())
        model = model_override or config.GEMINI_DEFAULT_MODEL
        missing = None if api_key_present else "GEMINI_API_KEY"
    elif provider == "openai":
        api_key_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
        model = model_override or config.OPENAI_DEFAULT_MODEL
        missing = None if api_key_present else "OPENAI_API_KEY"
    else:
        api_key_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
        model = model_override or config.OPENAI_DEFAULT_MODEL
        missing = None if api_key_present else "OPENAI_API_KEY"

    return {
        "configured": api_key_present,
        "provider": provider,
        "model": model,
        "missing_env_var": missing,
    }


class AIProvider(ABC):
    """Abstract base class for structured JSON meeting-analysis providers."""

    provider_name: str
    model_name: str

    def __init__(
        self,
        model_name: str,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
    ) -> None:
        self.model_name = model_name
        self.timeout_seconds = max(5, int(timeout_seconds or config.AI_REQUEST_TIMEOUT_SECONDS))
        self.max_retries = max(0, int(max_retries if max_retries is not None else config.AI_MAX_RETRIES))
        self.retry_backoff_seconds = max(
            0.1,
            float(retry_backoff_seconds if retry_backoff_seconds is not None else config.AI_RETRY_BACKOFF_SECONDS),
        )

    @abstractmethod
    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        """Execute a single provider API call and return the raw text response."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Request structured JSON with retry/backoff on transient network or HTTP failures."""
        last_error: AIProviderError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._send_request(system_prompt, user_prompt)
                return extract_json_object(raw_text)
            except AIProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                sleep_seconds = self.retry_backoff_seconds * (2 ** attempt)
                logger.warning(
                    "Transient AI error from %s (attempt %d/%d): %s. Retrying in %.1fs",
                    self.provider_name,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)

        if last_error is not None:
            raise last_error
        raise AIProviderError("AI request failed without a diagnostic error.")


class GeminiProvider(AIProvider):
    """Google Gemini REST API provider with native JSON response mode."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model_name: str | None = None, **kwargs: Any) -> None:
        if not api_key or not api_key.strip():
            raise AIProviderError(
                "Gemini API key is missing. Set the GEMINI_API_KEY environment variable.",
                status_code=503,
                retryable=False,
            )
        super().__init__(model_name=model_name or config.GEMINI_DEFAULT_MODEL, **kwargs)
        self._api_key = api_key.strip()

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise AIProviderError(
                f"Gemini request timed out after {self.timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            safe_exc = _redact_secrets(str(exc), self._api_key)
            raise AIProviderError(
                f"Could not reach Gemini API: {safe_exc}",
                status_code=503,
                retryable=True,
            ) from exc

        if response.status_code != 200:
            retryable = response.status_code in _TRANSIENT_HTTP_STATUSES
            detail = _extract_http_error_detail(response, secret_key=self._api_key)
            raise AIProviderError(
                _format_http_error_message("Gemini", response.status_code, detail),
                status_code=response.status_code,
                retryable=retryable,
            )

        try:
            body = response.json()
            candidates = body.get("candidates") or []
            if not candidates:
                raise AIResponseValidationError("Gemini response contained no candidates.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            if not text:
                raise AIResponseValidationError("Gemini response contained empty content.")
            return text
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIResponseValidationError(f"Unexpected Gemini response structure: {exc}") from exc

    def transcribe_audio(
        self,
        audio_path: Path | str,
        mime_type: str = "audio/wav",
        language_hint: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe meeting audio using Gemini multimodal REST API (inlineData).

        Reuses the existing API key header, endpoint, timeout, and retry logic.
        Instructs Gemini strictly NOT to invent speaker names.
        """
        path = Path(audio_path)
        if not path.is_file():
            raise AIProviderError(f"Audio file not found: {path}", status_code=404, retryable=False)

        raw_bytes = path.read_bytes()
        if not raw_bytes:
            raise AIProviderError("Audio file is empty.", status_code=400, retryable=False)
        if len(raw_bytes) > config.GEMINI_INLINE_AUDIO_MAX_BYTES:
            limit_mb = config.GEMINI_INLINE_AUDIO_MAX_BYTES / (1024 * 1024)
            raise AIProviderError(
                f"Audio file ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds Gemini's inline limit "
                f"({limit_mb:.0f} MB). Switch STT_PROVIDER to 'faster_whisper' for long recordings.",
                status_code=413,
                retryable=False,
            )

        encoded = base64.b64encode(raw_bytes).decode("ascii")
        lang_note = f" Primary spoken language hint: {language_hint}." if language_hint else ""
        system_prompt = (
            "You are a verbatim speech-to-text transcription engine. "
            "Transcribe all spoken words accurately with MM:SS timestamps. "
            "NEVER invent, guess, or fabricate speaker names, titles, or roles. "
            "Return ONLY a valid JSON object matching: "
            '{"language": "detected language code or null", '
            '"segments": [{"timestamp": "MM:SS", "text": "exact spoken text"}]}.'
        )
        user_prompt = (
            "Transcribe this meeting recording accurately into timestamped segments."
            + lang_note
        )

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": user_prompt},
                        {"inlineData": {"mimeType": mime_type, "data": encoded}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }

        last_error: AIProviderError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=max(self.timeout_seconds, 90),
                )
            except requests.Timeout as exc:
                last_error = AIProviderError(
                    f"Gemini audio transcription timed out after {max(self.timeout_seconds, 90)}s.",
                    status_code=504,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    raise last_error from exc
                time.sleep(self.retry_backoff_seconds * (2 ** attempt))
                continue
            except requests.RequestException as exc:
                safe_exc = _redact_secrets(str(exc), self._api_key)
                last_error = AIProviderError(
                    f"Could not reach Gemini API for transcription: {safe_exc}",
                    status_code=503,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    raise last_error from exc
                time.sleep(self.retry_backoff_seconds * (2 ** attempt))
                continue

            if response.status_code != 200:
                retryable = response.status_code in _TRANSIENT_HTTP_STATUSES
                detail = _extract_http_error_detail(response, secret_key=self._api_key)
                err = AIProviderError(
                    _format_http_error_message("Gemini transcription", response.status_code, detail),
                    status_code=response.status_code,
                    retryable=retryable,
                )
                if not retryable or attempt >= self.max_retries:
                    raise err
                logger.warning(
                    "Transient Gemini transcription error (attempt %d/%d): %s. Retrying...",
                    attempt + 1,
                    self.max_retries + 1,
                    err,
                )
                time.sleep(self.retry_backoff_seconds * (2 ** attempt))
                continue

            try:
                body = response.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    raise AIResponseValidationError("Gemini transcription returned no candidates.")
                parts = candidates[0].get("content", {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                if not text:
                    raise AIResponseValidationError("Gemini transcription returned empty content.")
                return extract_json_object(text)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise AIResponseValidationError(
                    f"Unexpected Gemini transcription response structure: {exc}"
                ) from exc

        if last_error is not None:
            raise last_error
        raise AIProviderError("Gemini audio transcription failed without diagnostics.")


class OpenAICompatibleProvider(AIProvider):
    """OpenAI / OpenAI-compatible Chat Completions provider with JSON output mode."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        base_url: str | None = None,
        provider_label: str = "openai",
        **kwargs: Any,
    ) -> None:
        if not api_key or not api_key.strip():
            raise AIProviderError(
                "API key is missing. Set the OPENAI_API_KEY environment variable.",
                status_code=503,
                retryable=False,
            )
        self.provider_name = provider_label
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", config.OPENAI_BASE_URL)).rstrip("/")
        super().__init__(model_name=model_name or config.OPENAI_DEFAULT_MODEL, **kwargs)
        self._api_key = api_key.strip()

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise AIProviderError(
                f"{self.provider_name} request timed out after {self.timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            safe_exc = _redact_secrets(str(exc), self._api_key)
            raise AIProviderError(
                f"Could not reach {self.provider_name} API: {safe_exc}",
                status_code=503,
                retryable=True,
            ) from exc

        if response.status_code != 200:
            retryable = response.status_code in _TRANSIENT_HTTP_STATUSES
            detail = _extract_http_error_detail(response, secret_key=self._api_key)
            raise AIProviderError(
                _format_http_error_message(self.provider_name, response.status_code, detail),
                status_code=response.status_code,
                retryable=retryable,
            )

        try:
            body = response.json()
            choices = body.get("choices") or []
            if not choices:
                raise AIResponseValidationError(f"{self.provider_name} response contained no choices.")
            content = choices[0].get("message", {}).get("content", "")
            if not str(content).strip():
                raise AIResponseValidationError(f"{self.provider_name} response contained empty content.")
            return str(content)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIResponseValidationError(
                f"Unexpected {self.provider_name} response structure: {exc}"
            ) from exc


_SECRET_TOKEN_RE = re.compile(r"(AIza[0-9A-Za-z_\-]{10,}|sk-[0-9A-Za-z_\-]{16,})")

_HTTP_STATUS_HINTS: dict[int, str] = {
    400: "Invalid request payload or parameters.",
    401: "Authentication failed — verify your API key in .env.",
    403: "Access forbidden — check API key permissions and billing status.",
    404: "Configured model or endpoint not found — verify AI_MODEL in .env.",
    429: "Rate limit or quota exceeded — retry shortly.",
    500: "Provider internal server error — temporary issue.",
    502: "Bad gateway from provider — temporary issue.",
    503: "Provider temporarily unavailable or overloaded — retry shortly.",
    504: "Provider request timed out — retry shortly.",
}


def _redact_secrets(text: str, secret_key: str | None = None) -> str:
    """Scrub exact API keys and known key patterns from error messages and logs."""
    cleaned = str(text or "")
    if secret_key and secret_key.strip():
        cleaned = cleaned.replace(secret_key.strip(), "[REDACTED]")
    return _SECRET_TOKEN_RE.sub("[REDACTED]", cleaned)


def _format_http_error_message(label: str, status_code: int, detail: str) -> str:
    """Build a clear, safe user-facing HTTP error message."""
    hint = _HTTP_STATUS_HINTS.get(int(status_code), "Request failed.")
    if detail and detail != "Unknown error":
        return f"{label} API returned HTTP {status_code}: {hint} ({detail})"
    return f"{label} API returned HTTP {status_code}: {hint}"


def _extract_http_error_detail(response: requests.Response, secret_key: str | None = None) -> str:
    """Extract a safe, concise, secret-redacted error message from an HTTP error response."""
    raw = "Unknown error"
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                raw = str(err["message"])[:280]
            elif isinstance(err, str):
                raw = err[:280]
            elif data.get("message"):
                raw = str(data["message"])[:280]
    except ValueError:
        raw = (response.text or "Unknown error").strip()[:280]
    return _redact_secrets(raw, secret_key=secret_key)


def get_ai_provider(
    provider_name: str | None = None,
    model_name: str | None = None,
) -> AIProvider:
    """Instantiate the configured AI provider from environment variables."""
    resolved = (provider_name or resolve_provider_name()).strip().lower()
    selected_model = (model_name or os.getenv("AI_MODEL", config.AI_MODEL_OVERRIDE)).strip() or None

    if resolved == "gemini":
        return GeminiProvider(
            api_key=os.getenv("GEMINI_API_KEY", ""),
            model_name=selected_model,
        )
    if resolved == "openai":
        return OpenAICompatibleProvider(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model_name=selected_model,
            base_url="https://api.openai.com/v1",
            provider_label="openai",
        )
    if resolved == "openai_compatible":
        return OpenAICompatibleProvider(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model_name=selected_model,
            base_url=os.getenv("OPENAI_BASE_URL", config.OPENAI_BASE_URL),
            provider_label="openai_compatible",
        )

    raise AIProviderError(
        f"Unsupported AI_PROVIDER '{resolved}'. Supported values: gemini, openai, openai_compatible.",
        status_code=400,
        retryable=False,
    )
