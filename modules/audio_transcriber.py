"""Dual Speech-to-Text (STT) module for MeetMind AI.

Supports BOTH approved providers behind one unified interface configured via ``STT_PROVIDER``:
1. ``faster_whisper`` — Fully local, offline audio transcription (requires ``pip install faster-whisper``).
2. ``gemini`` — Cloud multimodal audio transcription reusing ``modules/ai_provider.py`` (no duplicate provider).

Strict grounding rule:
- Neither provider invents speaker identities. Lines are emitted cleanly with
  timestamps (e.g., ``[00:12] spoken text``) so Phase 3 keeps ``speaker=None``
  unless the user explicitly adds speaker labels during transcript review.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib.util
import logging
import os
from pathlib import Path
import threading
from typing import Any, Sequence

import config
from modules.ai_provider import (
    AIProviderError,
    AIResponseValidationError,
    GeminiProvider,
    get_ai_provider,
    get_ai_provider_status,
)

logger = logging.getLogger(__name__)


class AudioTranscriptionError(RuntimeError):
    """Raised when speech-to-text transcription cannot be completed."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TranscriptionSegment:
    """Single timestamped speech segment returned by an STT provider."""

    timestamp_label: str
    text: str
    start_seconds: float | None = None
    end_seconds: float | None = None


@dataclass
class TranscriptionResult:
    """Normalized output container shared by both local and cloud STT engines."""

    provider_name: str
    model_name: str
    raw_transcript_text: str
    segments: list[TranscriptionSegment] = field(default_factory=list)
    language: str | None = None
    duration_seconds: float | None = None


def format_seconds_mmss(seconds: float | None) -> str:
    """Format seconds as ``MM:SS`` (or ``HH:MM:SS`` when >= 1 hour)."""
    if seconds is None or seconds < 0:
        return "00:00"
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_segments_as_transcript(segments: Sequence[TranscriptionSegment]) -> str:
    """Convert timestamped segments into Phase-3-compatible plain text without inventing speakers."""
    lines: list[str] = []
    for seg in segments:
        cleaned = " ".join(str(seg.text or "").split()).strip()
        if not cleaned:
            continue
        ts = str(seg.timestamp_label or "00:00").strip()
        lines.append(f"[{ts}] {cleaned}")
    return "\n".join(lines)


def resolve_stt_provider_name(override: str | None = None) -> str:
    """Resolve the active STT provider name (``faster_whisper`` or ``gemini``)."""
    raw = (override if override is not None else os.getenv("STT_PROVIDER", config.DEFAULT_STT_PROVIDER)).strip().lower()
    if raw in {"faster_whisper", "whisper", "local"}:
        return "faster_whisper"
    if raw in {"gemini", "gemini_multimodal"}:
        return "gemini"
    return "faster_whisper"


def is_faster_whisper_installed() -> bool:
    """Return True if the ``faster_whisper`` package is installed in the current environment."""
    return importlib.util.find_spec("faster_whisper") is not None


def get_stt_provider_status(provider_override: str | None = None) -> dict[str, Any]:
    """Return safe, non-secret status metadata for both STT providers."""
    selected = resolve_stt_provider_name(provider_override)
    fw_installed = is_faster_whisper_installed()
    gemini_status = get_ai_provider_status()
    gemini_ready = gemini_status["provider"] == "gemini" and bool(gemini_status["configured"])

    if selected == "faster_whisper":
        ready = fw_installed
        model = os.getenv("WHISPER_MODEL_SIZE", config.WHISPER_MODEL_SIZE).strip() or "base"
        detail = (
            f"Local offline model '{model}' ready (downloads weights on first run if not cached)."
            if fw_installed
            else "faster-whisper is not installed yet. Run: pip install faster-whisper"
        )
    else:
        ready = gemini_ready
        model = gemini_status["model"]
        detail = (
            f"Gemini multimodal audio ready ({model}, max inline {config.GEMINI_INLINE_AUDIO_MAX_BYTES // (1024 * 1024)} MB)."
            if gemini_ready
            else "Set GEMINI_API_KEY in .env to enable Gemini audio transcription."
        )

    return {
        "selected_provider": selected,
        "ready": ready,
        "model": model,
        "detail": detail,
        "faster_whisper_installed": fw_installed,
        "gemini_configured": gemini_ready,
        "whisper_model_size": os.getenv("WHISPER_MODEL_SIZE", config.WHISPER_MODEL_SIZE).strip() or "base",
        "gemini_model": gemini_status["model"],
    }


class AudioTranscriber(ABC):
    """Abstract base class for MeetMind AI speech-to-text providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path | str,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file into timestamped text segments."""


def _decode_audio_compatible(audio_path: Path, sampling_rate: int = 16000) -> Any:
    """Decode audio to a 1D mono ``float32`` NumPy array using PyAV.

    Avoids ``faster_whisper.audio.decode_audio()`` passing the removed
    ``metadata_errors="ignore"`` keyword argument to ``av.open()`` on PyAV 19+.
    """
    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )
    chunks: list[Any] = []
    try:
        with av.open(str(audio_path), mode="r") as container:
            if not container.streams.audio:
                raise AudioTranscriptionError(
                    "The audio file contains no decodable audio stream.",
                    status_code=422,
                )
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    except AudioTranscriptionError:
        raise
    except Exception as exc:
        raise AudioTranscriptionError(
            f"Could not decode audio file '{audio_path.name}': {exc}",
            status_code=422,
        ) from exc
    finally:
        del resampler

    if not chunks:
        raise AudioTranscriptionError(
            "Audio decoding returned zero samples. The file may be empty or corrupted.",
            status_code=422,
        )

    pcm_i16 = np.concatenate(chunks)
    if pcm_i16.size == 0:
        raise AudioTranscriptionError(
            "Audio decoding returned zero samples. The file may be empty or corrupted.",
            status_code=422,
        )
    return pcm_i16.astype(np.float32) / 32768.0


_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_WHISPER_CACHE_LOCK = threading.Lock()


def _get_cached_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    """Cache loaded ``WhisperModel`` instances in memory to avoid reload overhead."""
    from faster_whisper import WhisperModel

    key = (model_name, device, compute_type)
    with _WHISPER_CACHE_LOCK:
        model = _WHISPER_MODEL_CACHE.get(key)
        if model is None:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            _WHISPER_MODEL_CACHE[key] = model
        return model


class FasterWhisperTranscriber(AudioTranscriber):
    """Fully local, offline transcription using ``faster-whisper``."""

    provider_name = "faster_whisper"

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.model_name = (model_size or os.getenv("WHISPER_MODEL_SIZE", config.WHISPER_MODEL_SIZE)).strip() or "base"
        self.device = (device or os.getenv("WHISPER_DEVICE", config.WHISPER_DEVICE)).strip() or "cpu"
        self.compute_type = (
            compute_type or os.getenv("WHISPER_COMPUTE_TYPE", config.WHISPER_COMPUTE_TYPE)
        ).strip() or "int8"

    def transcribe(
        self,
        audio_path: Path | str,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.is_file():
            raise AudioTranscriptionError(f"Audio file not found: {path}", status_code=404)

        if not is_faster_whisper_installed():
            raise AudioTranscriptionError(
                "Local transcription requires the 'faster-whisper' package. "
                "Install it with: pip install faster-whisper (or switch STT Provider to Gemini).",
                status_code=503,
            )

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AudioTranscriptionError(
                f"Could not import faster-whisper: {exc}", status_code=503
            ) from exc

        selected_lang = (language or os.getenv("WHISPER_LANGUAGE", config.WHISPER_LANGUAGE)).strip() or None
        audio_array = _decode_audio_compatible(path, sampling_rate=16000)
        try:
            model = _get_cached_whisper_model(self.model_name, self.device, self.compute_type)
            seg_iter, info = model.transcribe(
                audio_array,
                language=selected_lang,
                vad_filter=True,
                beam_size=5,
            )
            segments: list[TranscriptionSegment] = []
            for seg in seg_iter:
                text = " ".join(str(seg.text or "").split()).strip()
                if not text:
                    continue
                segments.append(
                    TranscriptionSegment(
                        timestamp_label=format_seconds_mmss(float(seg.start)),
                        text=text,
                        start_seconds=round(float(seg.start), 2),
                        end_seconds=round(float(seg.end), 2),
                    )
                )
        except AudioTranscriptionError:
            raise
        except Exception as exc:
            logger.exception("faster-whisper transcription failed for %s", path)
            raise AudioTranscriptionError(
                f"Local faster-whisper transcription failed: {exc}", status_code=500
            ) from exc

        transcript_text = format_segments_as_transcript(segments)
        if not transcript_text:
            raise AudioTranscriptionError(
                "No clear speech was detected in the recording.", status_code=422
            )

        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=transcript_text,
            segments=segments,
            language=getattr(info, "language", None),
            duration_seconds=round(float(getattr(info, "duration", 0.0)), 2) if getattr(info, "duration", None) else None,
        )


class GeminiAudioTranscriber(AudioTranscriber):
    """Cloud multimodal audio transcription reusing existing ``GeminiProvider``."""

    provider_name = "gemini"

    def __init__(self, gemini_provider: GeminiProvider | None = None) -> None:
        self._gemini = gemini_provider
        self.model_name = gemini_provider.model_name if gemini_provider else config.GEMINI_DEFAULT_MODEL

    def transcribe(
        self,
        audio_path: Path | str,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        try:
            provider = self._gemini or get_ai_provider(provider_name="gemini")
            if not isinstance(provider, GeminiProvider):
                raise AudioTranscriptionError("Configured AI provider is not Gemini.", status_code=400)
            self.model_name = provider.model_name
            payload = provider.transcribe_audio(
                audio_path=audio_path,
                mime_type=mime_type,
                language_hint=(language or os.getenv("WHISPER_LANGUAGE", config.WHISPER_LANGUAGE)).strip() or None,
            )
        except AIProviderError as exc:
            raise AudioTranscriptionError(str(exc), status_code=exc.status_code) from exc
        except AIResponseValidationError as exc:
            raise AudioTranscriptionError(f"Invalid Gemini transcription JSON: {exc}", status_code=502) from exc

        raw_segments = payload.get("segments")
        if not isinstance(raw_segments, list):
            raise AudioTranscriptionError(
                "Gemini transcription response is missing the 'segments' list.", status_code=502
            )

        segments: list[TranscriptionSegment] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text") or "").split()).strip()
            if not text:
                continue
            ts = str(item.get("timestamp") or "00:00").strip() or "00:00"
            segments.append(TranscriptionSegment(timestamp_label=ts, text=text))

        transcript_text = format_segments_as_transcript(segments)
        if not transcript_text:
            raise AudioTranscriptionError(
                "No clear speech was detected in the recording.", status_code=422
            )

        detected_lang = str(payload.get("language") or "").strip() or None
        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=transcript_text,
            segments=segments,
            language=detected_lang,
        )


def get_audio_transcriber(provider_name: str | None = None) -> AudioTranscriber:
    """Instantiate the selected STT provider (``faster_whisper`` or ``gemini``)."""
    selected = resolve_stt_provider_name(provider_name)
    if selected == "gemini":
        return GeminiAudioTranscriber()
    return FasterWhisperTranscriber()


def transcribe_audio_file(
    audio_path: Path | str,
    mime_type: str = "audio/wav",
    provider_name: str | None = None,
    language: str | None = None,
    transcriber: AudioTranscriber | None = None,
) -> TranscriptionResult:
    """Transcribe an audio file using the configured or explicitly supplied STT provider."""
    active = transcriber or get_audio_transcriber(provider_name)
    return active.transcribe(audio_path=audio_path, mime_type=mime_type, language=language)
