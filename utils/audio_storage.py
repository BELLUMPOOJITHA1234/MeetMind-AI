"""Secure local audio storage utility for MeetMind AI.

Stores recorded and uploaded meeting audio files safely inside
``config.RECORDINGS_DIR`` (``data/recordings/``, ignored by Git) using
server-generated UUID filenames, magic-byte validation, SHA-256 checksums,
WAV duration inspection, and strict path-traversal guards.
"""

import hashlib
import io
import logging
import math
from pathlib import Path
import struct
from typing import Any
import uuid
import wave

import config

logger = logging.getLogger(__name__)

_EXT_TO_MIME: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
}

_VIDEO_EXT_TO_MIME: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}

_COMPATIBLE_MIME_PREFIXES: dict[str, tuple[str, ...]] = {
    ".wav": ("audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"),
    ".mp3": ("audio/mpeg", "audio/mp3", "audio/x-mp3"),
    ".m4a": ("audio/mp4", "audio/x-m4a", "audio/m4a", "audio/aac", "video/mp4"),
    ".ogg": ("audio/ogg", "application/ogg", "video/ogg"),
    ".webm": ("audio/webm", "video/webm"),
    ".mp4": ("video/mp4", "audio/mp4"),
    ".mov": ("video/quicktime", "video/mov", "application/quicktime"),
    ".mkv": ("video/x-matroska", "video/mkv", "application/x-matroska"),
}


class AudioValidationError(ValueError):
    """Raised when an audio recording or upload fails security or format checks."""


def _ensure_recordings_dir(base_dir: Path | None = None) -> Path:
    """Create and return the resolved recordings directory."""
    target = (base_dir or config.RECORDINGS_DIR).resolve()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Unable to create recordings directory '{target}': {exc}") from exc
    return target


def _infer_extension(filename: str | None, mime_type: str | None = None) -> str:
    """Infer a safe allowlisted audio extension from filename or MIME type."""
    if filename:
        ext = Path(str(filename)).suffix.lower()
        if ext in config.SUPPORTED_AUDIO_EXTENSIONS:
            return ext
        if ext:
            supported = ", ".join(config.SUPPORTED_AUDIO_EXTENSIONS)
            raise AudioValidationError(
                f"Unsupported audio format '{ext}'. Supported formats: {supported}."
            )

    if mime_type:
        norm = mime_type.split(";", 1)[0].strip().lower()
        for ext, mapped_mime in _EXT_TO_MIME.items():
            if norm == mapped_mime or norm == ext.replace(".", "audio/"):
                return ext
        if "x-wav" in norm or "wave" in norm:
            return ".wav"
        if "x-m4a" in norm:
            return ".m4a"

    return ".wav"


def _has_valid_audio_signature(raw_bytes: bytes, ext: str) -> bool:
    """Perform lightweight magic-byte verification to reject disguised non-audio files."""
    if len(raw_bytes) < 12:
        return False
    head = raw_bytes[:16]
    if ext == ".wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".ogg":
        return head[:4] == b"OggS"
    if ext == ".webm":
        return head[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".m4a":
        return b"ftyp" in head[4:12]
    if ext == ".mp3":
        # ID3 tag or MPEG audio frame sync bytes (0xFFEx / 0xFFFx)
        return head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    return False


def get_wav_duration_seconds(raw_bytes: bytes) -> float | None:
    """Inspect duration of WAV bytes using the Python standard library."""
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / float(rate), 2)
    except (wave.Error, EOFError, OSError, ValueError):
        return None
    return None


def analyze_wav_signal(
    raw_bytes: bytes,
    silence_peak_threshold: float = 0.002,
) -> dict[str, Any] | None:
    """Inspect PCM WAV bytes for actual audio signal vs digital silence.

    Returns ``None`` when ``raw_bytes`` is not a readable PCM WAV payload.
    Supports 8-bit unsigned, 16-bit signed, 24-bit signed, and 32-bit signed PCM.
    """
    if not raw_bytes:
        return None

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            pcm_data = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError, ValueError):
        return None

    if sample_rate <= 0 or sample_width not in {1, 2, 3, 4}:
        return None

    duration_sec = round(n_frames / float(sample_rate), 2)
    total_samples = len(pcm_data) // sample_width
    if total_samples == 0:
        return {
            "channels": channels,
            "sample_width": sample_width,
            "sample_rate": sample_rate,
            "duration_seconds": duration_sec,
            "total_samples": 0,
            "nonzero_samples": 0,
            "peak_ratio": 0.0,
            "rms_ratio": 0.0,
            "is_digital_zero": True,
            "is_silent": True,
        }

    # Unpack PCM samples without requiring external audio libraries
    if sample_width == 1:
        max_amp = 128.0
        samples = (b - 128 for b in pcm_data)
    elif sample_width == 2:
        max_amp = 32768.0
        samples = struct.unpack(f"<{total_samples}h", pcm_data[: total_samples * 2])
    elif sample_width == 3:
        max_amp = float(1 << 23)
        samples = (
            int.from_bytes(pcm_data[i : i + 3], byteorder="little", signed=True)
            for i in range(0, total_samples * 3, 3)
        )
    else:
        max_amp = float(1 << 31)
        samples = struct.unpack(f"<{total_samples}i", pcm_data[: total_samples * 4])

    peak = 0
    nonzero = 0
    sum_sq = 0.0
    for val in samples:
        if val != 0:
            nonzero += 1
        abs_val = abs(val)
        if abs_val > peak:
            peak = abs_val
        sum_sq += float(val) * float(val)

    peak_ratio = round(min(peak / max_amp, 1.0), 5)
    rms_ratio = round(math.sqrt(sum_sq / total_samples) / max_amp, 5)
    is_digital_zero = nonzero == 0
    is_silent = is_digital_zero or peak_ratio < silence_peak_threshold

    return {
        "channels": channels,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "duration_seconds": duration_sec,
        "total_samples": total_samples,
        "nonzero_samples": nonzero,
        "peak_ratio": peak_ratio,
        "rms_ratio": rms_ratio,
        "is_digital_zero": is_digital_zero,
        "is_silent": is_silent,
    }


def analyze_audio_signal(
    raw_bytes: bytes,
    filename: str | None = None,
    mime_type: str | None = None,
    silence_peak_threshold: float = 0.002,
) -> dict[str, Any] | None:
    """Measure signal level & duration across ANY supported audio format.

    Uses fast stdlib PCM parsing for WAV files and falls back to PyAV 19+
    (without removed ``metadata_errors`` kwarg) for MP3/M4A/OGG/WEBM.
    Returns ``None`` when the audio cannot be decoded.
    """
    if not raw_bytes:
        return None

    is_wav = (
        (filename or "").lower().endswith(".wav")
        or (mime_type or "").lower() in {"audio/wav", "audio/x-wav", "audio/wave"}
        or (len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE")
    )
    if is_wav:
        wav_stats = analyze_wav_signal(raw_bytes, silence_peak_threshold=silence_peak_threshold)
        if wav_stats is not None:
            return wav_stats

    try:
        import av
        import numpy as np

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks: list[Any] = []
        orig_rate = 16000
        orig_channels = 1
        with av.open(io.BytesIO(raw_bytes), mode="r") as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            orig_rate = int(stream.rate or 16000)
            orig_channels = int(stream.channels or 1)
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
        del resampler

        if not chunks:
            return None
        pcm = np.concatenate(chunks).astype(np.float32) / 32768.0
        total_samples = int(pcm.size)
        if total_samples == 0:
            return None

        nonzero = int(np.count_nonzero(pcm))
        peak_ratio = round(float(np.max(np.abs(pcm))), 5)
        rms_ratio = round(float(np.sqrt(np.mean(pcm * pcm))), 5)
        duration_sec = round(total_samples / 16000.0, 2)
        is_digital_zero = nonzero == 0
        is_silent = is_digital_zero or peak_ratio < silence_peak_threshold

        return {
            "channels": orig_channels,
            "sample_width": 2,
            "sample_rate": orig_rate,
            "duration_seconds": duration_sec,
            "total_samples": total_samples,
            "nonzero_samples": nonzero,
            "peak_ratio": peak_ratio,
            "rms_ratio": rms_ratio,
            "is_digital_zero": is_digital_zero,
            "is_silent": is_silent,
        }
    except Exception as exc:
        logger.debug("Could not analyze audio signal via PyAV: %s", exc)
        return None


def _validate_mime_compatibility(ext: str, mime_type: str | None, label: str) -> None:
    """Reject blatantly mismatched MIME types while allowing empty/octet-stream uploads."""
    if not mime_type:
        return
    norm = mime_type.split(";", 1)[0].strip().lower()
    if not norm or norm == "application/octet-stream":
        return
    allowed = _COMPATIBLE_MIME_PREFIXES.get(ext, ())
    if allowed and norm not in allowed:
        raise AudioValidationError(
            f"The file '{label}' has an incompatible MIME type '{norm}' for {ext}."
        )


def validate_audio_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    mime_type: str | None = None,
    max_bytes: int | None = None,
) -> tuple[str, str]:
    """Validate audio payload size, extension, MIME type, and header signature.

    Returns ``(safe_extension, canonical_mime_type)``.
    """
    label = filename or "audio recording"
    size_limit = int(max_bytes if max_bytes is not None else config.MAX_AUDIO_BYTES)

    if not raw_bytes:
        raise AudioValidationError(f"The audio file '{label}' is empty.")
    if len(raw_bytes) > size_limit:
        raise AudioValidationError(
            f"The audio file '{label}' is too large ({len(raw_bytes) / (1024 * 1024):.1f} MB). "
            f"Maximum supported size is {size_limit / (1024 * 1024):.0f} MB."
        )

    ext = _infer_extension(filename, mime_type)
    _validate_mime_compatibility(ext, mime_type, label)
    if not _has_valid_audio_signature(raw_bytes, ext):
        raise AudioValidationError(
            f"The file '{label}' does not appear to be a valid {ext} audio file."
        )
    return ext, _EXT_TO_MIME.get(ext, "audio/wav")


def _infer_video_extension(filename: str | None, mime_type: str | None = None) -> str:
    """Infer a safe allowlisted video extension from filename or MIME type."""
    if filename:
        ext = Path(str(filename)).suffix.lower()
        if ext in config.SUPPORTED_VIDEO_EXTENSIONS:
            return ext
        if ext:
            supported = ", ".join(config.SUPPORTED_VIDEO_EXTENSIONS)
            raise AudioValidationError(
                f"Unsupported video format '{ext}'. Supported formats: {supported}."
            )

    if mime_type:
        norm = mime_type.split(";", 1)[0].strip().lower()
        for ext, mapped in _VIDEO_EXT_TO_MIME.items():
            if norm == mapped:
                return ext

    return ".mp4"


def _has_valid_video_signature(raw_bytes: bytes, ext: str) -> bool:
    """Perform lightweight magic-byte verification for MP4/MOV/MKV/WEBM videos."""
    if len(raw_bytes) < 12:
        return False
    head = raw_bytes[:16]
    if ext == ".mp4":
        return b"ftyp" in head[4:12]
    if ext == ".mov":
        return any(sig in head[4:12] for sig in (b"ftyp", b"moov", b"wide", b"mdat", b"free"))
    if ext in {".mkv", ".webm"}:
        return head[:4] == b"\x1a\x45\xdf\xa3"
    return False


def validate_video_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    mime_type: str | None = None,
    max_bytes: int | None = None,
) -> tuple[str, str]:
    """Validate uploaded video size, extension, MIME type, and container signature."""
    label = filename or "uploaded video"
    size_limit = int(max_bytes if max_bytes is not None else config.MAX_VIDEO_BYTES)

    if not raw_bytes:
        raise AudioValidationError(f"The video file '{label}' is empty.")
    if len(raw_bytes) > size_limit:
        raise AudioValidationError(
            f"The video file '{label}' is too large ({len(raw_bytes) / (1024 * 1024):.1f} MB). "
            f"Maximum supported size is {size_limit / (1024 * 1024):.0f} MB."
        )

    ext = _infer_video_extension(filename, mime_type)
    _validate_mime_compatibility(ext, mime_type, label)
    if not _has_valid_video_signature(raw_bytes, ext):
        raise AudioValidationError(
            f"The file '{label}' does not appear to be a valid {ext} video file (corrupted or mismatched header)."
        )
    return ext, _VIDEO_EXT_TO_MIME.get(ext, "video/mp4")


def save_video_bytes(
    raw_bytes: bytes,
    original_filename: str | None = None,
    mime_type: str | None = None,
    videos_dir: Path | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate and persist an original uploaded video safely with a UUID filename."""
    ext, canonical_mime = validate_video_bytes(
        raw_bytes,
        filename=original_filename,
        mime_type=mime_type,
        max_bytes=max_bytes,
    )
    target_dir = (videos_dir or config.VIDEOS_DIR).resolve()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Unable to create videos directory '{target_dir}': {exc}") from exc

    stored_filename = f"{uuid.uuid4().hex}{ext}"
    dest_path = (target_dir / stored_filename).resolve()
    if dest_path.parent != target_dir:
        raise AudioValidationError("Invalid video storage destination path.")

    try:
        dest_path.write_bytes(raw_bytes)
    except OSError as exc:
        raise RuntimeError(f"Failed to save uploaded video: {exc}") from exc

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    clean_original_name = Path(str(original_filename or stored_filename)).name
    try:
        stored_rel = dest_path.relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        stored_rel = str(dest_path)

    logger.info("Saved video file %s (%d bytes, sha256=%s...)", stored_filename, len(raw_bytes), sha256_hex[:12])
    return {
        "input_source": "video_upload",
        "video_file_path": stored_rel,
        "video_filename": clean_original_name,
        "video_mime_type": canonical_mime,
        "video_size_bytes": len(raw_bytes),
        "video_duration_seconds": None,
        "video_sha256": sha256_hex,
    }


def resolve_safe_video_path(
    stored_path: str | None,
    videos_dir: Path | None = None,
) -> Path | None:
    """Resolve a stored video path and ensure it resides strictly inside VIDEOS_DIR."""
    if not stored_path:
        return None
    raw = Path(stored_path)
    candidate = raw.resolve() if raw.is_absolute() else (config.BASE_DIR / raw).resolve()
    allowed_root = (videos_dir or config.VIDEOS_DIR).resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError:
        logger.warning("Blocked access to video path outside videos directory: %s", stored_path)
        return None
    return candidate


def delete_video_file(
    stored_path: str | None,
    videos_dir: Path | None = None,
) -> bool:
    """Safely delete a stored original video file inside VIDEOS_DIR."""
    safe_path = resolve_safe_video_path(stored_path, videos_dir=videos_dir)
    if safe_path is None or not safe_path.is_file():
        return False
    try:
        safe_path.unlink()
        logger.info("Deleted video file: %s", safe_path.name)
        return True
    except OSError as exc:
        logger.warning("Could not delete video file '%s': %s", safe_path, exc)
        return False


def save_audio_bytes(
    raw_bytes: bytes,
    original_filename: str | None = None,
    mime_type: str | None = None,
    input_source: str = "audio_recording",
    recordings_dir: Path | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate and persist audio bytes safely with a UUID filename.

    Returns a metadata dictionary ready for SQLite persistence.
    """
    ext, canonical_mime = validate_audio_bytes(
        raw_bytes,
        filename=original_filename,
        mime_type=mime_type,
        max_bytes=max_bytes,
    )
    target_dir = _ensure_recordings_dir(recordings_dir)
    stored_filename = f"{uuid.uuid4().hex}{ext}"
    dest_path = (target_dir / stored_filename).resolve()

    if dest_path.parent != target_dir:
        raise AudioValidationError("Invalid audio storage destination path.")

    try:
        dest_path.write_bytes(raw_bytes)
    except OSError as exc:
        raise RuntimeError(f"Failed to save audio recording: {exc}") from exc

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    duration_sec = get_wav_duration_seconds(raw_bytes) if ext == ".wav" else None
    clean_original_name = Path(str(original_filename or stored_filename)).name

    # Store relative path when inside default RECORDINGS_DIR for portability
    try:
        stored_rel = dest_path.relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        stored_rel = str(dest_path)

    logger.info(
        "Saved audio file %s (%d bytes, duration=%ss, sha256=%s...)",
        stored_filename,
        len(raw_bytes),
        duration_sec,
        sha256_hex[:12],
    )
    return {
        "input_source": input_source,
        "audio_file_path": stored_rel,
        "audio_filename": clean_original_name,
        "audio_mime_type": canonical_mime,
        "audio_size_bytes": len(raw_bytes),
        "audio_duration_seconds": duration_sec,
        "audio_sha256": sha256_hex,
    }


def resolve_safe_audio_path(
    stored_path: str | None,
    recordings_dir: Path | None = None,
) -> Path | None:
    """Resolve a stored audio path and ensure it stays strictly within RECORDINGS_DIR."""
    if not stored_path:
        return None
    raw = Path(stored_path)
    candidate = raw.resolve() if raw.is_absolute() else (config.BASE_DIR / raw).resolve()
    allowed_root = (recordings_dir or config.RECORDINGS_DIR).resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError:
        logger.warning("Blocked access to audio path outside recordings directory: %s", stored_path)
        return None
    return candidate


def delete_audio_file(
    stored_path: str | None,
    recordings_dir: Path | None = None,
) -> bool:
    """Safely delete a stored recording file if it resides inside RECORDINGS_DIR."""
    safe_path = resolve_safe_audio_path(stored_path, recordings_dir=recordings_dir)
    if safe_path is None or not safe_path.is_file():
        return False
    try:
        safe_path.unlink()
        logger.info("Deleted audio recording file: %s", safe_path.name)
        return True
    except OSError as exc:
        logger.warning("Could not delete audio file '%s': %s", safe_path, exc)
        return False
