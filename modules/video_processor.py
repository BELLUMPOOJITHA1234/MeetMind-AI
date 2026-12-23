"""FFmpeg-based video processing, probing, and audio extraction for MeetMind AI (Phase 5).

Safety guarantees:
- Uses ``subprocess.run([...], shell=False)`` to avoid command injection.
- Never modifies or deletes the original uploaded video.
- Explicitly checks for missing FFmpeg, missing audio tracks, corrupted containers,
  timeouts, and empty output files — never fakes successful extraction.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
import uuid

import config
from utils.audio_storage import get_wav_duration_seconds

logger = logging.getLogger(__name__)


class VideoProcessingError(RuntimeError):
    """Raised when probing or extracting audio from a video file fails."""

    def __init__(self, message: str, code: str = "extraction_failed", status_code: int = 500) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _common_windows_binary_paths(exe_name: str) -> list[Path]:
    """Return common installation paths for FFmpeg/FFprobe on Windows."""
    local_app = os.getenv("LOCALAPPDATA", "")
    candidates = [
        Path(rf"C:\ffmpeg\bin\{exe_name}"),
        Path(rf"C:\Program Files\ffmpeg\bin\{exe_name}"),
        Path(rf"C:\ProgramData\chocolatey\bin\{exe_name}"),
    ]
    if local_app:
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name)
    return candidates


def find_ffmpeg_binary() -> str | None:
    """Locate an FFmpeg executable via config, PATH, common install dirs, or imageio-ffmpeg."""
    if config.FFMPEG_PATH and Path(config.FFMPEG_PATH).is_file():
        return str(Path(config.FFMPEG_PATH).resolve())

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    for cand in _common_windows_binary_paths("ffmpeg.exe"):
        if cand.is_file():
            return str(cand)

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass
    return None


def find_ffprobe_binary() -> str | None:
    """Locate an FFprobe executable via config, PATH, or sibling of FFmpeg."""
    if config.FFPROBE_PATH and Path(config.FFPROBE_PATH).is_file():
        return str(Path(config.FFPROBE_PATH).resolve())

    on_path = shutil.which("ffprobe")
    if on_path:
        return on_path

    ffmpeg_bin = find_ffmpeg_binary()
    if ffmpeg_bin:
        ffmpeg_path = Path(ffmpeg_bin)
        sibling = ffmpeg_path.with_name("ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe")
        if sibling.is_file():
            return str(sibling)

    for cand in _common_windows_binary_paths("ffprobe.exe"):
        if cand.is_file():
            return str(cand)
    return None


def get_ffmpeg_status() -> dict[str, Any]:
    """Return safe availability and version metadata for FFmpeg and FFprobe."""
    ffmpeg_bin = find_ffmpeg_binary()
    ffprobe_bin = find_ffprobe_binary()
    version_line: str | None = None

    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                shell=False,
            )
            if proc.returncode == 0 and proc.stdout:
                version_line = proc.stdout.splitlines()[0].strip()[:120]
        except Exception as exc:
            logger.debug("Could not query FFmpeg version: %s", exc)

    return {
        "available": ffmpeg_bin is not None,
        "ffmpeg_path": ffmpeg_bin,
        "ffprobe_path": ffprobe_bin,
        "version": version_line,
        "install_hint": (
            "Install FFmpeg on Windows with `winget install Gyan.FFmpeg` "
            "(then restart VS Code/terminal), or install `pip install imageio-ffmpeg`."
        ),
    }


def probe_media_file(media_path: Path | str) -> dict[str, Any]:
    """Inspect an audio/video file using FFprobe when available.

    Falls back gracefully when FFprobe is absent without faking metadata.
    """
    path = Path(media_path)
    if not path.is_file():
        return {"probed": False, "error": f"File not found: {path}"}

    ffprobe_bin = find_ffprobe_binary()
    if not ffprobe_bin:
        # For WAV files we can still report exact duration via stdlib wave
        if path.suffix.lower() == ".wav":
            dur = get_wav_duration_seconds(path.read_bytes())
            return {
                "probed": False,
                "duration_seconds": dur,
                "has_audio_stream": True if dur is not None else None,
                "has_video_stream": False,
            }
        return {"probed": False, "duration_seconds": None, "has_audio_stream": None, "has_video_stream": None}

    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            shell=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"probed": False, "error": str(exc)}

    if proc.returncode != 0:
        err = (proc.stderr or "Corrupted or unreadable media container.").strip()[:300]
        return {"probed": False, "corrupted": True, "error": err}

    try:
        info = json.loads(proc.stdout or "{}")
    except ValueError:
        return {"probed": False, "error": "FFprobe returned malformed JSON."}

    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]

    dur_raw = fmt.get("duration")
    try:
        duration_sec = round(float(dur_raw), 2) if dur_raw is not None else None
    except (TypeError, ValueError):
        duration_sec = None

    first_audio = audio_streams[0] if audio_streams else {}
    return {
        "probed": True,
        "duration_seconds": duration_sec,
        "has_audio_stream": len(audio_streams) > 0,
        "has_video_stream": len(video_streams) > 0,
        "audio_codec": first_audio.get("codec_name"),
        "sample_rate": int(first_audio["sample_rate"]) if str(first_audio.get("sample_rate", "")).isdigit() else None,
        "channels": first_audio.get("channels"),
        "format_name": fmt.get("format_name"),
    }


def extract_audio_from_video(
    video_path: Path | str,
    output_dir: Path | None = None,
    target_sample_rate: int = 16000,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Extract a clean mono PCM WAV audio track from a video without modifying the video.

    Returns an audio metadata dict suitable for persisting in SQLite.
    Raises ``VideoProcessingError`` on missing FFmpeg, missing audio track,
    corrupted video, timeout, or empty output.
    """
    src_path = Path(video_path).resolve()
    if not src_path.is_file():
        raise VideoProcessingError(f"Video file not found: {src_path}", code="file_missing", status_code=404)

    ffmpeg_bin = find_ffmpeg_binary()
    if not ffmpeg_bin:
        raise VideoProcessingError(
            "FFmpeg is not installed on this system. Install it with `winget install Gyan.FFmpeg` "
            "(then restart your terminal) or `pip install imageio-ffmpeg` to extract audio from videos.",
            code="ffmpeg_missing",
            status_code=503,
        )

    probe = probe_media_file(src_path)
    if probe.get("corrupted"):
        raise VideoProcessingError(
            f"The video file appears corrupted or unreadable: {probe.get('error')}",
            code="corrupted_video",
            status_code=422,
        )
    if probe.get("probed") and probe.get("has_audio_stream") is False:
        raise VideoProcessingError(
            "This video file contains no audio track to transcribe.",
            code="no_audio_track",
            status_code=422,
        )

    target_dir = (output_dir or config.RECORDINGS_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_filename = f"{uuid.uuid4().hex}.wav"
    out_path = (target_dir / out_filename).resolve()

    timeout = max(15, int(timeout_seconds or config.FFMPEG_TIMEOUT_SECONDS))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(int(target_sample_rate)),
        "-ac",
        "1",
        str(out_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        raise VideoProcessingError(
            f"FFmpeg audio extraction timed out after {timeout}s.",
            code="timeout",
            status_code=504,
        ) from exc
    except OSError as exc:
        raise VideoProcessingError(
            f"Failed to execute FFmpeg: {exc}",
            code="extraction_failed",
            status_code=500,
        ) from exc

    if proc.returncode != 0:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        stderr = (proc.stderr or "").strip()
        stderr_lower = stderr.lower()
        if "does not contain any stream" in stderr_lower or "no audio" in stderr_lower:
            raise VideoProcessingError(
                "This video file contains no audio track to transcribe.",
                code="no_audio_track",
                status_code=422,
            )
        if any(tok in stderr_lower for tok in ("invalid data found", "moov atom not found", "error opening input")):
            raise VideoProcessingError(
                f"The video file appears corrupted or unsupported: {stderr[:280]}",
                code="corrupted_video",
                status_code=422,
            )
        raise VideoProcessingError(
            f"FFmpeg audio extraction failed: {stderr[:320] or 'Unknown FFmpeg error.'}",
            code="extraction_failed",
            status_code=500,
        )

    if not out_path.is_file() or out_path.stat().st_size <= 44:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        raise VideoProcessingError(
            "Audio extraction produced an empty file. The video may have no usable audio track.",
            code="no_audio_track",
            status_code=422,
        )

    audio_bytes = out_path.read_bytes()
    sha256_hex = hashlib.sha256(audio_bytes).hexdigest()
    duration_sec = get_wav_duration_seconds(audio_bytes) or probe.get("duration_seconds")

    try:
        stored_rel = out_path.relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        stored_rel = str(out_path)

    logger.info(
        "Extracted audio %s (%d bytes, duration=%ss) from video %s",
        out_filename,
        len(audio_bytes),
        duration_sec,
        src_path.name,
    )
    return {
        "audio_file_path": stored_rel,
        "audio_filename": f"{src_path.stem}_extracted.wav",
        "audio_mime_type": "audio/wav",
        "audio_size_bytes": len(audio_bytes),
        "audio_duration_seconds": duration_sec,
        "audio_sha256": sha256_hex,
    }


def convert_audio_to_wav(
    audio_path: Path | str,
    output_dir: Path | None = None,
    target_sample_rate: int = 16000,
    timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Convert any supported audio file to mono 16 kHz PCM WAV using FFmpeg."""
    return extract_audio_from_video(
        video_path=audio_path,
        output_dir=output_dir,
        target_sample_rate=target_sample_rate,
        timeout_seconds=timeout_seconds,
    )
