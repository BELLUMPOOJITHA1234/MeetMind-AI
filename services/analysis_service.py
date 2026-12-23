"""Backend analysis service / API layer for MeetMind AI (Phase 4).

Matches the existing Streamlit + SQLite architecture (no separate web framework
exists in this repo) by exposing clean, structured service functions returning
``ServiceResponse(status_code, ok, message, data)`` objects covering:
- start_meeting_analysis (sync or optional background thread)
- retry_failed_analysis
- get_analysis_status
- get_complete_meeting_analysis
- get_meeting_action_items
- get_meeting_decisions
- get_meeting_unresolved_points

Note on auth: MeetMind AI is currently a local single-user Streamlit app without
user accounts or session auth; no fake authentication layer is introduced here.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
from typing import Any

import config
from database import (
    attach_transcript_to_meeting,
    begin_meeting_analysis,
    create_audio_meeting_record,
    create_video_meeting_record,
    find_meeting_by_media_hash,
    get_meeting_analysis,
    get_meeting_details,
    list_action_items,
    list_decisions,
    list_unresolved_points,
    mark_analysis_failed,
    save_completed_analysis,
    update_meeting_media_status,
)
from modules.ai_provider import AIProvider, AIProviderError, AIResponseValidationError, get_ai_provider
from modules.audio_transcriber import (
    AudioTranscriber,
    AudioTranscriptionError,
    transcribe_audio_file,
)
from modules.meeting_analyzer import MeetingAnalyzer, compute_transcript_hash
from modules.transcript_processor import process_transcript
from modules.video_processor import VideoProcessingError, extract_audio_from_video
from utils.audio_storage import (
    AudioValidationError,
    resolve_safe_audio_path,
    resolve_safe_video_path,
    save_audio_bytes,
    save_video_bytes,
)
from utils.rate_limiter import check_and_consume
from utils.workspace import DEFAULT_WORKSPACE_ID

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServiceResponse:
    """Structured HTTP-semantic response returned by backend service functions."""

    status_code: int
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


def _validate_meeting_id(meeting_id: Any) -> int | None:
    """Validate that meeting_id is a positive integer."""
    try:
        mid = int(meeting_id)
        return mid if mid > 0 else None
    except (TypeError, ValueError):
        return None


def _execute_analysis_worker(
    meeting_id: int,
    meeting_title: str | None,
    meeting_date: str | None,
    sentences: list[dict[str, Any]],
    transcript_hash: str,
    provider: AIProvider,
    db_path: Path | str,
    workspace_id: str | None = None,
) -> ServiceResponse:
    """Run AI analysis and persist either completed output or clean failed state."""
    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    try:
        analyzer = MeetingAnalyzer(provider=provider)
        result = analyzer.analyze_sentences(
            sentences=sentences,
            meeting_title=meeting_title,
            meeting_date=meeting_date,
        )
        analysis_id = save_completed_analysis(
            meeting_id=meeting_id,
            analysis_result=result,
            provider_name=provider.provider_name,
            model_name=provider.model_name,
            transcript_hash=transcript_hash,
            sentence_count=len(sentences),
            workspace_id=ws_id,
            db_path=db_path,
        )
        return ServiceResponse(
            status_code=200,
            ok=True,
            message="Meeting analysis completed successfully.",
            data={
                "meeting_id": meeting_id,
                "analysis_id": analysis_id,
                "analysis_status": "completed",
                "provider": provider.provider_name,
                "model": provider.model_name,
                "counts": {
                    "discussion_points": len(result.discussion_points),
                    "decisions": len(result.decisions),
                    "action_items": len(result.action_items),
                    "unresolved_points": len(result.unresolved_points),
                    "risks_dependencies": len(result.risks_and_dependencies),
                },
            },
        )
    except AIResponseValidationError as exc:
        logger.warning("AI response validation failed for meeting %s: %s", meeting_id, exc)
        mark_analysis_failed(meeting_id, f"Invalid AI response: {exc}", db_path=db_path)
        return ServiceResponse(
            status_code=502,
            ok=False,
            message=f"The AI provider returned an invalid structured response: {exc}. Your transcript is preserved; please retry.",
            data={"meeting_id": meeting_id, "analysis_status": "failed"},
        )
    except AIProviderError as exc:
        logger.warning("AI provider error for meeting %s: %s", meeting_id, exc)
        mark_analysis_failed(meeting_id, str(exc), db_path=db_path)
        return ServiceResponse(
            status_code=exc.status_code if 400 <= exc.status_code <= 599 else 503,
            ok=False,
            message=f"{exc} Your transcript is preserved; you can retry once the provider is available.",
            data={"meeting_id": meeting_id, "analysis_status": "failed"},
        )
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("Unexpected error during meeting analysis for meeting %s", meeting_id)
        mark_analysis_failed(meeting_id, f"Unexpected analysis error: {exc}", db_path=db_path)
        return ServiceResponse(
            status_code=500,
            ok=False,
            message=f"Unexpected analysis error: {exc}. Your transcript is preserved.",
            data={"meeting_id": meeting_id, "analysis_status": "failed"},
        )


def start_meeting_analysis(
    meeting_id: int,
    force_retry: bool = False,
    run_in_background: bool = False,
    provider: AIProvider | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Validate inputs, enforce workspace ownership & rate limits, and execute analysis."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")

    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    details = get_meeting_details(valid_id, workspace_id=ws_id, db_path=target_db)
    if details is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")

    transcripts = details.get("transcripts") or []
    if not transcripts:
        return ServiceResponse(
            422,
            False,
            f"Meeting #{valid_id} has no transcript sentences. Upload a transcript before analyzing.",
        )

    # Validate AI provider BEFORE consuming quota or flipping status to 'processing'
    try:
        active_provider = provider or get_ai_provider()
    except AIProviderError as exc:
        return ServiceResponse(
            exc.status_code if 400 <= exc.status_code <= 599 else 503,
            False,
            f"{exc} Your transcript is preserved; configure credentials and retry.",
            data={"meeting_id": valid_id, "analysis_status": "failed"},
        )

    # Enforce per-workspace & global AI rate limits only on live (non-injected) calls
    if provider is None:
        allowed_rl, rl_msg = check_and_consume("ai", ws_id)
        if not allowed_rl:
            return ServiceResponse(429, False, rl_msg or "AI rate limit reached.")

    transcript_hash = compute_transcript_hash(transcripts)
    allowed, analysis_id, msg = begin_meeting_analysis(
        meeting_id=valid_id,
        provider_name=active_provider.provider_name,
        model_name=active_provider.model_name,
        transcript_hash=transcript_hash,
        sentence_count=len(transcripts),
        force_retry=force_retry,
        workspace_id=ws_id,
        db_path=target_db,
    )
    if not allowed:
        code = 409 if "already" in msg.lower() else 404
        return ServiceResponse(
            code,
            False,
            msg,
            data={"meeting_id": valid_id, "analysis_id": analysis_id},
        )

    meeting = details["meeting"]
    if run_in_background:
        worker = threading.Thread(
            target=_execute_analysis_worker,
            kwargs={
                "meeting_id": valid_id,
                "meeting_title": meeting.get("title"),
                "meeting_date": meeting.get("meeting_date"),
                "sentences": transcripts,
                "transcript_hash": transcript_hash,
                "provider": active_provider,
                "db_path": target_db,
                "workspace_id": ws_id,
            },
            daemon=True,
        )
        worker.start()
        return ServiceResponse(
            202,
            True,
            "Meeting analysis started in the background.",
            data={
                "meeting_id": valid_id,
                "analysis_id": analysis_id,
                "analysis_status": "processing",
                "provider": active_provider.provider_name,
                "model": active_provider.model_name,
            },
        )

    return _execute_analysis_worker(
        meeting_id=valid_id,
        meeting_title=meeting.get("title"),
        meeting_date=meeting.get("meeting_date"),
        sentences=transcripts,
        transcript_hash=transcript_hash,
        provider=active_provider,
        db_path=target_db,
        workspace_id=ws_id,
    )


def retry_failed_analysis(
    meeting_id: int,
    run_in_background: bool = False,
    provider: AIProvider | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retry a failed or previously executed meeting analysis."""
    return start_meeting_analysis(
        meeting_id=meeting_id,
        force_retry=True,
        run_in_background=run_in_background,
        provider=provider,
        workspace_id=workspace_id,
        db_path=db_path,
    )


def get_analysis_status(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retrieve current analysis status metadata strictly inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")

    bundle = get_meeting_analysis(valid_id, workspace_id=workspace_id, db_path=db_path)
    if bundle is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")

    analysis = bundle.get("analysis")
    if analysis is None:
        return ServiceResponse(
            200,
            True,
            "Meeting has not been analyzed yet.",
            data={"meeting_id": valid_id, "analysis_status": "not_started"},
        )

    return ServiceResponse(
        200,
        True,
        f"Analysis status: {analysis['analysis_status']}.",
        data={
            "meeting_id": valid_id,
            "analysis_id": analysis["id"],
            "analysis_status": analysis["analysis_status"],
            "provider": analysis.get("provider_name"),
            "model": analysis.get("model_name"),
            "attempt_count": analysis.get("attempt_count"),
            "error_message": analysis.get("error_message"),
            "started_at": analysis.get("started_at"),
            "completed_at": analysis.get("completed_at"),
        },
    )


def get_complete_meeting_analysis(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retrieve the complete stored analysis report strictly inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")

    bundle = get_meeting_analysis(valid_id, workspace_id=workspace_id, db_path=db_path)
    if bundle is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")

    return ServiceResponse(200, True, "Analysis retrieved.", data=bundle)


def get_meeting_action_items(
    meeting_id: int | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retrieve action items strictly inside ``workspace_id``."""
    if meeting_id is not None:
        valid_id = _validate_meeting_id(meeting_id)
        if valid_id is None:
            return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")
        bundle = get_meeting_analysis(valid_id, workspace_id=workspace_id, db_path=db_path)
        if bundle is None:
            return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")
        return ServiceResponse(200, True, "Action items retrieved.", data={"items": bundle["action_items"]})

    return ServiceResponse(
        200,
        True,
        "Action items retrieved.",
        data={"items": list_action_items(workspace_id=workspace_id, db_path=db_path)},
    )


def get_meeting_decisions(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retrieve extracted decisions strictly inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")
    bundle = get_meeting_analysis(valid_id, workspace_id=workspace_id, db_path=db_path)
    if bundle is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")
    return ServiceResponse(
        200,
        True,
        "Decisions retrieved.",
        data={"items": list_decisions(valid_id, workspace_id=workspace_id, db_path=db_path)},
    )


def get_meeting_unresolved_points(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> ServiceResponse:
    """Retrieve unresolved discussion points strictly inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")
    bundle = get_meeting_analysis(valid_id, workspace_id=workspace_id, db_path=db_path)
    if bundle is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")
    return ServiceResponse(
        200,
        True,
        "Unresolved points retrieved.",
        data={"items": list_unresolved_points(valid_id, workspace_id=workspace_id, db_path=db_path)},
    )


# ---------------------------------------------------------------------------
# Audio Recording -> Storage -> STT -> Phase 3 -> SQLite -> Gemini Analysis
# ---------------------------------------------------------------------------

def save_audio_meeting(
    title: str,
    meeting_date: str | None,
    raw_bytes: bytes,
    original_filename: str | None = None,
    mime_type: str | None = None,
    input_source: str = "audio_recording",
    participants: str | None = None,
    description: str | None = None,
    allow_duplicate: bool = False,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
    recordings_dir: Path | None = None,
) -> ServiceResponse:
    """Validate and save recorded/uploaded audio strictly inside ``workspace_id``."""
    if not title or not title.strip():
        return ServiceResponse(400, False, "Please provide a Meeting Title before saving audio.")

    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    allowed_rl, rl_msg = check_and_consume("upload", ws_id)
    if not allowed_rl:
        return ServiceResponse(429, False, rl_msg or "Upload rate limit reached.")

    import hashlib

    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    if not allow_duplicate and raw_bytes:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        existing = find_meeting_by_media_hash(digest, workspace_id=ws_id, db_path=target_db)
        if existing is not None:
            return ServiceResponse(
                409,
                False,
                (
                    f"This exact audio file was already uploaded as Meeting #{existing['id']} "
                    f"('{existing['title']}'). Enable 'Allow duplicate upload' to save a separate copy."
                ),
                data={"duplicate_meeting_id": existing["id"], "duplicate_title": existing["title"]},
            )

    try:
        audio_meta = save_audio_bytes(
            raw_bytes=raw_bytes,
            original_filename=original_filename,
            mime_type=mime_type,
            input_source=input_source,
            recordings_dir=recordings_dir,
        )
    except AudioValidationError as exc:
        return ServiceResponse(400, False, str(exc))
    except RuntimeError as exc:
        return ServiceResponse(500, False, str(exc))

    dur = audio_meta.get("audio_duration_seconds")
    if dur is not None and float(dur) > float(config.MAX_AUDIO_DURATION_SECONDS):
        from utils.audio_storage import delete_audio_file

        delete_audio_file(audio_meta.get("audio_file_path"), recordings_dir=recordings_dir)
        max_min = int(config.MAX_AUDIO_DURATION_SECONDS // 60)
        return ServiceResponse(400, False, f"Audio duration exceeds the {max_min}-minute maximum limit.")

    try:
        meeting_id = create_audio_meeting_record(
            title=title,
            meeting_date=meeting_date,
            audio_metadata=audio_meta,
            participants=participants,
            description=description,
            workspace_id=ws_id,
            db_path=target_db,
        )
    except (ValueError, RuntimeError) as exc:
        return ServiceResponse(500, False, f"Failed to persist audio meeting metadata: {exc}")

    return ServiceResponse(
        201,
        True,
        "Audio file saved safely.",
        data={
            "meeting_id": meeting_id,
            **audio_meta,
        },
    )


def save_video_meeting(
    title: str,
    meeting_date: str | None,
    raw_bytes: bytes,
    original_filename: str | None = None,
    mime_type: str | None = None,
    participants: str | None = None,
    description: str | None = None,
    allow_duplicate: bool = False,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
    videos_dir: Path | None = None,
) -> ServiceResponse:
    """Validate and save an uploaded video strictly inside ``workspace_id``."""
    if not title or not title.strip():
        return ServiceResponse(400, False, "Please provide a Meeting Title before saving the video.")

    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    allowed_rl, rl_msg = check_and_consume("upload", ws_id)
    if not allowed_rl:
        return ServiceResponse(429, False, rl_msg or "Upload rate limit reached.")

    import hashlib

    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    if not allow_duplicate and raw_bytes:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        existing = find_meeting_by_media_hash(digest, workspace_id=ws_id, db_path=target_db)
        if existing is not None:
            return ServiceResponse(
                409,
                False,
                (
                    f"This exact video file was already uploaded as Meeting #{existing['id']} "
                    f"('{existing['title']}'). Enable 'Allow duplicate upload' to save a separate copy."
                ),
                data={"duplicate_meeting_id": existing["id"], "duplicate_title": existing["title"]},
            )

    try:
        video_meta = save_video_bytes(
            raw_bytes=raw_bytes,
            original_filename=original_filename,
            mime_type=mime_type,
            videos_dir=videos_dir,
        )
    except AudioValidationError as exc:
        return ServiceResponse(400, False, str(exc))
    except RuntimeError as exc:
        return ServiceResponse(500, False, str(exc))

    try:
        meeting_id = create_video_meeting_record(
            title=title,
            meeting_date=meeting_date,
            video_metadata=video_meta,
            participants=participants,
            description=description,
            workspace_id=ws_id,
            db_path=target_db,
        )
    except (ValueError, RuntimeError) as exc:
        return ServiceResponse(500, False, f"Failed to persist video meeting metadata: {exc}")

    return ServiceResponse(
        201,
        True,
        "Video uploaded and saved safely.",
        data={
            "meeting_id": meeting_id,
            **video_meta,
        },
    )


def extract_audio_for_meeting(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
    videos_dir: Path | None = None,
    recordings_dir: Path | None = None,
) -> ServiceResponse:
    """Extract a mono 16 kHz WAV track from a saved meeting video inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")

    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    details = get_meeting_details(valid_id, workspace_id=ws_id, db_path=target_db)
    if details is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")

    meeting = details["meeting"]
    video_path_str = meeting.get("video_file_path")
    if not video_path_str:
        return ServiceResponse(422, False, f"Meeting #{valid_id} has no uploaded video file.")

    safe_video = resolve_safe_video_path(video_path_str, videos_dir=videos_dir)
    if safe_video is None or not safe_video.is_file():
        err_msg = "Original uploaded video file could not be located."
        update_meeting_media_status(valid_id, "failed", processing_error=err_msg, workspace_id=ws_id, db_path=target_db)
        return ServiceResponse(404, False, err_msg, data={"meeting_id": valid_id})

    update_meeting_media_status(valid_id, "extracting", processing_error=None, workspace_id=ws_id, db_path=target_db)
    try:
        audio_meta = extract_audio_from_video(safe_video, output_dir=recordings_dir)
    except VideoProcessingError as exc:
        update_meeting_media_status(valid_id, "failed", processing_error=str(exc), workspace_id=ws_id, db_path=target_db)
        return ServiceResponse(
            exc.status_code,
            False,
            f"{exc} Original video is preserved safely.",
            data={"meeting_id": valid_id, "error_code": exc.code, "transcription_status": "failed"},
        )

    update_meeting_media_status(
        valid_id,
        "audio_ready",
        processing_error=None,
        extracted_audio_meta=audio_meta,
        workspace_id=ws_id,
        db_path=target_db,
    )
    return ServiceResponse(
        200,
        True,
        "Audio extracted from video successfully.",
        data={"meeting_id": valid_id, "transcription_status": "audio_ready", **audio_meta},
    )


def transcribe_and_save_meeting(
    meeting_id: int,
    stt_provider_name: str | None = None,
    language: str | None = None,
    transcriber: AudioTranscriber | None = None,
    override_transcript_text: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
    recordings_dir: Path | None = None,
) -> ServiceResponse:
    """Transcribe a saved audio/video meeting strictly inside ``workspace_id``."""
    valid_id = _validate_meeting_id(meeting_id)
    if valid_id is None:
        return ServiceResponse(400, False, "Invalid meeting_id. Must be a positive integer.")

    ws_id = workspace_id or DEFAULT_WORKSPACE_ID
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    details = get_meeting_details(valid_id, workspace_id=ws_id, db_path=target_db)
    if details is None:
        return ServiceResponse(404, False, f"Meeting #{valid_id} was not found.")

    meeting = details["meeting"]
    audio_path_str = meeting.get("extracted_audio_path") or meeting.get("audio_file_path")

    provider_used: str | None = meeting.get("transcription_provider")
    model_used: str | None = meeting.get("transcription_model")
    detected_language: str | None = None

    if override_transcript_text is not None and override_transcript_text.strip():
        raw_transcript = override_transcript_text
    else:
        if transcriber is None:
            allowed_rl, rl_msg = check_and_consume("stt", ws_id)
            if not allowed_rl:
                return ServiceResponse(429, False, rl_msg or "Transcription rate limit reached.")
        if not audio_path_str:
            err = f"Meeting #{valid_id} has no saved or extracted audio to transcribe."
            update_meeting_media_status(valid_id, "failed", processing_error=err, workspace_id=ws_id, db_path=target_db)
            return ServiceResponse(422, False, err)
        safe_path = resolve_safe_audio_path(audio_path_str, recordings_dir=recordings_dir)
        if safe_path is None or not safe_path.is_file():
            err = "Saved audio file could not be located."
            update_meeting_media_status(valid_id, "failed", processing_error=err, workspace_id=ws_id, db_path=target_db)
            return ServiceResponse(404, False, err)

        update_meeting_media_status(valid_id, "transcribing", processing_error=None, workspace_id=ws_id, db_path=target_db)
        try:
            stt_result = transcribe_audio_file(
                audio_path=safe_path,
                mime_type=str(meeting.get("audio_mime_type") or "audio/wav"),
                provider_name=stt_provider_name,
                language=language,
                transcriber=transcriber,
            )
        except AudioTranscriptionError as exc:
            update_meeting_media_status(valid_id, "failed", processing_error=str(exc), workspace_id=ws_id, db_path=target_db)
            return ServiceResponse(
                exc.status_code if 400 <= exc.status_code <= 599 else 503,
                False,
                f"{exc} Your original file is safely preserved — you can retry transcription.",
                data={"meeting_id": valid_id, "transcription_status": "failed"},
            )

        raw_transcript = stt_result.raw_transcript_text
        provider_used = stt_result.provider_name
        model_used = stt_result.model_name
        detected_language = stt_result.language

    processed = process_transcript(
        raw_transcript,
        source_name=meeting.get("audio_filename") or meeting.get("video_filename") or "media_transcript.txt",
    )
    if processed.is_empty:
        err = "No processable sentences were produced from the transcript."
        update_meeting_media_status(valid_id, "failed", processing_error=err, workspace_id=ws_id, db_path=target_db)
        return ServiceResponse(
            422,
            False,
            f"{err} Your original file is safely preserved.",
            data={"meeting_id": valid_id, "transcription_status": "failed"},
        )

    sent_count = attach_transcript_to_meeting(
        meeting_id=valid_id,
        raw_text=processed.original_transcript,
        sentences=processed.sentences,
        source_filename=meeting.get("audio_filename") or meeting.get("video_filename") or "media_transcript.txt",
        transcription_provider=provider_used,
        transcription_model=model_used,
        workspace_id=ws_id,
        db_path=target_db,
    )
    return ServiceResponse(
        200,
        True,
        f"Transcribed and processed {sent_count} indexed sentence(s).",
        data={
            "meeting_id": valid_id,
            "sentence_count": sent_count,
            "provider": provider_used,
            "model": model_used,
            "language": detected_language,
            "raw_transcript": processed.original_transcript,
            "warnings": processed.warnings,
            "transcription_status": "completed",
        },
    )


def process_recorded_meeting(
    meeting_id: int,
    analyze_immediately: bool = True,
    stt_provider_name: str | None = None,
    language: str | None = None,
    transcriber: AudioTranscriber | None = None,
    ai_provider: AIProvider | None = None,
    override_transcript_text: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
    recordings_dir: Path | None = None,
) -> ServiceResponse:
    """Orchestrate full recorded meeting workflow strictly inside ``workspace_id``."""
    stt_resp = transcribe_and_save_meeting(
        meeting_id=meeting_id,
        stt_provider_name=stt_provider_name,
        language=language,
        transcriber=transcriber,
        override_transcript_text=override_transcript_text,
        workspace_id=workspace_id,
        db_path=db_path,
        recordings_dir=recordings_dir,
    )
    if not stt_resp.ok or not analyze_immediately:
        return stt_resp

    analysis_resp = start_meeting_analysis(
        meeting_id=meeting_id,
        force_retry=True,
        provider=ai_provider,
        workspace_id=workspace_id,
        db_path=db_path,
    )
    if not analysis_resp.ok:
        return ServiceResponse(
            analysis_resp.status_code,
            False,
            f"Recording & transcript saved ({stt_resp.data['sentence_count']} sentences), "
            f"but Gemini analysis failed: {analysis_resp.message}",
            data={
                **stt_resp.data,
                "analysis_status": "failed",
            },
        )
    return ServiceResponse(
        200,
        True,
        "Recording transcribed and analyzed successfully.",
        data={
            **stt_resp.data,
            **analysis_resp.data,
        },
    )
