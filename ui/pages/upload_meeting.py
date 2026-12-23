"""Page 2: Upload Audio, Video, or Meeting Transcript with Phase 3/4/5 pipeline integration."""

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from database import get_meeting_details, save_meeting_with_transcript
from modules.audio_transcriber import get_stt_provider_status, resolve_stt_provider_name
from modules.transcript_processor import (
    TranscriptValidationError,
    process_transcript,
    read_uploaded_transcript,
)
from modules.video_processor import get_ffmpeg_status
from services.analysis_service import (
    extract_audio_for_meeting,
    save_audio_meeting,
    save_video_meeting,
    start_meeting_analysis,
    transcribe_and_save_meeting,
)
from ui.components import (
    navigate_to,
    render_hero,
    render_kpi_card,
    render_section_header,
    render_speaker_turns_preview,
    render_transcript_preview,
)
from utils.audio_storage import (
    AudioValidationError,
    analyze_wav_signal,
    get_wav_duration_seconds,
    resolve_safe_audio_path,
    resolve_safe_video_path,
    validate_audio_bytes,
    validate_video_bytes,
)
from utils.helpers import load_text_file
from utils.workspace import get_current_workspace_id


def _load_sample_into_state() -> None:
    """Callback that populates the paste fields with the sample meeting file."""
    try:
        sample_text = load_text_file(config.SAMPLE_TRANSCRIPT_PATH)
        st.session_state["upload_paste_text"] = sample_text
        if not st.session_state.get("upload_meeting_title", "").strip():
            st.session_state["upload_meeting_title"] = (
                "Capstone Project Sprint Planning - Smart Campus Resource Finder"
            )
    except (FileNotFoundError, RuntimeError) as exc:
        st.session_state["upload_load_error"] = str(exc)


def _format_duration(seconds: float | None) -> str:
    """Format media duration cleanly as MM:SS or Hh MMm SSs."""
    if seconds is None or seconds < 0:
        return "—"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}:{secs:02d}"


def _render_active_media_workflow(
    active_details: dict,
    selected_stt: str,
    language_hint: str | None,
) -> None:
    """Render state-aware Extract / Transcribe / Review / Analyze controls for saved media."""
    ws_id = get_current_workspace_id()
    m = active_details["meeting"]
    transcripts = active_details["transcripts"]
    mid = int(m["id"])
    input_source = str(m.get("input_source") or "audio_upload")
    tr_status = str(m.get("transcription_status") or "not_started")
    proc_err = m.get("processing_error")

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        top_l, top_r = st.columns([3.0, 1.1], vertical_alignment="center")
        with top_l:
            render_section_header(
                f"Active Uploaded Meeting: #{mid} — {m['title']}",
                (
                    f"Source: {input_source.replace('_', ' ').title()} • "
                    f"Processing Status: {tr_status.replace('_', ' ').title()} • "
                    f"Meeting Status: {str(m['status']).title()}"
                ),
            )
        with top_r:
            if st.button("Upload Another", type="secondary", width="stretch", key="btn_media_clear_active"):
                st.session_state.pop("upload_active_media_meeting_id", None)
                st.rerun()

        if proc_err:
            st.error(f"Last step error: {proc_err}")

        # Show preserved original media playback
        safe_video = resolve_safe_video_path(m.get("video_file_path")) if m.get("video_file_path") else None
        audio_rel = m.get("extracted_audio_path") or m.get("audio_file_path")
        safe_audio = resolve_safe_audio_path(audio_rel) if audio_rel else None

        if safe_video and safe_video.is_file():
            with st.expander("Original Uploaded Video Preview", expanded=not bool(safe_audio)):
                st.video(safe_video.read_bytes(), format=m.get("video_mime_type") or "video/mp4")
        if safe_audio and safe_audio.is_file():
            st.markdown(
                f"**Ready Audio:** `{m.get('audio_filename') or Path(safe_audio).name}` "
                f"• Duration: **{_format_duration(m.get('audio_duration_seconds'))}**"
            )
            st.audio(safe_audio.read_bytes(), format=m.get("audio_mime_type") or "audio/wav")

        # State-aware action buttons
        has_video = bool(m.get("video_file_path"))
        has_audio = bool(audio_rel)
        has_transcript = bool(transcripts) or bool((m.get("raw_transcript") or "").strip())

        btn_cols = st.columns(4)
        col_idx = 0

        if has_video and not has_audio:
            with btn_cols[col_idx]:
                if st.button("🎬  Extract Audio", type="primary", width="stretch", key=f"btn_extract_{mid}"):
                    with st.spinner("Extracting mono 16 kHz audio via FFmpeg..."):
                        ext_resp = extract_audio_for_meeting(mid, workspace_id=ws_id, db_path=config.DB_PATH)
                    if ext_resp.ok:
                        st.session_state["upload_media_flash"] = ext_resp.message
                    else:
                        st.session_state["upload_media_error"] = ext_resp.message
                    st.rerun()
            col_idx += 1

        if has_audio and not has_transcript:
            label = "🔄  Retry Transcription" if tr_status == "failed" else "📝  Transcribe"
            with btn_cols[col_idx]:
                if st.button(label, type="primary", width="stretch", key=f"btn_transcribe_{mid}"):
                    with st.spinner(f"Transcribing audio via {selected_stt}..."):
                        tr_resp = transcribe_and_save_meeting(
                            meeting_id=mid,
                            stt_provider_name=selected_stt,
                            language=language_hint,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                    if tr_resp.ok:
                        st.session_state["upload_media_flash"] = tr_resp.message
                    else:
                        st.session_state["upload_media_error"] = tr_resp.message
                    st.rerun()
            col_idx += 1

        if has_audio and has_transcript:
            with btn_cols[col_idx]:
                if st.button("🔄  Retry Transcription", type="secondary", width="stretch", key=f"btn_retranscribe_{mid}"):
                    with st.spinner(f"Re-transcribing audio via {selected_stt}..."):
                        tr_resp = transcribe_and_save_meeting(
                            meeting_id=mid,
                            stt_provider_name=selected_stt,
                            language=language_hint,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                    if tr_resp.ok:
                        st.session_state["upload_media_flash"] = tr_resp.message
                    else:
                        st.session_state["upload_media_error"] = tr_resp.message
                    st.rerun()
            col_idx += 1

        if has_transcript:
            with btn_cols[col_idx]:
                if st.button("🧠  Analyze Meeting", type="primary", width="stretch", key=f"btn_media_analyze_{mid}"):
                    with st.spinner("Running Gemini meeting analysis..."):
                        an_resp = start_meeting_analysis(mid, force_retry=True, workspace_id=ws_id, db_path=config.DB_PATH)
                    if an_resp.ok:
                        st.session_state["analysis_flash"] = an_resp.message
                        navigate_to("Meeting Analysis", selected_meeting_id=mid)
                    else:
                        st.session_state["upload_media_error"] = an_resp.message
                        st.rerun()
            col_idx += 1

        with btn_cols[min(col_idx, 3)]:
            if st.button("Open in History →", type="secondary", width="stretch", key=f"btn_media_hist_{mid}"):
                navigate_to("Meeting History", selected_meeting_id=mid)

        # Transcript review & Phase 3 evidence preview
        raw_stored = m.get("raw_transcript") or ""
        if raw_stored.strip():
            t_prev, t_edit = st.tabs([f"Processed Sentences ({len(transcripts)})", "Review / Edit Transcript"])
            with t_prev:
                render_transcript_preview(transcripts)
            with t_edit:
                st.caption(
                    "Review or correct the transcript (and optionally add explicit speaker labels "
                    "like `[00:12] Speaker: ...`) before clicking Save Reviewed Transcript."
                )
                edited = st.text_area(
                    "Transcript Text",
                    value=raw_stored,
                    height=240,
                    key=f"media_edit_tr_{mid}",
                )
                if st.button("Save Reviewed Transcript", type="secondary", key=f"btn_save_rev_{mid}"):
                    rev_resp = transcribe_and_save_meeting(
                        meeting_id=mid,
                        override_transcript_text=edited,
                        workspace_id=ws_id,
                        db_path=config.DB_PATH,
                    )
                    if rev_resp.ok:
                        st.session_state["upload_media_flash"] = rev_resp.message
                    else:
                        st.session_state["upload_media_error"] = rev_resp.message
                    st.rerun()


def render_upload_meeting_page() -> None:
    """Render the unified Phase 5 Audio, Video & Transcript Upload page."""
    ws_id = get_current_workspace_id()
    render_hero(
        badge="Phase 5 • Audio, Video & Transcript Intake",
        title="Upload Meeting",
        subtitle=(
            "Upload recorded meeting audio (MP3, WAV, M4A, OGG, WEBM), video (MP4, MOV, MKV, WEBM), "
            "or text transcripts. Extract audio via FFmpeg, transcribe via Faster-Whisper or Gemini, "
            "review sentences, and run the existing Phase 4 analysis pipeline."
        ),
    )

    if st.session_state.get("upload_load_error"):
        st.error(f"Could not load sample transcript: {st.session_state.pop('upload_load_error')}")
    if st.session_state.get("upload_media_flash"):
        st.success(st.session_state.pop("upload_media_flash"))
    if st.session_state.get("upload_media_error"):
        st.error(st.session_state.pop("upload_media_error"))

    last_saved = st.session_state.get("last_saved_meeting")
    if last_saved:
        success_col, analyze_col, hist_col = st.columns([2.4, 1.0, 1.0], vertical_alignment="center")
        with success_col:
            st.success(
                f"Saved **{last_saved['title']}** (Meeting ID: `#{last_saved['id']}`) "
                f"with **{last_saved['sentences']}** indexed sentence(s) across "
                f"**{last_saved['turns']}** turn(s) to SQLite."
            )
        with analyze_col:
            if st.button("🧠  Analyze Meeting", type="primary", width="stretch", key="analyze_saved_meeting"):
                saved_id = last_saved["id"]
                st.session_state.pop("last_saved_meeting", None)
                navigate_to("Meeting Analysis", selected_meeting_id=saved_id)
        with hist_col:
            if st.button("View in History →", type="secondary", width="stretch", key="goto_saved_meeting"):
                saved_id = last_saved["id"]
                st.session_state.pop("last_saved_meeting", None)
                navigate_to("Meeting History", selected_meeting_id=saved_id)

    with st.container(border=True):
        render_section_header("Meeting Details", "Provide meeting title, date, and optional metadata.")
        meta_col1, meta_col2 = st.columns([2.2, 1])
        with meta_col1:
            meeting_title = st.text_input(
                "Meeting Title *",
                placeholder="e.g., Sprint 4 Planning – Capstone Team",
                key="upload_meeting_title",
            )
        with meta_col2:
            meeting_date = st.date_input(
                "Meeting Date",
                value=date.today(),
                key="upload_meeting_date",
            )
        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            participants = st.text_input(
                "Participants (optional)",
                placeholder="e.g., Aarav, Priya, Rohan",
                key="upload_meeting_participants",
            )
        with opt_col2:
            description = st.text_input(
                "Description (optional)",
                placeholder="Brief note about meeting purpose or context",
                key="upload_meeting_description",
            )

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        render_section_header("Upload Source", "Choose Audio, Video, or Transcript intake.")
        input_mode = st.radio(
            "Input Method",
            options=["Upload Audio", "Upload Video", "Upload TXT File", "Paste Transcript"],
            horizontal=True,
            label_visibility="collapsed",
            key="upload_input_mode",
        )

        # Shared STT selection for Audio / Video modes
        default_stt = resolve_stt_provider_name()
        stt_options = ["faster_whisper", "gemini"]
        selected_stt = stt_options[stt_options.index(default_stt)] if default_stt in stt_options else "faster_whisper"
        language_hint: str | None = None

        if input_mode in {"Upload Audio", "Upload Video"}:
            s_col, l_col = st.columns([1.8, 1])
            with s_col:
                selected_stt = st.selectbox(
                    "Transcription Engine",
                    options=stt_options,
                    index=stt_options.index(default_stt) if default_stt in stt_options else 0,
                    format_func=lambda v: (
                        "Local Offline — Faster-Whisper"
                        if v == "faster_whisper"
                        else "Cloud Multimodal — Gemini"
                    ),
                    key="upload_stt_provider",
                )
            with l_col:
                lang_raw = st.text_input(
                    "Language Hint (optional)",
                    placeholder="e.g., en (blank = auto)",
                    key="upload_language_hint",
                )
                language_hint = lang_raw.strip() or None

            stt_status = get_stt_provider_status(selected_stt)
            if stt_status["ready"]:
                st.success(f"STT Ready: {stt_status['detail']}")
            else:
                st.warning(f"STT Setup Needed: {stt_status['detail']}")

        # ---------------- AUDIO UPLOAD MODE ----------------
        if input_mode == "Upload Audio":
            max_audio_mb = config.MAX_AUDIO_BYTES // (1024 * 1024)
            audio_file = st.file_uploader(
                f"Upload audio file ({', '.join(config.SUPPORTED_AUDIO_EXTENSIONS)}, max {max_audio_mb} MB)",
                type=[e.lstrip(".") for e in config.SUPPORTED_AUDIO_EXTENSIONS],
                accept_multiple_files=False,
                key="upload_audio_file_widget",
            )
            allow_dup = st.checkbox("Allow duplicate upload (if same file already exists)", key="upload_audio_allow_dup")

            if audio_file is not None:
                raw_bytes = audio_file.getvalue()
                fname = audio_file.name
                mime = getattr(audio_file, "type", None) or None
                try:
                    ext, canonical_mime = validate_audio_bytes(raw_bytes, filename=fname, mime_type=mime)
                except AudioValidationError as exc:
                    st.error(str(exc))
                else:
                    sig = analyze_wav_signal(raw_bytes) if ext == ".wav" else None
                    dur = sig["duration_seconds"] if sig else (get_wav_duration_seconds(raw_bytes) if ext == ".wav" else None)

                    k1, k2, k3, k4 = st.columns(4)
                    with k1:
                        render_kpi_card("Format", ext.upper().lstrip("."), "🎵")
                    with k2:
                        render_kpi_card("File Size", f"{len(raw_bytes) / (1024 * 1024):.2f} MB", "💾")
                    with k3:
                        render_kpi_card("Duration", _format_duration(dur), "⏱️")
                    with k4:
                        render_kpi_card("Engine", "Whisper" if selected_stt == "faster_whisper" else "Gemini", "🤖")
                    st.caption(f"File: `{fname}` • MIME: `{canonical_mime}`")
                    if sig and sig["is_digital_zero"]:
                        st.warning("This WAV file contains 100% digital silence (no audible speech detected).")
                    st.audio(raw_bytes, format=canonical_mime)

                    if st.button("⬆️  Upload File & Save Meeting", type="primary", key="btn_upload_save_audio"):
                        if not meeting_title.strip():
                            st.warning("Please enter a **Meeting Title** before saving.")
                        else:
                            resp = save_audio_meeting(
                                title=meeting_title,
                                meeting_date=meeting_date.isoformat() if meeting_date else None,
                                raw_bytes=raw_bytes,
                                original_filename=fname,
                                mime_type=canonical_mime,
                                input_source="audio_upload",
                                participants=participants,
                                description=description,
                                allow_duplicate=allow_dup,
                                workspace_id=ws_id,
                                db_path=config.DB_PATH,
                            )
                            if resp.ok:
                                mid = int(resp.data["meeting_id"])
                                st.session_state["upload_active_media_meeting_id"] = mid
                                st.session_state["selected_meeting_id"] = mid
                                st.session_state["upload_media_flash"] = (
                                    f"Uploaded and saved **{meeting_title.strip()}** (Meeting #{mid}). "
                                    "Click **Transcribe** below to generate the transcript."
                                )
                                st.rerun()
                            else:
                                st.error(resp.message)

        # ---------------- VIDEO UPLOAD MODE ----------------
        elif input_mode == "Upload Video":
            ff_status = get_ffmpeg_status()
            if ff_status["available"]:
                st.success(f"FFmpeg Ready: `{ff_status['version'] or ff_status['ffmpeg_path']}`")
            else:
                st.warning(
                    f"FFmpeg is not installed yet — video upload & storage still work, but audio "
                    f"extraction requires FFmpeg. {ff_status['install_hint']}"
                )

            max_video_mb = config.MAX_VIDEO_BYTES // (1024 * 1024)
            video_file = st.file_uploader(
                f"Upload video file ({', '.join(config.SUPPORTED_VIDEO_EXTENSIONS)}, max {max_video_mb} MB)",
                type=[e.lstrip(".") for e in config.SUPPORTED_VIDEO_EXTENSIONS],
                accept_multiple_files=False,
                key="upload_video_file_widget",
            )
            allow_dup_v = st.checkbox("Allow duplicate upload (if same file already exists)", key="upload_video_allow_dup")

            if video_file is not None:
                raw_vbytes = video_file.getvalue()
                vname = video_file.name
                vmime = getattr(video_file, "type", None) or None
                try:
                    vext, vcanonical_mime = validate_video_bytes(raw_vbytes, filename=vname, mime_type=vmime)
                except AudioValidationError as exc:
                    st.error(str(exc))
                else:
                    k1, k2, k3, k4 = st.columns(4)
                    with k1:
                        render_kpi_card("Format", vext.upper().lstrip("."), "🎬")
                    with k2:
                        render_kpi_card("File Size", f"{len(raw_vbytes) / (1024 * 1024):.2f} MB", "💾")
                    with k3:
                        render_kpi_card("FFmpeg", "Ready" if ff_status["available"] else "Missing", "⚙️")
                    with k4:
                        render_kpi_card("Engine", "Whisper" if selected_stt == "faster_whisper" else "Gemini", "🤖")
                    st.caption(f"File: `{vname}` • MIME: `{vcanonical_mime}` (duration detected during FFmpeg extraction)")
                    st.video(raw_vbytes, format=vcanonical_mime)

                    if st.button("⬆️  Upload Video & Save Meeting", type="primary", key="btn_upload_save_video"):
                        if not meeting_title.strip():
                            st.warning("Please enter a **Meeting Title** before saving.")
                        else:
                            resp = save_video_meeting(
                                title=meeting_title,
                                meeting_date=meeting_date.isoformat() if meeting_date else None,
                                raw_bytes=raw_vbytes,
                                original_filename=vname,
                                mime_type=vcanonical_mime,
                                participants=participants,
                                description=description,
                                allow_duplicate=allow_dup_v,
                                workspace_id=ws_id,
                                db_path=config.DB_PATH,
                            )
                            if resp.ok:
                                mid = int(resp.data["meeting_id"])
                                st.session_state["upload_active_media_meeting_id"] = mid
                                st.session_state["selected_meeting_id"] = mid
                                st.session_state["upload_media_flash"] = (
                                    f"Uploaded and preserved original video for **{meeting_title.strip()}** (Meeting #{mid}). "
                                    "Click **Extract Audio** below to continue."
                                )
                                st.rerun()
                            else:
                                st.error(resp.message)

        # ---------------- EXISTING TRANSCRIPT MODES ----------------
        else:
            transcript_text = ""
            source_filename: str | None = None
            upload_error: str | None = None

            if input_mode == "Upload TXT File":
                uploaded_file = st.file_uploader(
                    "Upload meeting transcript (.txt)",
                    type=["txt"],
                    accept_multiple_files=False,
                    key="upload_txt_file",
                    help="UTF-8, UTF-16, or Latin-1 plain text meeting transcripts (.txt).",
                )
                if uploaded_file is not None:
                    source_filename = uploaded_file.name
                    try:
                        transcript_text = read_uploaded_transcript(uploaded_file, filename=uploaded_file.name)
                    except TranscriptValidationError as exc:
                        upload_error = str(exc)
                        st.error(upload_error)
            else:
                paste_top_l, paste_top_r = st.columns([3, 1], vertical_alignment="center")
                with paste_top_l:
                    st.caption(
                        "Supports `[10:05] Speaker: message`, `Speaker: message`, multiline turns, "
                        "and unattributed lines (no speakers invented)."
                    )
                with paste_top_r:
                    st.button(
                        "Load Sample Transcript",
                        type="secondary",
                        width="stretch",
                        on_click=_load_sample_into_state,
                        key="btn_load_sample",
                    )

                transcript_text = st.text_area(
                    "Paste Meeting Transcript *",
                    height=230,
                    placeholder="[10:00] Aarav Sharma: Let's finalize our Sprint 1 scope...",
                    key="upload_paste_text",
                )
                source_filename = "pasted_transcript.txt" if transcript_text.strip() else None

            action_col, info_col = st.columns([1.25, 2.75], vertical_alignment="center")
            with action_col:
                save_clicked = st.button(
                    "💾  Save Processed Transcript",
                    type="primary",
                    width="stretch",
                    key="btn_save_meeting",
                )
            with info_col:
                st.caption(
                    "Preserves verbatim original text alongside cleaned speaker-attributed "
                    "sentences with unique IDs (`S001`, `S002`, ...) and line numbers."
                )

            processed = process_transcript(transcript_text, source_name=source_filename) if transcript_text else None

            if save_clicked:
                validation_errors: list[str] = []
                if not meeting_title.strip():
                    validation_errors.append("Please enter a **Meeting Title** before saving.")
                if upload_error:
                    validation_errors.append(f"Please fix the uploaded file error first: {upload_error}")
                elif not transcript_text.strip():
                    validation_errors.append("Please **upload a .txt file** or **paste transcript text** before saving.")
                elif processed is not None and processed.is_empty:
                    validation_errors.append(
                        "No dialogue sentences were detected in the transcript. Please provide readable meeting text."
                    )

                if validation_errors:
                    for err in validation_errors:
                        st.warning(err)
                elif processed is not None:
                    try:
                        meeting_id = save_meeting_with_transcript(
                            title=meeting_title,
                            meeting_date=meeting_date.isoformat() if meeting_date else None,
                            raw_text=processed.original_transcript,
                            sentences=processed.sentences,
                            source_filename=source_filename,
                            participants=participants,
                            description=description,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                        st.session_state["last_saved_meeting"] = {
                            "id": meeting_id,
                            "title": meeting_title.strip(),
                            "sentences": processed.stats["sentences"],
                            "turns": processed.stats["turns"],
                        }
                        st.rerun()
                    except (ValueError, RuntimeError) as exc:
                        st.error(f"Could not save processed meeting: {exc}")

            # Live Phase 3 preview section for Transcript modes
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            render_section_header(
                "Processed Transcript Preview",
                "Deterministic speaker separation, sentence indexing, and source evidence.",
            )
            stats = processed.stats if processed else {
                "turns": 0,
                "sentences": 0,
                "speakers": 0,
                "unattributed_sentences": 0,
            }
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                render_kpi_card("Speaker Turns", stats["turns"], "💬")
            with p2:
                render_kpi_card("Indexed Sentences", stats["sentences"], "🧾")
            with p3:
                render_kpi_card("Identified Speakers", stats["speakers"], "👥")
            with p4:
                render_kpi_card("Unattributed", stats["unattributed_sentences"], "❔")

            if processed and processed.warnings:
                for warn in processed.warnings:
                    st.info(f"ℹ️ {warn}")

            if processed and processed.metadata_lines:
                with st.expander(f"Detected Header Metadata ({len(processed.metadata_lines)} line(s))", expanded=False):
                    for line_no, text in processed.metadata_lines:
                        st.markdown(f"- **Line {line_no}:** `{text}`")

            sent_tab, turn_tab, table_tab, raw_tab = st.tabs(
                ["Sentences & Evidence", "Speaker-by-Speaker Turns", "Evidence Table", "Original Raw Text"]
            )
            with sent_tab:
                render_transcript_preview(processed.sentences if processed else [])
            with turn_tab:
                render_speaker_turns_preview(processed.turns if processed else [])
            with table_tab:
                if processed and processed.sentences:
                    evidence_df = pd.DataFrame(
                        [
                            {
                                "Sentence ID": s.sentence_id,
                                "Line #": s.line_number,
                                "Turn": s.turn_id,
                                "Speaker": s.speaker or "—",
                                "Timestamp": s.timestamp or "—",
                                "Cleaned Sentence": s.cleaned_text,
                                "Original Source Text": s.original_text,
                            }
                            for s in processed.sentences
                        ]
                    )
                    st.dataframe(evidence_df, width="stretch", hide_index=True)
                else:
                    st.info("No processed sentences to display yet.")
            with raw_tab:
                if transcript_text.strip():
                    st.text_area(
                        "Original Raw Transcript",
                        value=transcript_text,
                        height=280,
                        disabled=True,
                        label_visibility="collapsed",
                        key="upload_raw_preview_box",
                    )
                else:
                    st.info("No transcript text loaded yet.")

    # Render active saved audio/video workflow panel (state-aware Extract / Transcribe / Analyze)
    active_mid = st.session_state.get("upload_active_media_meeting_id")
    if active_mid:
        active_details = get_meeting_details(int(active_mid), workspace_id=ws_id, db_path=config.DB_PATH)
        if active_details is None:
            st.session_state.pop("upload_active_media_meeting_id", None)
        else:
            _render_active_media_workflow(active_details, selected_stt, language_hint)
