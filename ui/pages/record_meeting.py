"""Page: Live In-Person Meeting Recording & Speech-to-Text (Phase 6)."""

from datetime import date

import streamlit as st

import config
from database import get_meeting_details, list_meetings
from modules.audio_transcriber import get_stt_provider_status, resolve_stt_provider_name
from services.analysis_service import (
    process_recorded_meeting,
    save_audio_meeting,
    start_meeting_analysis,
    transcribe_and_save_meeting,
)
from ui.components import (
    navigate_to,
    render_hero,
    render_kpi_card,
    render_section_header,
    render_transcript_preview,
)
from ui.components_audio_recorder import mount_live_mic_recorder
from utils.audio_storage import (
    analyze_audio_signal,
    get_wav_duration_seconds,
    resolve_safe_audio_path,
)
from utils.workspace import get_current_workspace_id


def _format_duration(seconds: float | None) -> str:
    """Format duration cleanly for display cards."""
    if seconds is None or seconds < 0:
        return "—"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}:{secs:02d}"


def _is_recording_audible(signal_info: dict | None, min_duration_sec: float = 0.3) -> bool:
    """Return True only when decoded audio has real duration and non-silent signal."""
    if signal_info is None:
        return False
    if signal_info.get("is_digital_zero") or signal_info.get("is_silent"):
        return False
    dur = float(signal_info.get("duration_seconds") or 0.0)
    return dur >= min_duration_sec


def render_record_meeting_page() -> None:
    """Render the Phase 6 live microphone recording, validation, STT & Gemini analysis workflow."""
    render_hero(
        badge="Phase 6 • Live Capture & Speech-to-Text",
        title="Live Meeting Recording",
        subtitle=(
            "Capture real in-person speech with live microphone selection, permission status, "
            "and real-time volume metering. Silent or empty recordings are blocked automatically "
            "before transcription. Valid audio is transcribed via Faster-Whisper or Gemini."
        ),
    )

    st.info(
        "**Recording Consent Reminder:** Before starting a live recording in a physical meeting room, "
        "inform all participants and obtain their consent to record and process the conversation."
    )

    if st.session_state.get("live_meeting_flash"):
        st.success(st.session_state.pop("live_meeting_flash"))
    if st.session_state.get("live_meeting_error"):
        st.error(st.session_state.pop("live_meeting_error"))

    ws_id = get_current_workspace_id()
    # Allow resuming unfinished saved audio meetings after refresh
    active_meeting_id: int | None = st.session_state.get("live_active_meeting_id")
    if not active_meeting_id:
        try:
            all_meetings = list_meetings(workspace_id=ws_id, db_path=config.DB_PATH)
            draft_audio = [
                m
                for m in all_meetings
                if m.get("audio_file_path") and str(m.get("transcription_status") or "not_started") != "completed"
            ]
        except RuntimeError:
            draft_audio = []
        if draft_audio:
            with st.expander(f"Resume Unfinished Saved Recording ({len(draft_audio)})", expanded=False):
                opts = {int(m["id"]): f"#{m['id']} — {m['title']} [{m.get('transcription_status')}]" for m in draft_audio}
                r_col, b_col = st.columns([3, 1], vertical_alignment="bottom")
                with r_col:
                    pick_id = st.selectbox(
                        "Saved Recording",
                        options=list(opts.keys()),
                        format_func=lambda mid: opts[mid],
                        key="live_resume_picker",
                    )
                with b_col:
                    if st.button("Resume", type="secondary", width="stretch", key="btn_live_resume_pick"):
                        st.session_state["live_active_meeting_id"] = int(pick_id)
                        st.rerun()

    active_details = (
        get_meeting_details(int(active_meeting_id), workspace_id=ws_id, db_path=config.DB_PATH)
        if active_meeting_id
        else None
    )
    if active_meeting_id and active_details is None:
        st.session_state.pop("live_active_meeting_id", None)
        active_meeting_id = None

    # 1. Meeting Details & STT Provider Selection
    with st.container(border=True):
        render_section_header(
            "1. Meeting Details & Speech-to-Text Engine",
            "Choose offline Faster-Whisper (uses PyAV 19.1.0-compatible decoder) or cloud Gemini.",
        )
        c1, c2 = st.columns([2.2, 1])
        with c1:
            meeting_title = st.text_input(
                "Meeting Title *",
                value=str(active_details["meeting"]["title"]) if active_details else "",
                placeholder="e.g., Weekly Capstone Team Sync (Room 304)",
                key="live_meeting_title",
            )
        with c2:
            meeting_date = st.date_input(
                "Meeting Date",
                value=date.today(),
                key="live_meeting_date",
            )
        opt1, opt2 = st.columns(2)
        with opt1:
            participants = st.text_input(
                "Participants (optional)",
                value=str(active_details["meeting"].get("participants") or "") if active_details else "",
                placeholder="e.g., Priya, Rahul, Kiran",
                key="live_meeting_participants",
            )
        with opt2:
            description = st.text_input(
                "Description (optional)",
                value=str(active_details["meeting"].get("description") or "") if active_details else "",
                placeholder="Optional meeting notes or agenda",
                key="live_meeting_description",
            )

        p_col, l_col = st.columns([1.8, 1])
        default_provider = resolve_stt_provider_name()
        provider_options = ["faster_whisper", "gemini"]
        default_idx = provider_options.index(default_provider) if default_provider in provider_options else 0
        with p_col:
            selected_stt = st.selectbox(
                "Speech-to-Text Provider",
                options=provider_options,
                index=default_idx,
                format_func=lambda v: (
                    "Local Offline — Faster-Whisper (Audio stays on device)"
                    if v == "faster_whisper"
                    else "Cloud Multimodal — Gemini (Reuses existing GEMINI_API_KEY)"
                ),
                key="live_stt_provider",
            )
        with l_col:
            language_hint = st.text_input(
                "Language Hint (optional)",
                placeholder="e.g., en (blank = auto)",
                key="live_language_hint",
            )

        stt_status = get_stt_provider_status(selected_stt)
        if stt_status["ready"]:
            st.success(f"STT Ready: {stt_status['detail']}")
        else:
            st.warning(f"STT Setup Needed: {stt_status['detail']}")

    # 2. Live Audio Capture / Upload Card
    with st.container(border=True):
        render_section_header(
            "2. Record or Upload Meeting Audio",
            "Use the Direct Microphone Recorder (recommended) to select your mic and verify real-time voice levels.",
        )
        mode = st.radio(
            "Audio Source",
            options=[
                "Live Microphone Recorder (Recommended)",
                "Streamlit Built-in Mic (48 kHz)",
                "Upload Audio File (Long Meetings)",
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="live_audio_mode",
        )

        audio_bytes: bytes | None = None
        audio_filename: str | None = None
        audio_mime: str | None = None
        input_source = "audio_recording"

        if mode == "Live Microphone Recorder (Recommended)":
            rec_payload = mount_live_mic_recorder(key="live_mic_bidi_recorder")
            if rec_payload is not None:
                if rec_payload.get("too_large"):
                    st.warning(
                        f"Recording is {rec_payload['size_bytes'] / (1024 * 1024):.1f} MB (exceeds 18 MB direct browser transfer). "
                        "Click **Download WAV Backup** inside the recorder above and upload it under **Upload Audio File (Long Meetings)**."
                    )
                elif rec_payload.get("audio_bytes"):
                    # Persist captured bytes in session_state so subsequent reruns never lose the audio
                    st.session_state["live_captured_audio"] = {
                        "audio_bytes": rec_payload["audio_bytes"],
                        "filename": rec_payload["filename"],
                        "mime_type": rec_payload["mime_type"],
                        "track_label": rec_payload.get("track_label"),
                        "capture_engine": rec_payload.get("capture_engine"),
                        "interrupted": rec_payload.get("interrupted", False),
                        "diagnostics": rec_payload.get("diagnostics"),
                    }

            cached = st.session_state.get("live_captured_audio")
            if cached:
                audio_bytes = cached["audio_bytes"]
                audio_filename = cached["filename"]
                audio_mime = cached["mime_type"]
                input_source = "audio_recording"
                hdr_c1, hdr_c2 = st.columns([3.2, 1], vertical_alignment="center")
                with hdr_c1:
                    if cached.get("interrupted"):
                        st.warning("Recording was interrupted, but captured audio was preserved below.")
                    else:
                        st.caption(f"Captured from: `{cached.get('track_label') or 'Microphone'}`")
                with hdr_c2:
                    if st.button("Clear Recording", type="secondary", width="stretch", key="btn_clear_cached_audio"):
                        st.session_state.pop("live_captured_audio", None)
                        st.rerun()

        elif mode == "Streamlit Built-in Mic (48 kHz)":
            st.caption(
                "Uses Streamlit's built-in widget explicitly pinned to **48000 Hz** "
                "(avoids Streamlit 1.69.0's default 16 kHz resampler bug)."
            )
            recorded = st.audio_input(
                "In-Person Meeting Microphone (48 kHz WAV)",
                sample_rate=48000,
                key="live_mic_audio_input_48000",
                help="Grant microphone permission in your browser to record live speech.",
            )
            if recorded is not None:
                audio_bytes = recorded.getvalue()
                audio_filename = getattr(recorded, "name", None) or "live_meeting.wav"
                audio_mime = getattr(recorded, "type", None) or "audio/wav"
                input_source = "audio_recording"
        else:
            max_mb = config.MAX_AUDIO_BYTES // (1024 * 1024)
            uploaded = st.file_uploader(
                f"Upload audio recording ({', '.join(config.SUPPORTED_AUDIO_EXTENSIONS)}, max {max_mb} MB)",
                type=[ext.lstrip(".") for ext in config.SUPPORTED_AUDIO_EXTENSIONS],
                accept_multiple_files=False,
                key="live_audio_file_upload",
            )
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                audio_filename = uploaded.name
                audio_mime = getattr(uploaded, "type", None) or None
                input_source = "audio_upload"

        # Universal audio validation & playback preview
        signal_info = None
        audible_ok = False
        if audio_bytes:
            signal_info = analyze_audio_signal(audio_bytes, filename=audio_filename, mime_type=audio_mime)
            wav_dur = (
                signal_info["duration_seconds"]
                if signal_info is not None
                else (get_wav_duration_seconds(audio_bytes) if (audio_filename or "").lower().endswith(".wav") else None)
            )
            rate_label = f"{signal_info['sample_rate']} Hz" if signal_info else "—"
            peak_label = f"{signal_info['peak_ratio'] * 100:.1f}%" if signal_info else "—"
            audible_ok = _is_recording_audible(signal_info)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Recording Size", f"{len(audio_bytes) / (1024 * 1024):.2f} MB", "💾")
            with m2:
                render_kpi_card("Duration", _format_duration(wav_dur), "⏱️")
            with m3:
                render_kpi_card("Sample Rate", rate_label, "🎚️")
            with m4:
                render_kpi_card("Peak Signal", peak_label, "🔊")

            if signal_info is None:
                st.error(
                    "Could not decode audio content for signal verification. "
                    "The file may be corrupted or an unsupported codec. Please retry recording or upload a valid file."
                )
            elif signal_info["is_digital_zero"]:
                st.error(
                    f"**Silent recording blocked (0/{signal_info['total_samples']:,} non-zero samples, Peak 0.0%).** "
                    "Transcription is disabled so empty/silent audio is never treated as successful. "
                    "Pick a different microphone device, check Windows Sound Input mute/volume, and retry recording."
                )
            elif signal_info["is_silent"]:
                st.error(
                    f"**Audio is too quiet / nearly silent (Peak {signal_info['peak_ratio'] * 100:.2f}%).** "
                    "Increase microphone input gain or move closer to the speaker and retry recording."
                )
            elif float(signal_info["duration_seconds"] or 0.0) < 0.3:
                st.warning("Recording is shorter than 0.3 seconds. Please capture a longer spoken segment.")
            else:
                st.success(
                    f"**Audible speech confirmed!** Peak `{signal_info['peak_ratio'] * 100:.1f}%`, "
                    f"RMS `{signal_info['rms_ratio'] * 100:.2f}%`, "
                    f"`{signal_info['sample_rate']} Hz`, `{signal_info['duration_seconds']}s`."
                )

            st.audio(audio_bytes, format=audio_mime or "audio/wav")

            # Temporary detailed stage-by-stage diagnostics (JS capture -> Python decode)
            js_diag = (
                st.session_state.get("live_captured_audio", {}).get("diagnostics")
                if mode == "Live Microphone Recorder (Recommended)"
                else None
            )
            if js_diag or signal_info is not None:
                with st.expander("🔬 Audio Pipeline Diagnostics (Stage-by-Stage)", expanded=bool(not audible_ok)):
                    if js_diag:
                        st.markdown("**Browser Capture Diagnostics (JS):**")
                        st.json(js_diag)
                    st.markdown("**Python-Side Verification (Post Base64 / Upload):**")
                    st.json(
                        {
                            "filename": audio_filename,
                            "mime_type": audio_mime,
                            "received_bytes": len(audio_bytes),
                            "python_signal": signal_info,
                        }
                    )

        # Strict guard: Save & Transcribe / Full Analyze ONLY enabled when audible speech is verified
        can_save_valid = bool(audio_bytes) and audible_ok
        b1, b2, b3 = st.columns([1.2, 1.4, 1.6])
        with b1:
            save_only_clicked = st.button(
                "💾  Save Recording",
                type="secondary",
                width="stretch",
                disabled=not can_save_valid,
                key="btn_live_save_only",
            )
        with b2:
            transcribe_clicked = st.button(
                "📝  Save & Transcribe",
                type="secondary",
                width="stretch",
                disabled=not can_save_valid,
                key="btn_live_save_transcribe",
            )
        with b3:
            full_run_clicked = st.button(
                "🧠  Save, Transcribe & Analyze",
                type="primary",
                width="stretch",
                disabled=not can_save_valid,
                key="btn_live_full_pipeline",
            )

    if save_only_clicked or transcribe_clicked or full_run_clicked:
        if not meeting_title.strip():
            st.warning("Please enter a **Meeting Title** before saving the recording.")
        elif not can_save_valid or not audio_bytes:
            st.error("Cannot save or transcribe an empty or silent recording.")
        else:
            with st.spinner("Saving audio recording securely to data/recordings/..."):
                save_resp = save_audio_meeting(
                    title=meeting_title,
                    meeting_date=meeting_date.isoformat() if meeting_date else None,
                    raw_bytes=audio_bytes,
                    original_filename=audio_filename,
                    mime_type=audio_mime,
                    input_source=input_source,
                    participants=participants,
                    description=description,
                    allow_duplicate=False,
                    workspace_id=ws_id,
                    db_path=config.DB_PATH,
                )
            if not save_resp.ok:
                st.session_state["live_meeting_error"] = save_resp.message
                st.rerun()

            new_mid = int(save_resp.data["meeting_id"])
            st.session_state["live_active_meeting_id"] = new_mid
            st.session_state["selected_meeting_id"] = new_mid
            st.session_state.pop("live_captured_audio", None)

            if save_only_clicked:
                st.session_state["live_meeting_flash"] = (
                    f"Saved audible recording safely as Meeting **#{new_mid}**."
                )
                st.rerun()

            with st.spinner(f"Transcribing audio via {selected_stt}..."):
                pipe_resp = process_recorded_meeting(
                    meeting_id=new_mid,
                    analyze_immediately=bool(full_run_clicked),
                    stt_provider_name=selected_stt,
                    language=language_hint.strip() or None,
                    workspace_id=ws_id,
                    db_path=config.DB_PATH,
                )
            if pipe_resp.ok:
                st.session_state["live_meeting_flash"] = pipe_resp.message
            else:
                st.session_state["live_meeting_error"] = pipe_resp.message
            st.rerun()

    # 3. Active saved meeting panel (retry transcription, review/edit transcript, analyze with Gemini)
    if active_details is not None:
        m = active_details["meeting"]
        transcripts = active_details["transcripts"]
        safe_path = resolve_safe_audio_path(m.get("audio_file_path"))
        tr_status = str(m.get("transcription_status") or "not_started")

        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([3, 1], vertical_alignment="center")
            with hdr_l:
                render_section_header(
                    f"3. Active Saved Meeting: #{m['id']} — {m['title']}",
                    (
                        f"Transcription: {tr_status.replace('_', ' ').title()} • "
                        f"Meeting Status: {str(m['status']).title()} • "
                        f"STT: {m.get('transcription_provider') or 'Pending'}"
                    ),
                )
            with hdr_r:
                if st.button("Start New Recording", type="secondary", width="stretch", key="btn_live_clear_active"):
                    st.session_state.pop("live_active_meeting_id", None)
                    st.rerun()

            if m.get("processing_error"):
                st.error(f"Last transcription error: {m['processing_error']}")

            if safe_path and safe_path.is_file():
                st.audio(safe_path.read_bytes(), format=m.get("audio_mime_type") or "audio/wav")
            elif m.get("audio_file_path"):
                st.warning("Saved audio file reference exists, but the file is missing on disk.")

            raw_stored = m.get("raw_transcript") or ""
            r_col1, r_col2, r_col3 = st.columns([1.3, 1.3, 1.2])
            with r_col1:
                retry_label = "🔄  Retry Transcription" if tr_status == "failed" else "📝  Transcribe / Re-run STT"
                retry_stt = st.button(
                    retry_label,
                    type="secondary",
                    width="stretch",
                    key=f"btn_retry_stt_{m['id']}",
                )
            with r_col2:
                analyze_btn = st.button(
                    "🧠  Analyze with Gemini",
                    type="primary",
                    width="stretch",
                    disabled=not transcripts and not raw_stored.strip(),
                    key=f"btn_live_analyze_{m['id']}",
                )
            with r_col3:
                if st.button("Open in History →", type="secondary", width="stretch", key=f"btn_live_hist_{m['id']}"):
                    navigate_to("Meeting History", selected_meeting_id=int(m["id"]))

            if retry_stt:
                with st.spinner(f"Transcribing saved recording via {selected_stt}..."):
                    tr_resp = transcribe_and_save_meeting(
                        meeting_id=int(m["id"]),
                        stt_provider_name=selected_stt,
                        language=language_hint.strip() or None,
                        workspace_id=ws_id,
                        db_path=config.DB_PATH,
                    )
                if tr_resp.ok:
                    st.session_state["live_meeting_flash"] = tr_resp.message
                else:
                    st.session_state["live_meeting_error"] = tr_resp.message
                st.rerun()

            if analyze_btn:
                with st.spinner("Running Gemini meeting analysis..."):
                    an_resp = start_meeting_analysis(
                        meeting_id=int(m["id"]),
                        force_retry=True,
                        workspace_id=ws_id,
                        db_path=config.DB_PATH,
                    )
                if an_resp.ok:
                    st.session_state["analysis_flash"] = an_resp.message
                    navigate_to("Meeting Analysis", selected_meeting_id=int(m["id"]))
                else:
                    st.session_state["live_meeting_error"] = an_resp.message
                    st.rerun()

            if raw_stored.strip():
                t_prev, t_edit = st.tabs([f"Processed Sentences ({len(transcripts)})", "Review / Edit Transcript"])
                with t_prev:
                    render_transcript_preview(transcripts)
                with t_edit:
                    st.caption(
                        "Optional: correct transcription errors or add explicit speaker labels "
                        "(e.g., `[00:12] Priya: ...`) before clicking Save Edited Transcript."
                    )
                    edited_text = st.text_area(
                        "Transcript Text",
                        value=raw_stored,
                        height=240,
                        key=f"live_edit_transcript_{m['id']}",
                    )
                    if st.button("Save Edited Transcript", type="secondary", key=f"btn_save_edited_tr_{m['id']}"):
                        edit_resp = transcribe_and_save_meeting(
                            meeting_id=int(m["id"]),
                            override_transcript_text=edited_text,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                        if edit_resp.ok:
                            st.session_state["live_meeting_flash"] = edit_resp.message
                        else:
                            st.session_state["live_meeting_error"] = edit_resp.message
                        st.rerun()
            else:
                st.caption(
                    "Your recording is saved safely. Click **Transcribe / Retry** above to generate the transcript."
                )
