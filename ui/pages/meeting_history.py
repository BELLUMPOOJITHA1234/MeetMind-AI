"""Page 3: Meeting History Management & Dedicated Meeting Details View (Phase 7).

Features:
- Search saved meetings by title OR transcript content (and speaker name).
- Filter by date range and analysis/processing status.
- Sort by Newest, Oldest, Title (A–Z), or Title (Z–A).
- Paginated table & quick open controls (never duplicates meeting records).
- Full Meeting Details view showing metadata, recording playback, original
  transcript, discussion points, decisions, action items with deadline badges,
  unresolved questions, and risks & dependencies.
"""

from datetime import date
import math

import pandas as pd
import streamlit as st

import config
from database import (
    delete_meeting,
    delete_meeting_analysis_data,
    delete_meeting_audio,
    delete_meeting_transcript,
    delete_meeting_video,
    get_meeting_analysis,
    get_meeting_details,
    list_meetings,
    update_meeting_metadata,
)
from utils.workspace import get_current_workspace_id
from modules.action_extractor import display_task_status
from ui.components import (
    navigate_to,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
    render_transcript_preview,
    status_pill_html,
)
from utils.audio_storage import resolve_safe_audio_path, resolve_safe_video_path
from utils.deadlines import classify_deadline


def _format_duration(seconds: float | None) -> str:
    """Format recording/video duration into mm:ss or hh:mm:ss."""
    if seconds is None:
        return "—"
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "—"
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m {secs:02d}s" if hrs > 0 else f"{mins:02d}:{secs:02d}"


def _format_source_label(input_source: str | None) -> str:
    """Return user-friendly input source label."""
    src = str(input_source or "text").strip().lower()
    if src == "video_upload":
        return "Video Upload"
    if src == "audio_recording":
        return "Live Recording"
    if src == "audio_upload":
        return "Audio Upload"
    return "Text Transcript"


def _format_raw_transcript(transcript_rows: list[dict]) -> str:
    """Reconstruct readable plain-text transcript lines from database rows."""
    lines: list[str] = []
    for row in transcript_rows:
        prefix_parts: list[str] = []
        if row.get("timestamp_label"):
            prefix_parts.append(f"[{row['timestamp_label']}]")
        if row.get("speaker_name"):
            prefix_parts.append(f"{row['speaker_name']}:")
        prefix = " ".join(prefix_parts)
        text = str(row.get("raw_text") or "")
        lines.append(f"{prefix} {text}".strip())
    return "\n".join(lines)


def _render_meeting_details(selected_id: int) -> None:
    """Render the complete Meeting Details page with granular safe delete controls."""
    ws_id = get_current_workspace_id()
    try:
        details = get_meeting_details(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
        analysis_bundle = get_meeting_analysis(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
    except RuntimeError:
        st.error("Could not retrieve meeting details right now.")
        return

    if details is None:
        st.warning("The selected meeting no longer exists in the database.")
        st.session_state["history_view_mode"] = "list"
        st.session_state.pop("selected_meeting_id", None)
        return

    meeting = details["meeting"]
    transcripts = details["transcripts"]
    analysis = (analysis_bundle or {}).get("analysis")
    discussion_points = (analysis_bundle or {}).get("discussion_points") or []
    decisions = (analysis_bundle or {}).get("decisions") or details["decisions"]
    action_items = (analysis_bundle or {}).get("action_items") or details["action_items"]
    unresolved_points = (analysis_bundle or {}).get("unresolved_points") or []
    risks = (analysis_bundle or {}).get("risks_dependencies") or []

    duration_sec = meeting.get("audio_duration_seconds")
    if duration_sec is None:
        duration_sec = meeting.get("video_duration_seconds")

    # Attach meeting_date onto action items for deadline classification
    enriched_actions = [
        {**item, "meeting_date": meeting.get("meeting_date")}
        for item in action_items
    ]

    nav_l, nav_r = st.columns([1.4, 3.6], vertical_alignment="center")
    with nav_l:
        if st.button("← Back to Meeting History", type="secondary", width="stretch", key=f"back_hist_{selected_id}"):
            st.session_state["history_view_mode"] = "list"
            st.session_state.pop("confirm_delete_meeting_id", None)
            st.rerun()

    # Header & Action Bar
    with st.container(border=True):
        hdr_l, hdr_a, hdr_r = st.columns([2.6, 1.15, 1.15], vertical_alignment="center")
        with hdr_l:
            st.markdown(
                f"### #{selected_id} — {meeting['title']}\n"
                f"Date: **{meeting['meeting_date'] or 'Unspecified'}** &nbsp;|&nbsp; "
                f"Source: **{_format_source_label(meeting.get('input_source'))}** &nbsp;|&nbsp; "
                f"Duration: **{_format_duration(duration_sec)}** &nbsp;|&nbsp; "
                f"Status: {status_pill_html(meeting['status'])}",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Saved (UTC): {meeting['created_at']}  |  Updated (UTC): {meeting.get('updated_at') or meeting['created_at']}"
            )
            if meeting.get("participants"):
                st.caption(f"Participants: {meeting['participants']}")
            if meeting.get("description"):
                st.caption(f"Description: {meeting['description']}")
        with hdr_a:
            btn_text = "🧠  Full Analysis" if meeting.get("status") == "analyzed" else "🧠  Analyze Meeting"
            if st.button(btn_text, type="primary", width="stretch", key=f"open_analysis_{selected_id}"):
                navigate_to("Meeting Analysis", selected_meeting_id=selected_id)
        with hdr_r:
            if st.session_state.get("confirm_delete_meeting_id") != selected_id:
                if st.button("🗑️  Delete", type="secondary", width="stretch", key=f"req_delete_{selected_id}"):
                    st.session_state["confirm_delete_meeting_id"] = selected_id
                    st.rerun()

        if st.session_state.get("confirm_delete_meeting_id") == selected_id:
            has_files = bool(
                meeting.get("audio_file_path")
                or meeting.get("video_file_path")
                or meeting.get("extracted_audio_path")
            )
            audio_note = " and its saved local audio/video file(s)" if has_files else ""
            st.warning(
                f"Confirm permanent deletion of **#{selected_id} – {meeting['title']}**{audio_note}? "
                "All linked transcripts, analysis, decisions, and action items will also be removed."
            )
            c_yes, c_no, _ = st.columns([1.2, 1.2, 3])
            with c_yes:
                if st.button("Confirm Delete", type="primary", width="stretch", key=f"confirm_del_{selected_id}"):
                    try:
                        deleted = delete_meeting(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
                        st.session_state.pop("confirm_delete_meeting_id", None)
                        st.session_state.pop("selected_meeting_id", None)
                        st.session_state["history_view_mode"] = "list"
                        if deleted:
                            st.session_state["history_flash"] = (
                                f"Deleted meeting '{meeting['title']}' (#{selected_id}) from SQLite."
                            )
                        st.rerun()
                    except RuntimeError as exc:
                        st.error(f"Delete failed: {exc}")
            with c_no:
                if st.button("Cancel", type="secondary", width="stretch", key=f"cancel_del_{selected_id}"):
                    st.session_state.pop("confirm_delete_meeting_id", None)
                    st.rerun()

        with st.expander("Edit Meeting Title & Date", expanded=False):
            with st.form(key=f"edit_meta_form_{selected_id}"):
                em1, em2 = st.columns([2.2, 1])
                with em1:
                    updated_title = st.text_input("Meeting Title", value=str(meeting["title"] or ""))
                with em2:
                    existing_date_str = str(meeting.get("meeting_date") or "")
                    try:
                        default_dt = date.fromisoformat(existing_date_str)
                    except ValueError:
                        default_dt = date.today()
                    updated_date = st.date_input("Meeting Date", value=default_dt)
                if st.form_submit_button("Save Metadata", type="primary"):
                    try:
                        if update_meeting_metadata(
                            selected_id,
                            updated_title,
                            updated_date.isoformat() if updated_date else None,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        ):
                            st.session_state["history_flash"] = (
                                f"Updated metadata for meeting #{selected_id} ('{updated_title.strip()}')."
                            )
                            st.rerun()
                    except (ValueError, RuntimeError) as exc:
                        st.error(f"Could not update meeting metadata: {exc}")

    # Quick KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Segments", len(transcripts), "💬")
    with k2:
        render_kpi_card("Discussion Points", len(discussion_points), "📌")
    with k3:
        render_kpi_card("Decisions", len(decisions), "⚖️")
    with k4:
        render_kpi_card("Action Items", len(enriched_actions), "✅")
    with k5:
        render_kpi_card("Risks / Open Qs", len(risks) + len(unresolved_points), "⚠️")

    # Recording Information Section (if audio/video present)
    audio_rel = meeting.get("extracted_audio_path") or meeting.get("audio_file_path")
    if meeting.get("video_file_path") or audio_rel:
        with st.container(border=True):
            render_section_header("Recording & Media Information")
            if meeting.get("video_file_path"):
                safe_video = resolve_safe_video_path(meeting.get("video_file_path"))
                vsize_mb = (
                    f"{meeting['video_size_bytes'] / (1024 * 1024):.2f} MB"
                    if meeting.get("video_size_bytes")
                    else "—"
                )
                st.markdown(
                    f"**Original Video:** `{meeting.get('video_filename') or 'video'}` "
                    f"&nbsp;|&nbsp; Size: **{vsize_mb}** "
                    f"&nbsp;|&nbsp; Duration: **{_format_duration(meeting.get('video_duration_seconds'))}** "
                    f"&nbsp;|&nbsp; Processing: **{str(meeting.get('transcription_status') or 'not_started').replace('_', ' ').title()}**"
                )
                if safe_video and safe_video.is_file():
                    st.video(safe_video.read_bytes(), format=meeting.get("video_mime_type") or "video/mp4")
                else:
                    st.warning("Video reference exists, but the file was not found in data/videos/.")
                if meeting.get("processing_error"):
                    st.error(f"Processing error: {meeting['processing_error']}")

            if audio_rel:
                safe_audio = resolve_safe_audio_path(audio_rel)
                size_mb = (
                    f"{meeting['audio_size_bytes'] / (1024 * 1024):.2f} MB"
                    if meeting.get("audio_size_bytes")
                    else "—"
                )
                stt_str = (
                    f"{meeting.get('transcription_provider')} ({meeting.get('transcription_model')})"
                    if meeting.get("transcription_provider")
                    else "Not transcribed yet"
                )
                label = "Extracted Audio Track" if meeting.get("extracted_audio_path") else "Saved Audio Recording"
                st.markdown(
                    f"**{label}:** `{meeting.get('audio_filename') or 'recording'}` "
                    f"&nbsp;|&nbsp; Size: **{size_mb}** "
                    f"&nbsp;|&nbsp; Duration: **{_format_duration(meeting.get('audio_duration_seconds'))}** "
                    f"&nbsp;|&nbsp; STT: **{stt_str}**"
                )
                if safe_audio and safe_audio.is_file():
                    st.audio(safe_audio.read_bytes(), format=meeting.get("audio_mime_type") or "audio/wav")
                else:
                    st.warning("Audio reference exists, but the file was not found in data/recordings/.")

            if not transcripts:
                if st.button(
                    "⬆️  Resume Extraction / Transcription in Upload Meeting",
                    type="secondary",
                    key=f"resume_media_{selected_id}",
                ):
                    st.session_state["upload_active_media_meeting_id"] = int(selected_id)
                    navigate_to("Upload Meeting", selected_meeting_id=int(selected_id))

            # Granular Media Delete Options (two-step confirmation)
            mc1, mc2 = st.columns(2)
            if audio_rel:
                with mc1:
                    if not st.session_state.get(f"confirm_del_audio_{selected_id}"):
                        if st.button("🗑️  Delete Audio File", type="secondary", width="stretch", key=f"req_del_audio_{selected_id}"):
                            st.session_state[f"confirm_del_audio_{selected_id}"] = True
                            st.rerun()
                    else:
                        st.warning(f"Remove the saved audio file for **'{meeting['title']}'**?")
                        ay, an = st.columns(2)
                        with ay:
                            if st.button("Confirm", type="primary", width="stretch", key=f"yes_del_audio_{selected_id}"):
                                delete_meeting_audio(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
                                st.session_state.pop(f"confirm_del_audio_{selected_id}", None)
                                st.session_state["history_flash"] = f"Deleted audio file for '{meeting['title']}'."
                                st.rerun()
                        with an:
                            if st.button("Cancel", type="secondary", width="stretch", key=f"no_del_audio_{selected_id}"):
                                st.session_state.pop(f"confirm_del_audio_{selected_id}", None)
                                st.rerun()
            if meeting.get("video_file_path"):
                with mc2:
                    if not st.session_state.get(f"confirm_del_video_{selected_id}"):
                        if st.button("🗑️  Delete Video File", type="secondary", width="stretch", key=f"req_del_video_{selected_id}"):
                            st.session_state[f"confirm_del_video_{selected_id}"] = True
                            st.rerun()
                    else:
                        st.warning(f"Remove the saved video file for **'{meeting['title']}'**?")
                        vy, vn = st.columns(2)
                        with vy:
                            if st.button("Confirm", type="primary", width="stretch", key=f"yes_del_video_{selected_id}"):
                                delete_meeting_video(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
                                st.session_state.pop(f"confirm_del_video_{selected_id}", None)
                                st.session_state["history_flash"] = f"Deleted video file for '{meeting['title']}'."
                                st.rerun()
                        with vn:
                            if st.button("Cancel", type="secondary", width="stretch", key=f"no_del_video_{selected_id}"):
                                st.session_state.pop(f"confirm_del_video_{selected_id}", None)
                                st.rerun()

    # Granular Transcript & Analysis Delete Controls
    if transcripts or analysis:
        with st.expander("Delete Transcript or Analysis Only", expanded=False):
            td1, td2 = st.columns(2)
            with td1:
                if transcripts:
                    if not st.session_state.get(f"confirm_del_tr_{selected_id}"):
                        if st.button("🗑️  Delete Transcript (+ Analysis)", type="secondary", width="stretch", key=f"req_del_tr_{selected_id}"):
                            st.session_state[f"confirm_del_tr_{selected_id}"] = True
                            st.rerun()
                    else:
                        st.warning(f"Delete transcript and linked analysis for **'{meeting['title']}'**?")
                        ty, tn = st.columns(2)
                        with ty:
                            if st.button("Confirm", type="primary", width="stretch", key=f"yes_del_tr_{selected_id}"):
                                delete_meeting_transcript(int(selected_id), workspace_id=ws_id, also_delete_analysis=True, db_path=config.DB_PATH)
                                st.session_state.pop(f"confirm_del_tr_{selected_id}", None)
                                st.session_state["history_flash"] = f"Deleted transcript and analysis for '{meeting['title']}'."
                                st.rerun()
                        with tn:
                            if st.button("Cancel", type="secondary", width="stretch", key=f"no_del_tr_{selected_id}"):
                                st.session_state.pop(f"confirm_del_tr_{selected_id}", None)
                                st.rerun()
            with td2:
                if analysis:
                    if not st.session_state.get(f"confirm_del_an_det_{selected_id}"):
                        if st.button("🗑️  Delete Analysis Only", type="secondary", width="stretch", key=f"req_del_an_det_{selected_id}"):
                            st.session_state[f"confirm_del_an_det_{selected_id}"] = True
                            st.rerun()
                    else:
                        st.warning(f"Delete AI summary, decisions, action items & risks for **'{meeting['title']}'**?")
                        ny, nn = st.columns(2)
                        with ny:
                            if st.button("Confirm", type="primary", width="stretch", key=f"yes_del_an_det_{selected_id}"):
                                delete_meeting_analysis_data(int(selected_id), workspace_id=ws_id, db_path=config.DB_PATH)
                                st.session_state.pop(f"confirm_del_an_det_{selected_id}", None)
                                st.session_state["history_flash"] = f"Deleted analysis for '{meeting['title']}'."
                                st.rerun()
                        with nn:
                            if st.button("Cancel", type="secondary", width="stretch", key=f"no_del_an_det_{selected_id}"):
                                st.session_state.pop(f"confirm_del_an_det_{selected_id}", None)
                                st.rerun()

    # Full Intelligence & Transcript Tabs
    with st.container(border=True):
        tab_summary, tab_disc, tab_dec, tab_tasks, tab_unres, tab_risks, tab_trans = st.tabs(
            [
                "Executive Summary",
                f"Discussion ({len(discussion_points)})",
                f"Decisions ({len(decisions)})",
                f"Action Items ({len(enriched_actions)})",
                f"Unresolved ({len(unresolved_points)})",
                f"Risks ({len(risks)})",
                f"Transcript ({len(transcripts)})",
            ]
        )

        with tab_summary:
            if analysis and str(analysis.get("analysis_status")) == "completed":
                st.caption(
                    f"Provider: `{analysis.get('provider_name') or '—'}` | "
                    f"Model: `{analysis.get('model_name') or '—'}` | "
                    f"Completed (UTC): `{analysis.get('completed_at') or '—'}`"
                )
                if analysis.get("meeting_purpose"):
                    st.markdown(f"**Meeting Purpose:** {analysis['meeting_purpose']}")
                st.markdown(analysis.get("executive_summary") or meeting.get("summary") or "No summary text stored.")
                c_top, c_out = st.columns(2)
                with c_top:
                    st.markdown("**Main Topics**")
                    topics = analysis.get("main_topics") or []
                    if topics:
                        for t in topics:
                            st.markdown(f"- {t}")
                    else:
                        st.caption("None listed.")
                with c_out:
                    st.markdown("**Key Outcomes**")
                    outcomes = analysis.get("key_outcomes") or []
                    if outcomes:
                        for o in outcomes:
                            st.markdown(f"- {o}")
                    else:
                        st.caption("None listed.")
            elif analysis and str(analysis.get("analysis_status")) == "failed":
                st.error(f"Latest AI analysis failed: {analysis.get('error_message') or 'Unknown error.'}")
            else:
                render_empty_state(
                    "🧠",
                    "Not analyzed yet",
                    "Run AI Analysis to generate the executive summary, discussion points, decisions, action items, unresolved issues, and risks.",
                )

        with tab_disc:
            if discussion_points:
                for dp in discussion_points:
                    cites = ", ".join(dp.get("sentence_ids") or []) or "—"
                    st.markdown(
                        f"**[{dp.get('category', 'General')}] {dp.get('topic', '')}**  \n"
                        f"{dp.get('summary', '')}  \n"
                        f"<span style='font-size:0.8rem;color:#64748B;'>Speaker: {dp.get('speaker_name') or 'Unspecified'} | Refs: `{cites}`</span>",
                        unsafe_allow_html=True,
                    )
                    st.divider()
            else:
                st.info("No discussion points extracted for this meeting.")

        with tab_dec:
            if decisions:
                dec_df = pd.DataFrame(
                    [
                        {
                            "ID": d.get("decision_code") or f"D-{d.get('id')}",
                            "Decision": d.get("decision_text") or "",
                            "Decided By": d.get("decided_by") or "Unspecified",
                            "Confirmation": str(d.get("confirmation_status") or "confirmed").title(),
                            "Approval": str(d.get("approval_status") or "pending").replace("_", " ").title(),
                            "Refs": ", ".join(d.get("sentence_ids") or []) or "—",
                        }
                        for d in decisions
                    ]
                )
                st.dataframe(dec_df, width="stretch", hide_index=True)
            else:
                st.info("No decisions extracted for this meeting.")

        with tab_tasks:
            if enriched_actions:
                task_rows = []
                for item in enriched_actions:
                    due = classify_deadline(item)
                    task_rows.append(
                        {
                            "ID": item.get("action_code") or f"AI-{item.get('id')}",
                            "Task": item.get("task_description") or "",
                            "Owner": item.get("owner_name") or "Unassigned",
                            "Deadline": item.get("deadline") or "Not specified",
                            "Due Status": due.label,
                            "Priority": str(item.get("priority") or "medium").title(),
                            "Status": display_task_status(item.get("completion_status")),
                            "Refs": ", ".join(item.get("sentence_ids") or []) or "—",
                        }
                    )
                st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)
                if st.button("✅  Manage in Action Items", type="secondary", key=f"jump_actions_{selected_id}"):
                    navigate_to("Action Items")
            else:
                st.info("No action items linked to this meeting.")

        with tab_unres:
            if unresolved_points:
                for u in unresolved_points:
                    cites = ", ".join(u.get("sentence_ids") or []) or "—"
                    issue = str(u.get("issue_type") or "needs_followup").replace("_", " ").title()
                    st.markdown(
                        f"**[{issue}]** {u.get('description', '')}  \n"
                        f"Reason: *{u.get('reason_unresolved') or 'Not specified'}*  \n"
                        f"<span style='font-size:0.8rem;color:#64748B;'>Speaker: {u.get('speaker_name') or 'Unspecified'} | Refs: `{cites}`</span>",
                        unsafe_allow_html=True,
                    )
                    st.divider()
            else:
                st.info("No unresolved questions or postponed decisions recorded.")

        with tab_risks:
            if risks:
                risk_df = pd.DataFrame(
                    [
                        {
                            "Type": str(r.get("item_type") or "risk").title(),
                            "Impact": str(r.get("impact_level") or "medium").title(),
                            "Description": r.get("description") or "",
                            "Related Tasks": ", ".join(r.get("related_action_ids") or []) or "—",
                            "Speaker": r.get("speaker_name") or "Unspecified",
                            "Refs": ", ".join(r.get("sentence_ids") or []) or "—",
                        }
                        for r in risks
                    ]
                )
                st.dataframe(risk_df, width="stretch", hide_index=True)
            else:
                st.info("No risks, dependencies, or blockers recorded.")

        with tab_trans:
            t_view, t_ev, t_raw = st.tabs(["Speaker View", "Evidence Table", "Original Raw Text"])
            with t_view:
                render_transcript_preview(transcripts)
            with t_ev:
                if transcripts:
                    ev_df = pd.DataFrame(
                        [
                            {
                                "Sentence ID": row.get("sentence_id") or "—",
                                "Line #": row.get("source_line_number") or row.get("line_order") or "—",
                                "Speaker": row.get("speaker_name") or "—",
                                "Timestamp": row.get("timestamp_label") or "—",
                                "Cleaned Text": row.get("cleaned_text") or row.get("raw_text") or "",
                                "Original Text": row.get("original_text") or row.get("raw_text") or "",
                            }
                            for row in transcripts
                        ]
                    )
                    st.dataframe(ev_df, width="stretch", hide_index=True)
                else:
                    st.info("No transcript evidence stored for this meeting.")
            with t_raw:
                raw_display = meeting.get("raw_transcript") or _format_raw_transcript(transcripts)
                if raw_display:
                    st.text_area(
                        "Stored Raw Transcript",
                        value=raw_display,
                        height=340,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"history_raw_{selected_id}",
                    )
                else:
                    st.info("No transcript text recorded for this meeting.")


def render_meeting_history_page() -> None:
    """Render searchable, filterable, paginated Meeting History and Details view."""
    render_hero(
        badge="Phase 7 • Archive & Meeting Inspector",
        title="Meeting History",
        subtitle=(
            "Search meetings by title or transcript content, filter by date and analysis status, "
            "sort results, paginate large archives, and inspect full meeting intelligence."
        ),
    )

    if st.session_state.get("history_flash"):
        st.success(st.session_state.pop("history_flash"))

    # If user opened a specific meeting details view, display it cleanly
    if st.session_state.get("history_view_mode") == "detail" and st.session_state.get("selected_meeting_id"):
        _render_meeting_details(int(st.session_state["selected_meeting_id"]))
        return

    # Search, Filter, Sort & CTA Toolbar
    with st.container(border=True):
        s_col, cta_col = st.columns([3.4, 1], vertical_alignment="bottom")
        with s_col:
            search_query = st.text_input(
                "Search Meetings & Transcripts",
                placeholder="Search by meeting title, speaker, or any word inside transcripts...",
                key="history_search_query",
            )
        with cta_col:
            if st.button("⬆️  New Meeting", type="primary", width="stretch", key="history_new_btn"):
                navigate_to("Upload Meeting")

        f1, f2, f3, f4, f5 = st.columns([1.2, 1.15, 1.15, 1.2, 0.9])
        with f1:
            status_filter = st.selectbox(
                "Analysis / Status",
                options=["all", "analyzed", "not_analyzed", "uploaded", "draft", "failed", "archived"],
                format_func=lambda v: {
                    "all": "All Statuses",
                    "analyzed": "Analyzed",
                    "not_analyzed": "Not Analyzed",
                    "uploaded": "Uploaded",
                    "draft": "Draft",
                    "failed": "Failed",
                    "archived": "Archived",
                }[v],
                key="history_status_filter",
            )
        with f2:
            date_from = st.date_input("From Date", value=None, key="history_date_from")
        with f3:
            date_to = st.date_input("To Date", value=None, key="history_date_to")
        with f4:
            sort_by = st.selectbox(
                "Sort By",
                options=["newest", "oldest", "title_asc", "title_desc"],
                format_func=lambda v: {
                    "newest": "Newest First",
                    "oldest": "Oldest First",
                    "title_asc": "Title (A–Z)",
                    "title_desc": "Title (Z–A)",
                }[v],
                key="history_sort_by",
            )
        with f5:
            page_size = st.selectbox("Per Page", options=[5, 10, 20, 50], index=1, key="history_page_size")

    ws_id = get_current_workspace_id()
    try:
        meetings = list_meetings(
            search_query=search_query,
            status_filter=status_filter,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
            sort_by=sort_by,
            workspace_id=ws_id,
            db_path=config.DB_PATH,
        )
    except RuntimeError:
        st.error("Failed to load meetings right now.")
        return

    if not meetings:
        if search_query.strip() or status_filter != "all" or date_from or date_to:
            render_empty_state(
                "🔍",
                "No matching meetings found",
                "Try adjusting your search keywords, date range, or status filter.",
            )
        else:
            render_empty_state(
                "🗂️",
                "No meetings stored yet",
                "Upload a transcript, record live audio, or upload media to build your searchable archive.",
            )
        return

    # Pagination
    total_meetings = len(meetings)
    total_pages = max(1, math.ceil(total_meetings / int(page_size)))
    current_page_num = int(st.session_state.get("history_page_num", 1))
    current_page_num = max(1, min(current_page_num, total_pages))
    st.session_state["history_page_num"] = current_page_num
    start_idx = (current_page_num - 1) * int(page_size)
    page_meetings = meetings[start_idx : start_idx + int(page_size)]

    with st.container(border=True):
        render_section_header(
            f"Saved Meetings ({total_meetings} total)",
            f"Showing {start_idx + 1}–{start_idx + len(page_meetings)} of {total_meetings} • Page {current_page_num} of {total_pages}",
        )
        df = pd.DataFrame(
            [
                {
                    "ID": m["id"],
                    "Title": m["title"],
                    "Date": m["meeting_date"] or "—",
                    "Duration": _format_duration(
                        m.get("audio_duration_seconds")
                        if m.get("audio_duration_seconds") is not None
                        else m.get("video_duration_seconds")
                    ),
                    "Source": _format_source_label(m.get("input_source")),
                    "Status": str(m["status"]).title(),
                    "Analysis": str(m.get("analysis_status") or "not_started").replace("_", " ").title(),
                    "Segments": m["segment_count"],
                    "Decisions": m["decision_count"],
                    "Tasks": m["action_item_count"],
                }
                for m in page_meetings
            ]
        )
        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "ID": st.column_config.NumberColumn("ID", width="small"),
                "Title": st.column_config.TextColumn("Title", width="large"),
                "Date": st.column_config.TextColumn("Date", width="small"),
                "Duration": st.column_config.TextColumn("Duration", width="small"),
                "Source": st.column_config.TextColumn("Source", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
                "Analysis": st.column_config.TextColumn("Analysis", width="small"),
                "Segments": st.column_config.NumberColumn("Segs", width="small"),
                "Decisions": st.column_config.NumberColumn("Decs", width="small"),
                "Tasks": st.column_config.NumberColumn("Tasks", width="small"),
            },
        )

        # Pagination controls
        if total_pages > 1:
            p_prev, p_info, p_next = st.columns([1, 2.6, 1], vertical_alignment="center")
            with p_prev:
                if st.button("← Previous", disabled=current_page_num <= 1, width="stretch", key="hist_prev_page"):
                    st.session_state["history_page_num"] = current_page_num - 1
                    st.rerun()
            with p_info:
                st.markdown(
                    f"<div style='text-align:center;color:#64748B;font-size:0.86rem;'>Page <b>{current_page_num}</b> of <b>{total_pages}</b></div>",
                    unsafe_allow_html=True,
                )
            with p_next:
                if st.button("Next →", disabled=current_page_num >= total_pages, width="stretch", key="hist_next_page"):
                    st.session_state["history_page_num"] = current_page_num + 1
                    st.rerun()

    # Open individual Meeting Details
    with st.container(border=True):
        render_section_header(
            "Open Meeting Details",
            "Inspect the full transcript, recording playback, discussion points, decisions, action items, unresolved questions, and risks.",
        )
        option_map = {
            int(m["id"]): f"#{m['id']} — {m['title']} ({m['meeting_date'] or 'No date'} • {_format_source_label(m.get('input_source'))})"
            for m in meetings
        }
        ids = list(option_map.keys())
        default_id = st.session_state.get("selected_meeting_id")
        default_idx = ids.index(default_id) if default_id in ids else 0

        sel_col, btn_col, del_col = st.columns([2.9, 1.05, 1.05], vertical_alignment="bottom")
        with sel_col:
            pick_id = st.selectbox(
                "Select Meeting",
                options=ids,
                index=default_idx,
                format_func=lambda mid: option_map[mid],
                key="history_open_selector",
            )
        with btn_col:
            if st.button("📂  Open Details", type="primary", width="stretch", key="history_open_detail_btn"):
                st.session_state["selected_meeting_id"] = int(pick_id)
                st.session_state["history_view_mode"] = "detail"
                st.rerun()
        with del_col:
            if st.button("🗑️  Delete", type="secondary", width="stretch", key="history_list_del_btn"):
                st.session_state["confirm_list_delete_id"] = int(pick_id)
                st.rerun()

        if st.session_state.get("confirm_list_delete_id") == int(pick_id):
            target_m = next((m for m in meetings if int(m["id"]) == int(pick_id)), None)
            if target_m:
                st.warning(
                    f"Permanently delete meeting **'{target_m['title']}'** (#{pick_id}) and all linked "
                    "transcripts, analysis, decisions, action items, and media files?"
                )
                ly, ln, _ = st.columns([1.2, 1.0, 3.0])
                with ly:
                    if st.button("Confirm Delete", type="primary", width="stretch", key="confirm_list_del_yes"):
                        delete_meeting(int(pick_id), workspace_id=ws_id, db_path=config.DB_PATH)
                        st.session_state.pop("confirm_list_delete_id", None)
                        st.session_state.pop("selected_meeting_id", None)
                        st.session_state["history_flash"] = f"Deleted meeting '{target_m['title']}' (#{pick_id})."
                        st.rerun()
                with ln:
                    if st.button("Cancel", type="secondary", width="stretch", key="confirm_list_del_no"):
                        st.session_state.pop("confirm_list_delete_id", None)
                        st.rerun()
