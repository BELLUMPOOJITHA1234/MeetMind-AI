"""Page: AI-Powered Meeting Analysis Dashboard & Report Export (Phase 4)."""

from html import escape
import re
from typing import Any

import pandas as pd
import streamlit as st

import config
from database import delete_meeting_analysis_data, list_meetings
from modules.action_extractor import display_task_status
from utils.workspace import get_current_workspace_id
from modules.ai_provider import get_ai_provider_status
from modules.meeting_analyzer import compute_speaker_insights
from services.analysis_service import (
    get_complete_meeting_analysis,
    retry_failed_analysis,
    start_meeting_analysis,
)
from ui.components import (
    navigate_to,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
    status_pill_html,
)
from utils.exporters import generate_action_items_csv_bytes, generate_analysis_pdf_bytes


def _safe_filename(title: str, ext: str) -> str:
    """Convert a meeting title into a safe download filename."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", title.strip()).strip("_")[:50] or "meeting_report"
    return f"meetmind_{slug}.{ext}"


def _format_citations(sentence_ids: list[str], source_lines: list[int]) -> str:
    """Format sentence IDs and original line numbers for crisp traceability display."""
    if not sentence_ids:
        return "—"
    line_part = f" (Lines {', '.join(str(n) for n in source_lines)})" if source_lines else ""
    return ", ".join(str(s) for s in sentence_ids) + line_part


def _render_source_evidence_expander(
    sentence_ids: list[str],
    sentence_map: dict[str, dict[str, Any]],
    label: str = "View Supporting Transcript Sentences",
) -> None:
    """Render original Phase 3 source sentences linked to an extracted item."""
    matched = [sentence_map[sid] for sid in sentence_ids if sid in sentence_map]
    if not matched:
        return
    with st.expander(f"{label} ({len(matched)})", expanded=False):
        for row in matched:
            sid = row.get("sentence_id") or "—"
            line_no = row.get("source_line_number") or "—"
            speaker = row.get("speaker_name") or "Unattributed"
            ts = f" [{row['timestamp_label']}]" if row.get("timestamp_label") else ""
            orig = row.get("original_text") or row.get("raw_text") or ""
            st.markdown(f"- **`{sid}`** *(Line {line_no})* **{speaker}**{ts}: {orig}")


def _render_provider_status_bar() -> dict[str, Any]:
    """Display non-secret AI provider configuration status."""
    info = get_ai_provider_status()
    if info["configured"]:
        st.success(
            f"AI Provider Ready: **{info['provider'].upper()}**  |  Model: `{info['model']}`"
        )
    else:
        st.warning(
            f"AI Provider not configured yet (`{info['provider']}` selected). "
            f"Set **`{info['missing_env_var']}`** in your `.env` file or environment variables "
            "(see `.env.example`) to run live AI analysis. No fake AI results are generated."
        )
    return info


def render_analysis_page() -> None:
    """Render the complete Phase 4 AI Meeting Analysis Dashboard."""
    render_hero(
        badge="Phase 4 • AI-Powered Analysis",
        title="Meeting Analysis Dashboard",
        subtitle=(
            "Run evidence-grounded AI analysis over Phase 3 speaker-attributed transcripts. "
            "Every decision, action item, unresolved issue, and risk links directly back to "
            "its source sentence IDs (S001, S002, ...)."
        ),
    )

    provider_info = _render_provider_status_bar()

    ws_id = get_current_workspace_id()
    try:
        meetings = list_meetings(workspace_id=ws_id, db_path=config.DB_PATH)
    except RuntimeError:
        st.error("Could not load saved meetings right now.")
        return

    if not meetings:
        render_empty_state(
            "🧠",
            "No meetings available to analyze",
            "Upload or paste a meeting transcript first, then return here to run AI analysis.",
        )
        _, mid_col, _ = st.columns([1.4, 1.2, 1.4])
        with mid_col:
            if st.button("⬆️  Upload Meeting", type="primary", width="stretch", key="analysis_upload_cta"):
                navigate_to("Upload Meeting")
        return

    option_map: dict[int, str] = {
        int(m["id"]): f"#{m['id']} — {m['title']} ({m['meeting_date'] or 'No date'}) [{str(m['status']).title()}]"
        for m in meetings
    }
    meeting_ids = list(option_map.keys())
    default_id = st.session_state.get("selected_meeting_id")
    default_idx = meeting_ids.index(default_id) if default_id in meeting_ids else 0

    sel_col, btn_col = st.columns([2.8, 1.2], vertical_alignment="bottom")
    with sel_col:
        selected_id = int(
            st.selectbox(
                "Select Meeting",
                options=meeting_ids,
                index=default_idx,
                format_func=lambda mid: option_map[mid],
                key="analysis_meeting_selector",
            )
        )
    st.session_state["selected_meeting_id"] = selected_id

    resp = get_complete_meeting_analysis(selected_id, workspace_id=ws_id, db_path=config.DB_PATH)
    if not resp.ok:
        st.error(resp.message)
        return

    bundle = resp.data
    meeting = bundle["meeting"]
    analysis = bundle.get("analysis")
    discussion_points = bundle.get("discussion_points") or []
    decisions = bundle.get("decisions") or []
    action_items = bundle.get("action_items") or []
    unresolved_points = bundle.get("unresolved_points") or []
    risks = bundle.get("risks_dependencies") or []
    sentences = bundle.get("sentences") or []
    sentence_map = {str(s["sentence_id"]): s for s in sentences if s.get("sentence_id")}

    # Ensure meeting title is attached to action items for CSV export
    export_actions = [
        {**item, "meeting_title": meeting.get("title") or ""}
        for item in action_items
    ]

    analysis_status = str(analysis["analysis_status"]) if analysis else "not_started"
    is_running_flag = st.session_state.get(f"analyzing_meeting_{selected_id}", False)
    is_processing = analysis_status == "processing" or is_running_flag

    with btn_col:
        if analysis_status == "not_started":
            trigger_label = "🧠  Analyze Meeting"
            trigger_type = "primary"
        elif analysis_status == "failed":
            trigger_label = "🔄  Retry Analysis"
            trigger_type = "primary"
        elif analysis_status == "processing":
            trigger_label = "⏳  Analyzing..."
            trigger_type = "secondary"
        else:
            trigger_label = "🔄  Re-run Analysis"
            trigger_type = "secondary"

        run_clicked = st.button(
            trigger_label,
            type=trigger_type,
            width="stretch",
            disabled=is_processing,
            key=f"btn_run_analysis_{selected_id}",
        )

    # Guard against accidental re-runs of completed analyses
    confirm_rerun = False
    if run_clicked and analysis_status == "completed":
        st.session_state[f"confirm_rerun_{selected_id}"] = True

    if st.session_state.get(f"confirm_rerun_{selected_id}") and analysis_status == "completed":
        st.warning(
            "This meeting already has a completed analysis. Re-running will replace the existing "
            "extracted summary, decisions, and action items (your original transcript stays untouched)."
        )
        c_yes, c_no, _ = st.columns([1.2, 1.0, 3.0])
        with c_yes:
            if st.button("Confirm Re-run", type="primary", width="stretch", key=f"confirm_rerun_yes_{selected_id}"):
                st.session_state.pop(f"confirm_rerun_{selected_id}", None)
                confirm_rerun = True
        with c_no:
            if st.button("Cancel", type="secondary", width="stretch", key=f"confirm_rerun_no_{selected_id}"):
                st.session_state.pop(f"confirm_rerun_{selected_id}", None)
                st.rerun()

    should_execute = confirm_rerun or (run_clicked and analysis_status in {"not_started", "failed"})
    if should_execute:
        st.session_state[f"analyzing_meeting_{selected_id}"] = True
        try:
            with st.spinner(
                f"Analyzing meeting via {provider_info['provider'].upper()} ({provider_info['model']})..."
            ):
                if analysis_status in {"failed", "completed"}:
                    result_resp = retry_failed_analysis(selected_id, workspace_id=ws_id, db_path=config.DB_PATH)
                else:
                    result_resp = start_meeting_analysis(selected_id, workspace_id=ws_id, db_path=config.DB_PATH)
        finally:
            st.session_state.pop(f"analyzing_meeting_{selected_id}", None)

        if result_resp.ok:
            st.session_state["analysis_flash"] = result_resp.message
        else:
            st.session_state["analysis_error_flash"] = result_resp.message
        st.rerun()

    if st.session_state.get("analysis_flash"):
        st.success(st.session_state.pop("analysis_flash"))
    if st.session_state.get("analysis_error_flash"):
        st.error(st.session_state.pop("analysis_error_flash"))

    # Optional two-step Delete Analysis button (preserves transcript & media)
    if analysis_status in {"completed", "failed"}:
        if not st.session_state.get(f"confirm_del_analysis_{selected_id}"):
            if st.button("🗑️  Delete Analysis Only", type="secondary", key=f"req_del_an_{selected_id}"):
                st.session_state[f"confirm_del_analysis_{selected_id}"] = True
                st.rerun()
        else:
            st.warning(
                f"Delete AI summary, discussion points, decisions, action items, unresolved issues, and risks "
                f"for **'{meeting['title']}'**? Your original transcript and recordings stay preserved."
            )
            da1, da2, _ = st.columns([1.2, 1.0, 3.0])
            with da1:
                if st.button("Confirm Delete", type="primary", width="stretch", key=f"yes_del_an_{selected_id}"):
                    delete_meeting_analysis_data(selected_id, workspace_id=ws_id, db_path=config.DB_PATH)
                    st.session_state.pop(f"confirm_del_analysis_{selected_id}", None)
                    st.session_state["analysis_flash"] = f"Deleted analysis for '{meeting['title']}'."
                    st.rerun()
            with da2:
                if st.button("Cancel", type="secondary", width="stretch", key=f"no_del_an_{selected_id}"):
                    st.session_state.pop(f"confirm_del_analysis_{selected_id}", None)
                    st.rerun()

    # Show current non-completed state clearly
    if analysis_status == "not_started":
        render_empty_state(
            "🧠",
            "Ready to analyze this meeting",
            (
                f"This meeting has {len(sentences)} indexed transcript sentence(s). "
                "Click 'Analyze Meeting' above to extract the summary, discussion points, "
                "decisions, action items, unresolved issues, and risks."
            ),
        )
        return

    if analysis_status == "processing":
        st.info("Analysis is currently in progress. Please wait a moment and refresh if needed.")
        return

    if analysis_status == "failed":
        st.error(
            f"Last analysis attempt failed: {analysis.get('error_message') or 'Unknown error'}. "
            "Your original transcript is safely preserved. Click **Retry Analysis** above once ready."
        )
        return

    # ------------------------------------------------------------------
    # COMPLETED ANALYSIS DASHBOARD (7 sections + PDF/CSV Export)
    # ------------------------------------------------------------------

    # Export bar
    exp_l, exp_pdf, exp_csv = st.columns([2.6, 1.1, 1.1], vertical_alignment="center")
    with exp_l:
        st.caption(
            f"Analyzed on `{analysis.get('completed_at') or '—'}` UTC via "
            f"**{str(analysis.get('provider_name') or '—').upper()}** (`{analysis.get('model_name') or '—'}`) "
            f"• Attempt #{analysis.get('attempt_count') or 1}"
        )
    with exp_pdf:
        pdf_bytes = generate_analysis_pdf_bytes(bundle)
        st.download_button(
            "📄  Export PDF Report",
            data=pdf_bytes,
            file_name=_safe_filename(meeting["title"], "pdf"),
            mime="application/pdf",
            width="stretch",
            key=f"dl_pdf_{selected_id}",
        )
    with exp_csv:
        csv_bytes = generate_action_items_csv_bytes(export_actions)
        st.download_button(
            "📊  Export Actions CSV",
            data=csv_bytes,
            file_name=_safe_filename(f"{meeting['title']}_actions", "csv"),
            mime="text/csv",
            width="stretch",
            key=f"dl_csv_{selected_id}",
        )

    # 1. Meeting Overview
    with st.container(border=True):
        render_section_header("1. Meeting Overview", "High-level metadata and extracted counts.")
        st.markdown(
            f"**{meeting['title']}** &nbsp;|&nbsp; Date: **{meeting.get('meeting_date') or 'Unspecified'}** "
            f"&nbsp;|&nbsp; Status: {status_pill_html(meeting.get('status'))} "
            f"&nbsp;|&nbsp; Sentences Analyzed: **{analysis.get('transcript_sentence_count') or len(sentences)}**",
            unsafe_allow_html=True,
        )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Discussion Points", len(discussion_points), "💬")
    with k2:
        render_kpi_card("Decisions", len(decisions), "🧭")
    with k3:
        render_kpi_card("Action Items", len(action_items), "✅")
    with k4:
        render_kpi_card("Unresolved & Risks", len(unresolved_points) + len(risks), "⚠️")

    # 2. Executive Summary
    with st.container(border=True):
        render_section_header("2. Executive Summary", "Meeting purpose, overview, topics, and outcomes.")
        if analysis.get("meeting_purpose"):
            st.markdown(f"**Purpose:** {analysis['meeting_purpose']}")
        st.write(analysis.get("executive_summary") or meeting.get("summary") or "No summary recorded.")

        sum_l, sum_r = st.columns(2)
        with sum_l:
            topics = analysis.get("main_topics") or []
            st.markdown("**Main Topics**")
            if topics:
                for t in topics:
                    st.markdown(f"- {t}")
            else:
                st.caption("No topics listed.")
        with sum_r:
            outcomes = analysis.get("key_outcomes") or []
            st.markdown("**Key Outcomes**")
            if outcomes:
                for o in outcomes:
                    st.markdown(f"- {o}")
            else:
                st.caption("No outcomes listed.")

    # 3. Key Discussion Points
    with st.container(border=True):
        render_section_header(
            f"3. Key Discussion Points ({len(discussion_points)})",
            "Important discussion points grouped by category with speaker attribution.",
        )
        if not discussion_points:
            st.caption("No key discussion points were extracted from this transcript.")
        else:
            for dp in discussion_points:
                sids = dp.get("sentence_ids") or []
                lines = dp.get("source_lines") or []
                speaker = dp.get("speaker_name") or "Unattributed"
                st.markdown(
                    f'<div class="mm-utterance">'
                    f'<div class="mm-utterance-meta">'
                    f'<span class="mm-pill mm-pill-navy">{escape(str(dp.get("category") or "General"))}</span>'
                    f'<span class="mm-speaker">{escape(str(dp.get("topic") or ""))}</span>'
                    f'<span class="mm-timestamp">{escape(speaker)}</span>'
                    f'<span class="mm-timestamp">Refs: {escape(_format_citations(sids, lines))}</span>'
                    f'</div>'
                    f'<div class="mm-utterance-text">{escape(str(dp.get("summary") or ""))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # 4. Decisions Made
    with st.container(border=True):
        render_section_header(
            f"4. Decisions Made ({len(decisions)})",
            "Distinguishes confirmed decisions from proposals/suggestions with sentence citations.",
        )
        if not decisions:
            st.caption("No decisions were identified in this transcript.")
        else:
            for dec in decisions:
                conf = str(dec.get("confirmation_status") or "confirmed").lower()
                pill_cls = "mm-pill-success" if conf == "confirmed" else "mm-pill-warning"
                pill_label = "Confirmed" if conf == "confirmed" else "Suggested"
                code = dec.get("decision_code") or f"D-{dec.get('id')}"
                speaker = dec.get("decided_by") or "Speaker unspecified"
                sids = dec.get("sentence_ids") or []
                lines = dec.get("source_lines") or []

                st.markdown(
                    f'<div class="mm-utterance">'
                    f'<div class="mm-utterance-meta">'
                    f'<span class="mm-pill mm-pill-navy">{escape(code)}</span>'
                    f'<span class="mm-pill {pill_cls}">{pill_label}</span>'
                    f'<span class="mm-speaker">{escape(speaker)}</span>'
                    f'<span class="mm-timestamp">Refs: {escape(_format_citations(sids, lines))}</span>'
                    f'</div>'
                    f'<div class="mm-utterance-text">{escape(str(dec.get("decision_text") or ""))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                _render_source_evidence_expander(sids, sentence_map, f"Evidence for {code}")

    # 5. Action Items
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3.2, 1.1], vertical_alignment="center")
        with hdr_l:
            render_section_header(
                f"5. Action Items ({len(action_items)})",
                "Missing owners show as 'Unassigned'; missing deadlines show as 'Not specified'.",
            )
        with hdr_r:
            if st.button("Manage / Edit Tasks →", type="secondary", width="stretch", key=f"goto_edit_ai_{selected_id}"):
                navigate_to("Action Items")

        if not action_items:
            st.caption("No action items were extracted from this transcript.")
        else:
            ai_df = pd.DataFrame(
                [
                    {
                        "ID": row.get("action_code") or f"AI-{row['id']}",
                        "Task Description": row.get("task_description") or "",
                        "Owner": row.get("owner_name") or "Unassigned",
                        "Deadline": row.get("deadline") or "Not specified",
                        "Priority": str(row.get("priority") or "medium").title(),
                        "Status": display_task_status(row.get("completion_status")),
                        "Source Refs": _format_citations(row.get("sentence_ids") or [], row.get("source_lines") or []),
                        "Edited": "Yes" if row.get("is_user_edited") else "No",
                    }
                    for row in action_items
                ]
            )
            st.dataframe(
                ai_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "ID": st.column_config.TextColumn("ID", width="small"),
                    "Task Description": st.column_config.TextColumn("Task Description", width="large"),
                    "Owner": st.column_config.TextColumn("Owner", width="medium"),
                    "Deadline": st.column_config.TextColumn("Deadline", width="small"),
                    "Priority": st.column_config.TextColumn("Priority", width="small"),
                    "Status": st.column_config.TextColumn("Status", width="small"),
                    "Source Refs": st.column_config.TextColumn("Refs", width="medium"),
                    "Edited": st.column_config.TextColumn("Edited", width="small"),
                },
            )

    # 6. Unresolved Questions & 7. Risks and Dependencies
    col_u, col_r = st.columns(2, gap="large")
    with col_u:
        with st.container(border=True):
            render_section_header(
                f"6. Unresolved Questions ({len(unresolved_points)})",
                "Unanswered questions, postponed decisions, and follow-ups.",
            )
            if not unresolved_points:
                st.caption("No unresolved discussion points identified.")
            else:
                for u in unresolved_points:
                    issue = str(u.get("issue_type") or "needs_followup").replace("_", " ").title()
                    speaker = u.get("speaker_name") or "Unattributed"
                    sids = u.get("sentence_ids") or []
                    lines = u.get("source_lines") or []
                    st.markdown(
                        f'<div class="mm-utterance">'
                        f'<div class="mm-utterance-meta">'
                        f'<span class="mm-pill mm-pill-warning">{escape(issue)}</span>'
                        f'<span class="mm-speaker">{escape(speaker)}</span>'
                        f'<span class="mm-timestamp">Refs: {escape(_format_citations(sids, lines))}</span>'
                        f'</div>'
                        f'<div class="mm-utterance-text">{escape(str(u.get("description") or ""))}</div>'
                        f'<div class="mm-kpi-sub"><b>Why unresolved:</b> {escape(str(u.get("reason_unresolved") or ""))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    with col_r:
        with st.container(border=True):
            render_section_header(
                f"7. Risks & Dependencies ({len(risks)})",
                "Transcript-grounded risks, task dependencies, and blockers.",
            )
            if not risks:
                st.caption("No risks or dependencies identified in this transcript.")
            else:
                for r in risks:
                    item_type = str(r.get("item_type") or "risk").title()
                    impact = str(r.get("impact_level") or "medium").title()
                    impact_cls = "mm-pill-danger" if impact == "High" else ("mm-pill-warning" if impact == "Medium" else "mm-pill-navy")
                    related = ", ".join(r.get("related_action_ids") or [])
                    sids = r.get("sentence_ids") or []
                    lines = r.get("source_lines") or []
                    rel_html = f'<span class="mm-timestamp">Actions: {escape(related)}</span>' if related else ""
                    st.markdown(
                        f'<div class="mm-utterance">'
                        f'<div class="mm-utterance-meta">'
                        f'<span class="mm-pill mm-pill-navy">{escape(item_type)}</span>'
                        f'<span class="mm-pill {impact_cls}">Impact: {escape(impact)}</span>'
                        f'{rel_html}'
                        f'<span class="mm-timestamp">Refs: {escape(_format_citations(sids, lines))}</span>'
                        f'</div>'
                        f'<div class="mm-utterance-text">{escape(str(r.get("description") or ""))}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # 8. Speaker Insights (strictly factual, zero personal judgments)
    speaker_insights = compute_speaker_insights(
        sentences=sentences,
        discussion_points=discussion_points,
        decisions=decisions,
        action_items=action_items,
    )
    with st.container(border=True):
        render_section_header(
            f"8. Speaker Insights ({len(speaker_insights)})",
            "Factual summary of speaker participation, topics raised, decisions communicated, and tasks assigned.",
        )
        if not speaker_insights:
            st.caption("No speaker-attributed transcript lines were available for speaker insights.")
        else:
            sp_df = pd.DataFrame(
                [
                    {
                        "Speaker": s["speaker"],
                        "Sentences": s["sentence_count"],
                        "Turns": s["turn_count"] if s["turn_count"] else "—",
                        "Lines": s["line_range"],
                        "Discussion Topics": ", ".join(s["discussion_topics"]) or "—",
                        "Decisions Communicated": len(s["decisions_communicated"]),
                        "Tasks Assigned": len(s["tasks_assigned"]),
                    }
                    for s in speaker_insights
                ]
            )
            st.dataframe(sp_df, width="stretch", hide_index=True)

            for s in speaker_insights:
                if s["decisions_communicated"] or s["tasks_assigned"]:
                    with st.expander(f"Details for {s['speaker']}", expanded=False):
                        if s["decisions_communicated"]:
                            st.markdown("**Decisions Communicated:**")
                            for d in s["decisions_communicated"]:
                                st.markdown(f"- `{d['code']}` *({d['status'].title()})*: {d['text']}")
                        if s["tasks_assigned"]:
                            st.markdown("**Tasks Assigned:**")
                            for t in s["tasks_assigned"]:
                                st.markdown(
                                    f"- `{t['code']}` *({display_task_status(t['status'])}, Due: {t['deadline']})*: {t['task']}"
                                )
