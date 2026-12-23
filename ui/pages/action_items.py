"""Page 4: Action Items Management, Progress Dashboard & Deadlines (Phase 7).

All metrics, charts, reminders, and tables are derived strictly from real SQLite
records with zero invented tasks, owners, deadlines, or external notifications.
"""

from collections import Counter
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

import config
from database import (
    acknowledge_reminder,
    create_action_item,
    delete_action_item,
    list_acknowledged_reminder_keys,
    list_action_items,
    list_meetings,
    update_action_item,
    update_action_item_status,
)
from modules.action_extractor import display_task_status
from ui.charts import (
    build_action_priority_chart,
    build_action_status_chart,
    build_overdue_vs_completed_chart,
    build_weekly_completion_chart,
)
from ui.components import (
    navigate_to,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
)
from utils.deadlines import build_active_reminders, classify_deadline, get_local_now
from utils.exporters import generate_action_items_csv_bytes
from utils.workspace import get_current_workspace_id


_PRIORITY_OPTIONS = ["low", "medium", "high", "critical"]
_STATUS_OPTIONS = ["open", "in_progress", "completed", "blocked"]
_APPROVAL_OPTIONS = ["pending", "approved", "needs_review", "rejected"]
_DEADLINE_BUCKETS = {
    "all": "All Deadlines",
    "overdue": "Overdue",
    "due_24h": "Due in 24h",
    "due_7d": "Due in 7 days",
    "later": "Later (>7 days)",
    "not_specified": "Not specified",
    "unparsed": "Custom / Unparsed",
    "completed": "Completed",
}


def _build_weekly_completion_rows(items: list[dict]) -> list[dict]:
    """Aggregate real completed tasks by ISO week start (Monday) from ``completed_at``."""
    week_counts: Counter[str] = Counter()
    for item in items:
        if str(item.get("completion_status") or "").lower() != "completed":
            continue
        ts_raw = item.get("completed_at")
        if not ts_raw:
            continue
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        monday = dt.date() - timedelta(days=dt.weekday())
        week_counts[monday.isoformat()] += 1
    return [{"week_label": wk, "completed_count": week_counts[wk]} for wk in sorted(week_counts.keys())]


def render_action_items_page() -> None:
    """Render the complete Phase 7 Action Items Dashboard, Reminders, and CRUD UI."""
    local_now = get_local_now()
    tz_label = local_now.tzname() or str(local_now.tzinfo or "Local")

    render_hero(
        badge="Phase 7 • Task Management & Deadline Tracking",
        title="Action Items",
        subtitle=(
            "Track progress across every meeting, add manual tasks, manage owners and deadlines "
            f"({tz_label} timezone), review duplicate-free reminders, and preserve original AI extractions."
        ),
    )

    if st.session_state.get("ai_edit_flash"):
        st.success(st.session_state.pop("ai_edit_flash"))

    ws_id = get_current_workspace_id()
    try:
        items = list_action_items(workspace_id=ws_id, db_path=config.DB_PATH)
        meetings = list_meetings(workspace_id=ws_id, db_path=config.DB_PATH)
        ack_keys = list_acknowledged_reminder_keys(workspace_id=ws_id, db_path=config.DB_PATH)
    except RuntimeError:
        st.error("Could not read action items right now.")
        return

    # Classify deadlines in user's local timezone
    assessments = {int(i["id"]): classify_deadline(i, now=local_now) for i in items}
    total_count = len(items)
    pending_count = sum(1 for i in items if i.get("completion_status") == "open")
    in_progress_count = sum(1 for i in items if i.get("completion_status") == "in_progress")
    completed_count = sum(1 for i in items if i.get("completion_status") == "completed")
    blocked_count = sum(1 for i in items if i.get("completion_status") == "blocked")
    overdue_count = sum(1 for a in assessments.values() if a.bucket == "overdue")
    due_24h_count = sum(1 for a in assessments.values() if a.bucket == "due_24h")
    due_7d_count = sum(1 for a in assessments.values() if a.bucket in {"due_24h", "due_7d"})
    completion_pct = round((completed_count / total_count) * 100.0, 1) if total_count > 0 else 0.0

    # 8-KPI Progress Dashboard
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Total Action Items", total_count, "📋")
    with r1[1]:
        render_kpi_card("Pending", pending_count, "⏳")
    with r1[2]:
        render_kpi_card("In Progress", in_progress_count, "🔄")
    with r1[3]:
        render_kpi_card("Completed", completed_count, "✅", f"{completion_pct:.1f}% completion rate")

    r2 = st.columns(4)
    with r2[0]:
        render_kpi_card("Blocked", blocked_count, "🚧")
    with r2[1]:
        render_kpi_card("Overdue", overdue_count, "🚨", f"Checked in {tz_label}")
    with r2[2]:
        render_kpi_card("Due Soon (≤7d)", due_7d_count, "📅", f"{due_24h_count} due within 24h")
    with r2[3]:
        render_kpi_card("Completion %", f"{completion_pct:.1f}%", "🎯", f"{completed_count}/{total_count} done")

    # Add New Manual Action Item (always available if at least one meeting exists)
    with st.expander("➕  Add New Action Item Manually", expanded=False):
        if not meetings:
            st.info("Create or upload a meeting first so the action item can be linked to a meeting.")
        else:
            meeting_opts = {int(m["id"]): f"#{m['id']} — {m['title']}" for m in meetings}
            with st.form(key="form_create_manual_action", clear_on_submit=True):
                m_col, p_col, s_col = st.columns([2.2, 1, 1])
                with m_col:
                    new_meeting_id = st.selectbox(
                        "Related Meeting *",
                        options=list(meeting_opts.keys()),
                        format_func=lambda mid: meeting_opts[mid],
                    )
                with p_col:
                    new_prio = st.selectbox(
                        "Priority",
                        options=_PRIORITY_OPTIONS,
                        index=1,
                        format_func=lambda v: v.title(),
                    )
                with s_col:
                    new_stat = st.selectbox(
                        "Status",
                        options=_STATUS_OPTIONS,
                        index=0,
                        format_func=display_task_status,
                    )
                new_desc = st.text_area(
                    "Task Description *",
                    placeholder="Enter a clear, actionable task...",
                    height=80,
                )
                o_col, d_mode_col, d_val_col = st.columns([1.4, 1.2, 1.4])
                with o_col:
                    new_own = st.text_input("Owner (blank = Unassigned)", placeholder="e.g., Priya Verma")
                with d_mode_col:
                    new_date_pick = st.date_input("Pick Deadline Date (optional)", value=None)
                with d_val_col:
                    new_dl_text = st.text_input(
                        "Or Deadline Text (optional)",
                        placeholder="e.g., Friday 5:00 PM",
                    )
                new_ctx = st.text_input("Notes / Context (optional)", placeholder="Optional background note")
                if st.form_submit_button("➕  Create Action Item", type="primary"):
                    chosen_deadline = (
                        new_dl_text.strip()
                        if new_dl_text.strip()
                        else (new_date_pick.isoformat() if new_date_pick else None)
                    )
                    try:
                        created_id = create_action_item(
                            meeting_id=int(new_meeting_id),
                            task_description=new_desc,
                            owner_name=new_own,
                            deadline=chosen_deadline,
                            priority=new_prio,
                            completion_status=new_stat,
                            approval_status="approved",
                            discussion_context=new_ctx,
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                        st.session_state["ai_edit_flash"] = f"Created manual action item **#{created_id}**."
                        st.rerun()
                    except (ValueError, RuntimeError) as exc:
                        st.error(f"Could not create action item: {exc}")

    if not items:
        render_empty_state(
            "✅",
            "No action items in SQLite yet",
            (
                "Upload a meeting transcript and run AI Analysis, or use 'Add New Action Item Manually' above "
                "once you have at least one saved meeting."
            ),
        )
        _, c1, c2, _ = st.columns([1.0, 1.2, 1.2, 1.0])
        with c1:
            if st.button("⬆️  Upload Transcript", type="primary", width="stretch", key="actions_upload_cta"):
                navigate_to("Upload Meeting")
        with c2:
            if st.button("🧠  Meeting Analysis", type="secondary", width="stretch", key="actions_analysis_cta"):
                navigate_to("Meeting Analysis")
        return

    # Charts Dashboard (strictly from real SQLite data)
    with st.container(border=True):
        render_section_header(
            "Progress & Distribution Analytics",
            "Every chart reflects live records from SQLite (no sample or synthetic series).",
        )
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Action Items by Status**")
            status_counts = {
                "Pending": pending_count,
                "In Progress": in_progress_count,
                "Completed": completed_count,
                "Blocked": blocked_count,
            }
            st.plotly_chart(build_action_status_chart(status_counts), width="stretch")
        with ch2:
            st.markdown("**Action Items by Priority**")
            prio_counts = Counter(str(i.get("priority") or "medium").lower() for i in items)
            st.plotly_chart(build_action_priority_chart(prio_counts), width="stretch")

        ch3, ch4 = st.columns(2)
        with ch3:
            st.markdown("**Weekly Task Completion Trend**")
            weekly_rows = _build_weekly_completion_rows(items)
            st.plotly_chart(build_weekly_completion_chart(weekly_rows), width="stretch")
        with ch4:
            st.markdown("**Overdue vs Completed Tasks**")
            on_track_active = max(0, (total_count - completed_count) - overdue_count)
            st.plotly_chart(
                build_overdue_vs_completed_chart(overdue_count, completed_count, on_track_active),
                width="stretch",
            )

    # In-App Deadline & Reminders Center (duplicate-free, no emails sent)
    reminders = build_active_reminders(items, acknowledged_keys=ack_keys, now=local_now)
    with st.container(border=True):
        render_section_header(
            f"Deadline Reminders ({len(reminders)} active)",
            f"Evaluated in local timezone ({tz_label}). Reminders are deduplicated in SQLite; no emails or external alerts are sent.",
        )
        if not reminders:
            st.success("All caught up — no unacknowledged overdue or upcoming (≤7d) reminders.")
        else:
            for rem in reminders[:15]:
                icon = "🚨" if rem["reminder_type"] == "overdue" else ("⏰" if rem["reminder_type"] == "due_24h" else "📅")
                rel_note = " (relative to meeting date)" if rem.get("is_relative") else ""
                rc1, rc2 = st.columns([4.2, 1.0], vertical_alignment="center")
                with rc1:
                    st.markdown(
                        f"{icon} **{rem['label']}** — `{rem['action_code']}` {rem['task_description']}  \n"
                        f"<span style='font-size:0.8rem;color:#64748B;'>Owner: {rem['owner_name']} | "
                        f"Deadline: {rem['deadline']}{rel_note} | Meeting: {rem['meeting_title']}</span>",
                        unsafe_allow_html=True,
                    )
                with rc2:
                    if st.button(
                        "Dismiss",
                        type="secondary",
                        width="stretch",
                        key=f"ack_rem_{rem['action_item_id']}_{rem['reminder_type']}_{rem['due_date_iso']}",
                    ):
                        acknowledge_reminder(
                            rem["action_item_id"],
                            rem["reminder_type"],
                            rem["due_date_iso"],
                            workspace_id=ws_id,
                            db_path=config.DB_PATH,
                        )
                        st.rerun()

    # Search, Filter & Export Table
    with st.container(border=True):
        top_l, top_r = st.columns([3.0, 1.2], vertical_alignment="center")
        with top_l:
            render_section_header("Filter, Search & Export Action Items")
        with top_r:
            csv_bytes = generate_action_items_csv_bytes(items)
            st.download_button(
                "📊  Export All CSV",
                data=csv_bytes,
                file_name="meetmind_action_items.csv",
                mime="text/csv",
                width="stretch",
                key="dl_all_actions_csv",
            )

        s_col, o_col, m_col = st.columns([2.2, 1.4, 1.4])
        with s_col:
            desc_filter = st.text_input("Search Task Description", placeholder="Search tasks...", key="ai_desc_filter")
        with o_col:
            owner_filter = st.text_input("Filter by Owner", placeholder="Owner name or 'Unassigned'...", key="ai_owner_filter")
        with m_col:
            meeting_options = ["All"] + sorted({str(i["meeting_title"]) for i in items})
            meeting_filter = st.selectbox("Meeting", meeting_options, key="ai_meeting_filter")

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            priority_filter = st.selectbox(
                "Priority",
                ["All"] + _PRIORITY_OPTIONS,
                format_func=lambda v: v.title(),
                key="ai_priority_filter",
            )
        with f2:
            status_filter = st.selectbox(
                "Status",
                ["All"] + _STATUS_OPTIONS,
                format_func=lambda v: "All" if v == "All" else display_task_status(v),
                key="ai_status_filter",
            )
        with f3:
            deadline_filter = st.selectbox(
                "Deadline Status",
                list(_DEADLINE_BUCKETS.keys()),
                format_func=lambda v: _DEADLINE_BUCKETS[v],
                key="ai_deadline_filter",
            )
        with f4:
            approval_filter = st.selectbox(
                "Approval",
                ["All"] + _APPROVAL_OPTIONS,
                format_func=lambda v: "All" if v == "All" else v.replace("_", " ").title(),
                key="ai_approval_filter",
            )

        filtered = items
        if desc_filter.strip():
            term = desc_filter.strip().lower()
            filtered = [i for i in filtered if term in str(i.get("task_description") or "").lower()]
        if owner_filter.strip():
            term = owner_filter.strip().lower()
            filtered = [i for i in filtered if term in str(i.get("owner_name") or "Unassigned").lower()]
        if priority_filter != "All":
            filtered = [i for i in filtered if str(i.get("priority")).lower() == priority_filter]
        if status_filter != "All":
            filtered = [i for i in filtered if str(i.get("completion_status")) == status_filter]
        if deadline_filter != "all":
            filtered = [i for i in filtered if assessments[int(i["id"])].bucket == deadline_filter]
        if approval_filter != "All":
            filtered = [i for i in filtered if str(i.get("approval_status") or "pending").lower() == approval_filter]
        if meeting_filter != "All":
            filtered = [i for i in filtered if str(i.get("meeting_title")) == meeting_filter]

        st.markdown(f"**Showing {len(filtered)} of {total_count} task(s)**")
        df = pd.DataFrame(
            [
                {
                    "ID": row.get("action_code") or f"AI-{row['id']}",
                    "Task Description": row["task_description"],
                    "Owner": row["owner_name"] or "Unassigned",
                    "Deadline": row["deadline"] or "Not specified",
                    "Due Indicator": assessments[int(row["id"])].label,
                    "Priority": str(row.get("priority") or "medium").title(),
                    "Status": display_task_status(row["completion_status"]),
                    "Approval": str(row.get("approval_status") or "pending").replace("_", " ").title(),
                    "Origin": "Manual" if row.get("is_manual") else ("AI (Edited)" if row.get("is_user_edited") else "AI"),
                    "Created": str(row.get("created_at") or "")[:10],
                    "Updated": str(row.get("updated_at") or "")[:10],
                    "Meeting": row["meeting_title"],
                }
                for row in filtered
            ]
        )
        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "ID": st.column_config.TextColumn("ID", width="small"),
                "Task Description": st.column_config.TextColumn("Task Description", width="large"),
                "Owner": st.column_config.TextColumn("Owner", width="small"),
                "Deadline": st.column_config.TextColumn("Deadline", width="small"),
                "Due Indicator": st.column_config.TextColumn("Due Status", width="small"),
                "Priority": st.column_config.TextColumn("Priority", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
                "Approval": st.column_config.TextColumn("Approval", width="small"),
                "Origin": st.column_config.TextColumn("Origin", width="small"),
                "Created": st.column_config.TextColumn("Created", width="small"),
                "Updated": st.column_config.TextColumn("Updated", width="small"),
                "Meeting": st.column_config.TextColumn("Meeting", width="medium"),
            },
        )

    # Action Item Editor, Quick Status & Confirmed Delete
    with st.container(border=True):
        render_section_header(
            "Edit, Update Status or Delete Action Item",
            "Original AI-extracted values remain preserved when you edit extracted items.",
        )
        item_map: dict[int, dict] = {int(i["id"]): i for i in items}
        edit_id = int(
            st.selectbox(
                "Select Action Item",
                options=list(item_map.keys()),
                format_func=lambda aid: (
                    f"{item_map[aid].get('action_code') or f'AI-{aid}'} — "
                    f"{item_map[aid]['task_description'][:60]} "
                    f"[{display_task_status(item_map[aid].get('completion_status'))}] "
                    f"({item_map[aid]['meeting_title']})"
                ),
                key="ai_edit_selector",
            )
        )
        target = item_map[edit_id]
        due_info = assessments[edit_id]

        q1, q2, q3 = st.columns([2.2, 1.3, 1.0], vertical_alignment="center")
        with q1:
            st.caption(
                f"Meeting: **{target['meeting_title']}** | Due Status: **{due_info.label}** | "
                f"Created: `{target.get('created_at') or '—'}` | Updated: `{target.get('updated_at') or '—'}`"
            )
        with q2:
            if target.get("completion_status") != "completed":
                if st.button("✔  Mark Completed", type="secondary", width="stretch", key=f"quick_done_{edit_id}"):
                    update_action_item_status(edit_id, "completed", workspace_id=ws_id, db_path=config.DB_PATH)
                    st.session_state["ai_edit_flash"] = (
                        f"Marked **{target.get('action_code') or f'AI-{edit_id}'}** as Completed."
                    )
                    st.rerun()
            else:
                if st.button("↺  Reopen Task", type="secondary", width="stretch", key=f"quick_reopen_{edit_id}"):
                    update_action_item_status(edit_id, "open", workspace_id=ws_id, db_path=config.DB_PATH)
                    st.session_state["ai_edit_flash"] = (
                        f"Reopened **{target.get('action_code') or f'AI-{edit_id}'}**."
                    )
                    st.rerun()
        with q3:
            if st.session_state.get("confirm_delete_action_id") != edit_id:
                if st.button("🗑️  Delete", type="secondary", width="stretch", key=f"req_del_ai_{edit_id}"):
                    st.session_state["confirm_delete_action_id"] = edit_id
                    st.rerun()

        if st.session_state.get("confirm_delete_action_id") == edit_id:
            st.warning(
                f"Confirm permanent deletion of **{target.get('action_code') or f'AI-{edit_id}'}** — "
                f"\"{target['task_description'][:80]}\"?"
            )
            dy, dn, _ = st.columns([1.2, 1.2, 3])
            with dy:
                if st.button("Confirm Delete", type="primary", width="stretch", key=f"confirm_del_ai_{edit_id}"):
                    deleted = delete_action_item(edit_id, workspace_id=ws_id, db_path=config.DB_PATH)
                    st.session_state.pop("confirm_delete_action_id", None)
                    if deleted:
                        st.session_state["ai_edit_flash"] = f"Deleted action item **{target.get('action_code') or f'AI-{edit_id}'}**."
                    st.rerun()
            with dn:
                if st.button("Cancel", type="secondary", width="stretch", key=f"cancel_del_ai_{edit_id}"):
                    st.session_state.pop("confirm_delete_action_id", None)
                    st.rerun()

        if target.get("ai_original_task"):
            with st.expander("Original AI-Extracted Values & Source Context", expanded=bool(target.get("is_user_edited"))):
                st.markdown(f"- **Original Task:** {target.get('ai_original_task')}")
                st.markdown(f"- **Original Owner:** {target.get('ai_original_owner') or 'Unassigned'}")
                st.markdown(f"- **Original Deadline:** {target.get('ai_original_deadline') or 'Not specified'}")
                st.markdown(f"- **Original Priority:** {str(target.get('ai_original_priority') or 'medium').title()}")
                if target.get("discussion_context"):
                    st.markdown(f"- **Discussion Context:** {target['discussion_context']}")
                if target.get("source_excerpt"):
                    st.markdown(f"- **Source Excerpt:** {target['source_excerpt']}")

        with st.form(key=f"form_edit_action_{edit_id}"):
            new_task = st.text_area(
                "Task Description *",
                value=str(target.get("task_description") or ""),
                height=90,
            )
            e1, e2, e3, e4, e5 = st.columns(5)
            with e1:
                new_owner = st.text_input(
                    "Owner (blank = Unassigned)",
                    value=str(target.get("owner_name") or ""),
                )
            with e2:
                new_deadline = st.text_input(
                    "Deadline (blank = Not specified)",
                    value=str(target.get("deadline") or ""),
                )
            with e3:
                cur_prio = str(target.get("priority") or "medium").lower()
                prio_idx = _PRIORITY_OPTIONS.index(cur_prio) if cur_prio in _PRIORITY_OPTIONS else 1
                new_priority = st.selectbox(
                    "Priority",
                    options=_PRIORITY_OPTIONS,
                    index=prio_idx,
                    format_func=lambda v: v.title(),
                )
            with e4:
                cur_status = str(target.get("completion_status") or "open").lower()
                stat_idx = _STATUS_OPTIONS.index(cur_status) if cur_status in _STATUS_OPTIONS else 0
                new_status = st.selectbox(
                    "Status",
                    options=_STATUS_OPTIONS,
                    index=stat_idx,
                    format_func=display_task_status,
                )
            with e5:
                cur_app = str(target.get("approval_status") or "pending").lower()
                app_idx = _APPROVAL_OPTIONS.index(cur_app) if cur_app in _APPROVAL_OPTIONS else 0
                new_approval = st.selectbox(
                    "Approval",
                    options=_APPROVAL_OPTIONS,
                    index=app_idx,
                    format_func=lambda v: v.replace("_", " ").title(),
                )

            pick_override = st.date_input(
                "Optional: Override deadline with calendar date",
                value=None,
                key=f"cal_override_{edit_id}",
            )

            if st.form_submit_button("💾  Save Changes", type="primary"):
                final_deadline = pick_override.isoformat() if pick_override else new_deadline
                try:
                    updated = update_action_item(
                        action_item_id=edit_id,
                        task_description=new_task,
                        owner_name=new_owner,
                        deadline=final_deadline,
                        priority=new_priority,
                        completion_status=new_status,
                        approval_status=new_approval,
                        workspace_id=ws_id,
                        db_path=config.DB_PATH,
                    )
                    if updated:
                        st.session_state["ai_edit_flash"] = (
                            f"Updated action item **{target.get('action_code') or f'AI-{edit_id}'}**."
                        )
                        st.rerun()
                    else:
                        st.error("Action item could not be found.")
                except (ValueError, RuntimeError) as exc:
                    st.error(f"Could not update action item: {exc}")
