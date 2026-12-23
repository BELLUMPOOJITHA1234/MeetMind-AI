"""Page 1: Executive SaaS Dashboard displaying real SQLite metrics and activity."""

import pandas as pd
import streamlit as st

import config
from database import get_dashboard_snapshot
from ui.charts import build_meeting_activity_chart
from utils.workspace import get_current_workspace_id
from ui.components import (
    navigate_to,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
)


def render_dashboard_page() -> None:
    """Render the MeetMind AI overview dashboard."""
    render_hero(
        badge="MeetMind AI • Executive Workspace",
        title="Welcome to MeetMind AI",
        subtitle=(
            f"{config.APP_SUBTITLE}. Track meetings, manage transcripts, "
            "and prepare structured workflows powered by your local SQLite workspace."
        ),
    )

    ws_id = get_current_workspace_id()
    try:
        snapshot = get_dashboard_snapshot(recent_limit=8, workspace_id=ws_id, db_path=config.DB_PATH)
    except RuntimeError:
        st.error("Unable to load dashboard data right now. Please refresh and try again.")
        return

    metrics = snapshot["metrics"]
    activity = snapshot["activity"]
    recent_meetings = snapshot["recent_meetings"]

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Meetings",
            metrics["total_meetings"],
            "🗂️",
            "Saved in SQLite",
        )
    with k2:
        render_kpi_card(
            "Total Decisions",
            metrics["total_decisions"],
            "🧭",
            "Recorded outcomes",
        )
    with k3:
        render_kpi_card(
            "Pending Action Items",
            metrics["pending_action_items"],
            "⏳",
            "Open, in progress, or blocked",
        )
    with k4:
        render_kpi_card(
            "Completed Tasks",
            metrics["completed_tasks"],
            "✅",
            "Finished action items",
        )

    # Quick Actions Bar
    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
    render_section_header("Quick Actions", "Jump directly to core workspace pages.")
    q1, q2, q3, q4, q5 = st.columns(5)
    with q1:
        if st.button("🎙️  Live Meeting", type="primary", width="stretch", key="qa_live"):
            navigate_to("Live Meeting")
    with q2:
        if st.button("⬆️  Upload Meeting", type="secondary", width="stretch", key="qa_upload"):
            navigate_to("Upload Meeting")
    with q3:
        if st.button("🗂️  Meeting History", type="secondary", width="stretch", key="qa_history"):
            navigate_to("Meeting History")
    with q4:
        if st.button("✅  Action Items", type="secondary", width="stretch", key="qa_actions"):
            navigate_to("Action Items")
    with q5:
        if st.button("📈  Evaluation", type="secondary", width="stretch", key="qa_eval"):
            navigate_to("Evaluation")

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    # Analytics & Recent Meetings Row
    left_col, right_col = st.columns([1.05, 1.2], gap="large")

    with left_col:
        with st.container(border=True):
            render_section_header(
                "Meeting Activity",
                "Distribution of saved meetings by meeting date.",
            )
            fig = build_meeting_activity_chart(activity)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with right_col:
        with st.container(border=True):
            render_section_header(
                "Recent Meetings",
                "Latest transcripts stored in your SQLite database.",
            )
            if not recent_meetings:
                render_empty_state(
                    "📭",
                    "No meetings saved yet",
                    "Upload a .txt transcript or paste meeting notes to see them appear here.",
                )
            else:
                table_rows = [
                    {
                        "ID": row["id"],
                        "Meeting Title": row["title"],
                        "Date": row["meeting_date"] or "—",
                        "Status": str(row["status"]).title(),
                        "Segments": row["segment_count"],
                        "Decisions": row["decision_count"],
                        "Tasks": row["action_item_count"],
                    }
                    for row in recent_meetings
                ]
                df = pd.DataFrame(table_rows)
                st.dataframe(
                    df,
                    width="stretch",
                    hide_index=True,
                    height=290,
                    column_config={
                        "ID": st.column_config.NumberColumn("ID", width="small"),
                        "Meeting Title": st.column_config.TextColumn("Meeting Title", width="large"),
                        "Date": st.column_config.TextColumn("Date", width="small"),
                        "Status": st.column_config.TextColumn("Status", width="small"),
                        "Segments": st.column_config.NumberColumn("Lines", width="small"),
                        "Decisions": st.column_config.NumberColumn("Decisions", width="small"),
                        "Tasks": st.column_config.NumberColumn("Tasks", width="small"),
                    },
                )
