"""Page 5: Meeting Evaluation & AI Extraction Quality Dashboard (Phase 7).

Computes real, deterministic quality metrics strictly from persisted SQLite
meeting analyses (discussion points, decisions, action items, owners, deadlines,
unresolved issues, risks, and transcript sentence citation coverage).
Preserves the honest Gold-Standard Precision/Recall/F1 calculator without ever
inventing benchmark scores.
"""

import pandas as pd
import streamlit as st

import config
from database import list_all_meeting_analyses
from modules.evaluation import compute_prf1, evaluate_workspace_analyses
from utils.workspace import get_current_workspace_id
from ui.charts import build_evaluation_dimensions_chart, build_meeting_completeness_chart
from ui.components import (
    navigate_to,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
)


def render_evaluation_page() -> None:
    """Render real-data extraction quality evaluation and gold-standard P/R/F1 tools."""
    render_hero(
        badge="Phase 7 • Extraction Quality • Zero Synthetic Scores",
        title="Meeting Evaluation",
        subtitle=(
            "Assess AI meeting analysis quality across all 8 dimensions — discussion points, decisions, "
            "action items, owner & deadline identification, unresolved issues, risks, and transcript coverage."
        ),
    )

    ws_id = get_current_workspace_id()
    try:
        bundles = list_all_meeting_analyses(workspace_id=ws_id, db_path=config.DB_PATH)
    except RuntimeError:
        st.error("Could not load meeting evaluation data right now.")
        return

    summary = evaluate_workspace_analyses(bundles)
    reports = summary["reports"]
    analyzed_count = summary["analyzed_count"]
    total_meetings = summary["total_meetings"]
    missing_owners = summary["missing_owner_items"]
    missing_deadlines = summary["missing_deadline_items"]

    # Top KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Avg Completeness",
            f"{summary['avg_completeness']:.1f}%" if analyzed_count else "—",
            "🏆",
            f"{analyzed_count} of {total_meetings} meetings analyzed",
        )
    with k2:
        render_kpi_card(
            "Transcript Coverage",
            f"{summary['avg_transcript_coverage']:.1f}%" if analyzed_count else "—",
            "📚",
            "Unique sentences cited by AI",
        )
    with k3:
        render_kpi_card(
            "Owner Identification",
            f"{summary['avg_owner_pct']:.1f}%" if analyzed_count else "—",
            "👤",
            f"{len(missing_owners)} task(s) unassigned",
        )
    with k4:
        render_kpi_card(
            "Deadline Identification",
            f"{summary['avg_deadline_pct']:.1f}%" if analyzed_count else "—",
            "📅",
            f"{len(missing_deadlines)} task(s) missing deadline",
        )

    if analyzed_count == 0:
        render_empty_state(
            "📈",
            "No analyzed meetings available yet",
            (
                "MeetMind AI never displays invented evaluation scores. Run AI Analysis on a saved meeting "
                "to populate real completeness, coverage, and accountability metrics."
            ),
        )
        if st.button("🧠  Go to Meeting Analysis", type="primary", key="eval_go_analysis"):
            navigate_to("Meeting Analysis")
    else:
        # Quality Charts
        with st.container(border=True):
            render_section_header(
                "Extraction Quality Overview",
                "Weighted completeness score calculated transparently from stored SQLite records.",
            )
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Average Quality by Dimension**")
                st.plotly_chart(
                    build_evaluation_dimensions_chart(summary["dimension_averages"]),
                    width="stretch",
                )
            with c2:
                st.markdown("**Completeness Score by Meeting**")
                st.plotly_chart(
                    build_meeting_completeness_chart(reports),
                    width="stretch",
                )

        # Missing Owner / Deadline Warnings
        if missing_owners or missing_deadlines:
            with st.container(border=True):
                render_section_header(
                    "Accountability Warnings (Missing Owners / Deadlines)",
                    "AI outputs without explicit owners or deadlines are flagged honestly instead of guessed.",
                )
                w1, w2 = st.columns(2)
                with w1:
                    st.warning(f"**Missing Owners ({len(missing_owners)})**")
                    if missing_owners:
                        for item in missing_owners[:10]:
                            st.markdown(
                                f"- `{item['action_code']}` ({item['meeting_title']}): {item['task_description']}"
                            )
                    else:
                        st.caption("All tasks have explicit owners.")
                with w2:
                    st.warning(f"**Missing Deadlines ({len(missing_deadlines)})**")
                    if missing_deadlines:
                        for item in missing_deadlines[:10]:
                            st.markdown(
                                f"- `{item['action_code']}` ({item['meeting_title']}): {item['task_description']}"
                            )
                    else:
                        st.caption("All tasks have explicit deadlines.")
        else:
            st.success("No missing owner or deadline warnings across analyzed meetings.")

        # Per-Meeting Summary Table
        with st.container(border=True):
            render_section_header(
                f"Per-Meeting Evaluation Table ({total_meetings} meetings)",
                "Unanalyzed meetings are clearly marked as 'Not Analyzed' with zero fabricated scores.",
            )
            df = pd.DataFrame(
                [
                    {
                        "ID": r.meeting_id,
                        "Title": r.title,
                        "Date": r.meeting_date or "—",
                        "Status": r.quality_label,
                        "Completeness": f"{r.completeness_score:.1f}%" if r.analyzed else "—",
                        "Coverage": f"{r.transcript_coverage_pct:.1f}%" if r.analyzed else "—",
                        "Disc": r.discussion_count if r.analyzed else "—",
                        "Decs": r.decision_count if r.analyzed else "—",
                        "Tasks": r.action_item_count if r.analyzed else "—",
                        "Owners %": f"{r.owner_identified_pct:.0f}%" if r.analyzed and r.action_item_count else "—",
                        "Deadlines %": f"{r.deadline_identified_pct:.0f}%" if r.analyzed and r.action_item_count else "—",
                        "Unres": r.unresolved_count if r.analyzed else "—",
                        "Risks": r.risk_count if r.analyzed else "—",
                    }
                    for r in reports
                ]
            )
            st.dataframe(df, width="stretch", hide_index=True)

        # Individual Meeting Dimension Drill-Down
        analyzed_reports = [r for r in reports if r.analyzed]
        with st.container(border=True):
            render_section_header(
                "Inspect Individual Meeting Quality Report",
                "View every quality dimension, weight, citation ratio, and flagged task for a single meeting.",
            )
            rep_map = {r.meeting_id: r for r in analyzed_reports}
            sel_mid = int(
                st.selectbox(
                    "Select Analyzed Meeting",
                    options=list(rep_map.keys()),
                    format_func=lambda mid: f"#{mid} — {rep_map[mid].title} ({rep_map[mid].completeness_score:.1f}% • {rep_map[mid].quality_label})",
                    key="eval_meeting_picker",
                )
            )
            rep = rep_map[sel_mid]
            d_cols = st.columns(4)
            with d_cols[0]:
                render_kpi_card("Completeness Score", f"{rep.completeness_score:.1f}%", "🏆", rep.quality_label)
            with d_cols[1]:
                render_kpi_card(
                    "Transcript Coverage",
                    f"{rep.transcript_coverage_pct:.1f}%",
                    "📚",
                    f"{rep.cited_sentence_count}/{rep.sentence_count} sentences",
                )
            with d_cols[2]:
                render_kpi_card("Missing Owners", len(rep.missing_owner_items), "👤")
            with d_cols[3]:
                render_kpi_card("Missing Deadlines", len(rep.missing_deadline_items), "📅")

            st.caption(f"AI Engine: `{rep.provider_name or '—'}` / `{rep.model_name or '—'}`")
            dim_df = pd.DataFrame(
                [
                    {
                        "Dimension": d.name,
                        "Score %": f"{d.score_pct:.1f}%",
                        "Weight": f"{d.weight:.0f}%",
                        "Indicator": d.status_label,
                        "Count": d.count_label,
                        "Details": d.detail,
                    }
                    for d in rep.dimensions
                ]
            )
            st.dataframe(dim_df, width="stretch", hide_index=True)

            if st.button("📂  Open Full Meeting Details", type="secondary", key=f"eval_open_hist_{sel_mid}"):
                st.session_state["history_view_mode"] = "detail"
                navigate_to("Meeting History", selected_meeting_id=sel_mid)

    # Gold-Standard Precision / Recall / F1 Calculator & Methodology
    with st.container(border=True):
        render_section_header(
            "Gold-Standard Evaluation (Precision, Recall & F1-Score)",
            "Enter manually verified counts against a labeled transcript to compute exact accuracy metrics via modules/evaluation.py.",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            tp = int(st.number_input("True Positives (TP)", min_value=0, value=0, step=1, key="eval_tp"))
            st.latex(r"\text{Precision} = \frac{TP}{TP + FP}")
        with c2:
            fp = int(st.number_input("False Positives (FP)", min_value=0, value=0, step=1, key="eval_fp"))
            st.latex(r"\text{Recall} = \frac{TP}{TP + FN}")
        with c3:
            fn = int(st.number_input("False Negatives (FN)", min_value=0, value=0, step=1, key="eval_fn"))
            st.latex(r"F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}")

        if (tp + fp + fn) > 0:
            prf = compute_prf1(tp, fp, fn)
            m1, m2, m3 = st.columns(3)
            with m1:
                render_kpi_card("Precision", f"{prf.precision * 100:.1f}%", "🎯")
            with m2:
                render_kpi_card("Recall", f"{prf.recall * 100:.1f}%", "📡")
            with m3:
                render_kpi_card("F1-Score", f"{prf.f1_score * 100:.1f}%", "⚖️")
        else:
            st.caption("Enter non-zero TP / FP / FN counts above when comparing extraction output against a gold-standard transcript.")
