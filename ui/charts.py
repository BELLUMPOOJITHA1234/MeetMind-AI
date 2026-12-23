"""Plotly visualization helpers styled in MeetMind AI's navy-and-white theme."""

from typing import Any, Mapping, Sequence

import plotly.graph_objects as go


NAVY_900 = "#0F172A"
NAVY_700 = "#1E3A8A"
BLUE_600 = "#1D4ED8"
BLUE_500 = "#2563EB"
BLUE_300 = "#93C5FD"
SLATE_500 = "#64748B"
GREEN_600 = "#16A34A"
AMBER_600 = "#D97706"
RED_600 = "#DC2626"
PURPLE_600 = "#7C3AED"
BORDER_COLOR = "#E2E8F0"


def _empty_figure(title_text: str, subtitle_text: str, height: int = 270) -> go.Figure:
    """Return a clean empty-state figure without fabricating placeholder data."""
    fig = go.Figure()
    fig.add_annotation(
        text=(
            f"{title_text}<br>"
            f"<span style='font-size:12px;color:{SLATE_500};'>{subtitle_text}</span>"
        ),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=NAVY_900, family="Inter, Segoe UI, sans-serif"),
        align="center",
    )
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _base_layout(height: int = 270, yaxis_title: str | None = None) -> dict[str, Any]:
    """Return shared navy-and-white Plotly layout styling."""
    return dict(
        height=height,
        margin=dict(l=16, r=16, t=18, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY_900, size=12),
        xaxis=dict(
            title=None,
            type="category",
            showgrid=False,
            linecolor=BORDER_COLOR,
            tickfont=dict(color=SLATE_500, size=11),
        ),
        yaxis=dict(
            title=yaxis_title,
            title_font=dict(color=SLATE_500, size=11),
            rangemode="tozero",
            gridcolor="#F1F5F9",
            zerolinecolor=BORDER_COLOR,
            tickfont=dict(color=SLATE_500, size=11),
        ),
        showlegend=False,
    )


def build_meeting_activity_chart(activity_rows: Sequence[dict[str, Any]]) -> go.Figure:
    """Build a crisp navy bar chart showing meetings saved/scheduled by date.

    When no meetings exist, returns a clean placeholder figure without fake data.
    """
    if not activity_rows:
        return _empty_figure(
            "No meeting activity yet",
            "Upload your first meeting transcript to populate this chart.",
            height=290,
        )

    dates = [str(row["activity_date"]) for row in activity_rows]
    counts = [int(row["meeting_count"]) for row in activity_rows]

    fig = go.Figure(
        data=[
            go.Bar(
                x=dates,
                y=counts,
                name="Meetings",
                marker=dict(
                    color=BLUE_600,
                    line=dict(color=NAVY_700, width=0.8),
                    cornerradius=6,
                ),
                hovertemplate="<b>%{x}</b><br>Meetings: %{y}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(height=290, yaxis_title="Meetings")
    layout["yaxis"]["dtick"] = 1
    layout["bargap"] = 0.38
    fig.update_layout(**layout)
    return fig


def build_action_status_chart(status_counts: Mapping[str, int]) -> go.Figure:
    """Build a donut chart showing real action items grouped by status."""
    labels = ["Pending", "In Progress", "Completed", "Blocked"]
    values = [int(status_counts.get(lbl, 0)) for lbl in labels]
    if sum(values) == 0:
        return _empty_figure("No action items yet", "Tasks will appear here after analysis or manual creation.")

    colors = [AMBER_600, BLUE_600, GREEN_600, RED_600]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+value",
                hovertemplate="<b>%{label}</b><br>Tasks: %{value} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=270,
        margin=dict(l=16, r=16, t=18, b=18),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY_900, size=12),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def build_action_priority_chart(priority_counts: Mapping[str, int]) -> go.Figure:
    """Build a bar chart showing real action items grouped by priority."""
    labels = ["Critical", "High", "Medium", "Low"]
    values = [int(priority_counts.get(lbl.lower(), 0)) for lbl in labels]
    if sum(values) == 0:
        return _empty_figure("No priority data yet", "Add or extract action items to view priority distribution.")

    colors = ["#991B1B", RED_600, BLUE_600, SLATE_500]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, cornerradius=6),
                hovertemplate="<b>%{x}</b><br>Tasks: %{y}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(height=270, yaxis_title="Tasks")
    layout["yaxis"]["dtick"] = 1
    layout["bargap"] = 0.42
    fig.update_layout(**layout)
    return fig


def build_weekly_completion_chart(weekly_rows: Sequence[dict[str, Any]]) -> go.Figure:
    """Build a line/bar chart tracking tasks completed per week from ``completed_at``."""
    if not weekly_rows or sum(int(r.get("completed_count") or 0) for r in weekly_rows) == 0:
        return _empty_figure(
            "No completed tasks recorded yet",
            "Mark action items Completed to build your real weekly completion trend.",
        )

    weeks = [str(r["week_label"]) for r in weekly_rows]
    counts = [int(r["completed_count"]) for r in weekly_rows]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=weeks,
                y=counts,
                mode="lines+markers",
                line=dict(color=GREEN_600, width=3),
                marker=dict(size=9, color=NAVY_900, line=dict(color=GREEN_600, width=2)),
                fill="tozeroy",
                fillcolor="rgba(22, 163, 74, 0.12)",
                hovertemplate="<b>Week of %{x}</b><br>Completed: %{y}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(height=270, yaxis_title="Completed Tasks")
    layout["yaxis"]["dtick"] = 1
    fig.update_layout(**layout)
    return fig


def build_overdue_vs_completed_chart(
    overdue_count: int,
    completed_count: int,
    on_track_count: int,
) -> go.Figure:
    """Build a comparison chart of overdue vs completed vs remaining active tasks."""
    total = overdue_count + completed_count + on_track_count
    if total == 0:
        return _empty_figure("No task progress yet", "Create or extract action items to compare overdue vs completed.")

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Overdue", "Completed", "Active (On Track)"],
                y=[int(overdue_count), int(completed_count), int(on_track_count)],
                marker=dict(color=[RED_600, GREEN_600, BLUE_500], cornerradius=6),
                hovertemplate="<b>%{x}</b><br>Tasks: %{y}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(height=270, yaxis_title="Tasks")
    layout["yaxis"]["dtick"] = 1
    layout["bargap"] = 0.45
    fig.update_layout(**layout)
    return fig


def build_evaluation_dimensions_chart(dimension_scores: Mapping[str, float]) -> go.Figure:
    """Build a horizontal bar chart showing real extraction quality % by dimension."""
    if not dimension_scores:
        return _empty_figure(
            "No analyzed meetings yet",
            "Run AI Analysis on a meeting to compute real extraction quality metrics.",
            height=320,
        )

    labels = list(dimension_scores.keys())
    values = [float(dimension_scores[k]) for k in labels]
    colors = [
        GREEN_600 if v >= 80 else (BLUE_600 if v >= 55 else (AMBER_600 if v > 0 else "#CBD5E1"))
        for v in values
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=colors, cornerradius=5),
                text=[f"{v:.0f}%" for v in values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Score: %{x:.1f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=320,
        margin=dict(l=16, r=42, t=16, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY_900, size=12),
        xaxis=dict(range=[0, 112], ticksuffix="%", gridcolor="#F1F5F9", linecolor=BORDER_COLOR),
        yaxis=dict(autorange="reversed", showgrid=False),
        showlegend=False,
    )
    return fig


def build_meeting_completeness_chart(reports: Sequence[Any]) -> go.Figure:
    """Build a bar chart comparing completeness scores across analyzed meetings."""
    analyzed = [r for r in reports if getattr(r, "analyzed", False)]
    if not analyzed:
        return _empty_figure(
            "No completed analyses to compare",
            "Completeness scores appear here once meetings are analyzed.",
            height=320,
        )

    labels = [f"#{r.meeting_id} {str(r.title)[:20]}" for r in analyzed]
    scores = [float(r.completeness_score) for r in analyzed]
    colors = [
        GREEN_600 if s >= 80 else (BLUE_600 if s >= 55 else AMBER_600)
        for s in scores
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=scores,
                marker=dict(color=colors, cornerradius=6),
                text=[f"{s:.0f}%" for s in scores],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Completeness: %{y:.1f}%<extra></extra>",
            )
        ]
    )
    layout = _base_layout(height=320, yaxis_title="Completeness %")
    layout["yaxis"]["range"] = [0, 112]
    layout["yaxis"]["ticksuffix"] = "%"
    layout["bargap"] = 0.36
    fig.update_layout(**layout)
    return fig
