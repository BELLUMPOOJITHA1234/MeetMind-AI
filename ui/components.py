"""Reusable navy-and-white SaaS UI components for MeetMind AI."""

from html import escape
from typing import Any, Sequence

import streamlit as st


# Canonical page definitions shared between sidebar navigation and quick actions
NAV_PAGES: tuple[tuple[str, str, str], ...] = (
    ("Dashboard", "📊", "Dashboard"),
    ("Live Meeting", "🎙️", "Live Meeting"),
    ("Upload Meeting", "⬆️", "Upload Meeting"),
    ("Meeting Analysis", "🧠", "Meeting Analysis"),
    ("Meeting History", "🗂️", "Meeting History"),
    ("Action Items", "✅", "Action Items"),
    ("Evaluation", "📈", "Evaluation"),
    ("Backup & Recovery", "🗄️", "Backup & Recovery"),
)

PAGE_NAMES: tuple[str, ...] = tuple(page[0] for page in NAV_PAGES)


def navigate_to(page_name: str, selected_meeting_id: int | None = None) -> None:
    """Switch the active page safely via session state and rerun."""
    if page_name in PAGE_NAMES:
        st.session_state["current_page"] = page_name
        if selected_meeting_id is not None:
            st.session_state["selected_meeting_id"] = int(selected_meeting_id)
        st.rerun()


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render the signature navy gradient hero banner."""
    st.markdown(
        f"""
        <div class="mm-hero">
            <span class="mm-hero-badge">{escape(badge)}</span>
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, icon: str, subtitle: str = "") -> None:
    """Render a rounded white KPI metric card with a navy icon accent."""
    sub_html = f'<div class="mm-kpi-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="mm-kpi-card">
            <div class="mm-kpi-top">
                <span class="mm-kpi-label">{escape(label)}</span>
                <span class="mm-kpi-icon">{escape(icon)}</span>
            </div>
            <div class="mm-kpi-value">{escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a consistent section heading and optional helper caption."""
    st.markdown(f'<div class="mm-section-title">{escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="mm-section-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def render_empty_state(icon: str, title: str, description: str) -> None:
    """Render a clean empty-state placeholder card."""
    st.markdown(
        f"""
        <div class="mm-empty">
            <div class="mm-empty-icon">{escape(icon)}</div>
            <h4>{escape(title)}</h4>
            <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill_html(status: str | None) -> str:
    """Return an HTML status pill styled according to workflow status."""
    raw = (status or "unknown").strip().lower()
    label = raw.replace("_", " ").title()
    if raw in {"completed", "approved", "analyzed"}:
        css_class = "mm-pill mm-pill-success"
    elif raw in {"pending", "needs_review", "in_progress", "draft"}:
        css_class = "mm-pill mm-pill-warning"
    elif raw in {"rejected", "blocked"}:
        css_class = "mm-pill mm-pill-danger"
    else:
        css_class = "mm-pill mm-pill-navy"
    return f'<span class="{css_class}">{escape(label)}</span>'


def render_transcript_preview(segments: Sequence[Any]) -> None:
    """Render parsed transcript segments/sentences inside a scrollable SaaS viewer."""
    if not segments:
        render_empty_state(
            "📝",
            "No transcript segments to preview",
            "Upload a .txt file or paste meeting dialogue to see a structured speaker preview.",
        )
        return

    parts: list[str] = ['<div class="mm-transcript-box">']
    for seg in segments:
        if isinstance(seg, dict):
            speaker = seg.get("speaker_name") or seg.get("speaker")
            timestamp = seg.get("timestamp_label") or seg.get("timestamp")
            sentence_id = seg.get("sentence_id")
            line_no = seg.get("source_line_number") or seg.get("line_number")
            text = str(seg.get("cleaned_text") or seg.get("raw_text") or seg.get("text") or "")
        else:
            speaker = getattr(seg, "speaker", None)
            timestamp = getattr(seg, "timestamp", None)
            sentence_id = getattr(seg, "sentence_id", None)
            line_no = getattr(seg, "line_number", None)
            text = str(getattr(seg, "cleaned_text", None) or getattr(seg, "text", ""))

        meta_bits: list[str] = []
        if sentence_id:
            meta_bits.append(f'<span class="mm-pill mm-pill-navy">{escape(str(sentence_id))}</span>')
        if speaker:
            meta_bits.append(f'<span class="mm-speaker">{escape(str(speaker))}</span>')
        else:
            meta_bits.append('<span class="mm-timestamp">No speaker label</span>')
        if timestamp:
            meta_bits.append(f'<span class="mm-timestamp">{escape(str(timestamp))}</span>')
        if line_no:
            meta_bits.append(f'<span class="mm-timestamp">Line {escape(str(line_no))}</span>')

        meta_html = f'<div class="mm-utterance-meta">{"".join(meta_bits)}</div>'
        parts.append(
            f'<div class="mm-utterance">{meta_html}'
            f'<div class="mm-utterance-text">{escape(text)}</div></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_speaker_turns_preview(turns: Sequence[Any]) -> None:
    """Render speaker-by-speaker grouped conversation turns."""
    if not turns:
        render_empty_state(
            "💬",
            "No conversation turns found",
            "Upload or paste a meeting conversation to inspect speaker-by-speaker turns.",
        )
        return

    parts: list[str] = ['<div class="mm-transcript-box">']
    for turn in turns:
        speaker = getattr(turn, "speaker", None)
        timestamp = getattr(turn, "timestamp", None)
        turn_id = getattr(turn, "turn_id", None)
        start_line = getattr(turn, "start_line", None)
        end_line = getattr(turn, "end_line", None)
        text = str(getattr(turn, "cleaned_text", ""))
        sent_count = len(getattr(turn, "sentences", []) or [])

        line_label = (
            f"Lines {start_line}–{end_line}"
            if start_line and end_line and end_line != start_line
            else (f"Line {start_line}" if start_line else "")
        )
        meta_bits: list[str] = []
        if turn_id is not None:
            meta_bits.append(f'<span class="mm-pill mm-pill-navy">Turn {escape(str(turn_id))}</span>')
        if speaker:
            meta_bits.append(f'<span class="mm-speaker">{escape(str(speaker))}</span>')
        else:
            meta_bits.append('<span class="mm-timestamp">Unattributed</span>')
        if timestamp:
            meta_bits.append(f'<span class="mm-timestamp">{escape(str(timestamp))}</span>')
        if line_label:
            meta_bits.append(f'<span class="mm-timestamp">{escape(line_label)}</span>')
        meta_bits.append(f'<span class="mm-timestamp">{sent_count} sentence(s)</span>')

        parts.append(
            f'<div class="mm-utterance">'
            f'<div class="mm-utterance-meta">{"".join(meta_bits)}</div>'
            f'<div class="mm-utterance-text">{escape(text)}</div>'
            f'</div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
