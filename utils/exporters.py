"""Export helpers for MeetMind AI meeting analysis reports (PDF & CSV).

Pure-Python implementation with zero external PDF library dependency:
- ``generate_action_items_csv_bytes``: UTF-8-BOM CSV (opens cleanly in Excel).
- ``generate_analysis_pdf_bytes``: Valid multi-page PDF 1.4 report with navy
  header branding, wrapped typography, structured sections, and page numbers.
"""

import csv
import io
import textwrap
from typing import Any, Sequence

from modules.action_extractor import display_task_status
from modules.meeting_analyzer import compute_speaker_insights


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------

def generate_action_items_csv_bytes(action_items: Sequence[dict[str, Any]]) -> bytes:
    """Serialize action items (including original AI values & citations) to UTF-8 CSV bytes."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Action ID",
            "Meeting Title",
            "Task Description",
            "Owner",
            "Deadline",
            "Priority",
            "Status",
            "Approval Status",
            "Sentence IDs",
            "Source Lines",
            "Discussion Context",
            "User Edited",
            "AI Original Task",
            "AI Original Owner",
            "AI Original Deadline",
            "AI Original Priority",
        ]
    )

    for item in action_items:
        sent_ids = item.get("sentence_ids") or []
        src_lines = item.get("source_lines") or []
        writer.writerow(
            [
                item.get("action_code") or f"AI-{item.get('id', '')}",
                item.get("meeting_title") or "",
                item.get("task_description") or "",
                item.get("owner_name") or "Unassigned",
                item.get("deadline") or "Not specified",
                str(item.get("priority") or "medium").title(),
                display_task_status(item.get("completion_status")),
                str(item.get("approval_status") or "pending").replace("_", " ").title(),
                ", ".join(str(s) for s in sent_ids),
                ", ".join(str(n) for n in src_lines),
                item.get("discussion_context") or "",
                "Yes" if item.get("is_user_edited") else "No",
                item.get("ai_original_task") or "",
                item.get("ai_original_owner") or "",
                item.get("ai_original_deadline") or "",
                str(item.get("ai_original_priority") or "").title() if item.get("ai_original_priority") else "",
            ]
        )

    return buffer.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# Pure-Python PDF 1.4 Report Generator
# ---------------------------------------------------------------------------

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
}


def _pdf_sanitize(text: Any) -> str:
    """Sanitize text to Helvetica WinAnsi/Latin-1 safe PDF string literals."""
    s = str(text or "")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        s = s.replace(src, dst)
    s = s.encode("latin-1", errors="replace").decode("latin-1")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _SimplePDFBuilder:
    """Lightweight US Letter PDF 1.4 builder using Helvetica / Helvetica-Bold."""

    PAGE_WIDTH = 612
    PAGE_HEIGHT = 792
    MARGIN_LEFT = 46
    MARGIN_RIGHT = 46
    MARGIN_BOTTOM = 52
    CONTENT_WIDTH = 612 - 92

    def __init__(self, title: str, subtitle: str) -> None:
        self.title = title
        self.subtitle = subtitle
        self.pages: list[list[str]] = []
        self.y = 0.0
        self._start_page(first_page=True)

    def _start_page(self, first_page: bool = False) -> None:
        cmds: list[str] = []
        if first_page:
            # Navy header banner
            cmds.append("0.059 0.090 0.165 rg")  # #0F172A
            cmds.append(f"0 {self.PAGE_HEIGHT - 86} {self.PAGE_WIDTH} 86 re f")
            cmds.append("1 1 1 rg")
            cmds.append(f"BT /F2 17 Tf {self.MARGIN_LEFT} {self.PAGE_HEIGHT - 38} Td ({_pdf_sanitize(self.title)}) Tj ET")
            cmds.append("0.859 0.918 0.996 rg")  # #DBEAFE
            cmds.append(f"BT /F1 9.5 Tf {self.MARGIN_LEFT} {self.PAGE_HEIGHT - 58} Td ({_pdf_sanitize(self.subtitle)}) Tj ET")
            cmds.append("0.059 0.090 0.165 rg")
            self.y = self.PAGE_HEIGHT - 112
        else:
            # Subtle navy top bar on continuation pages
            cmds.append("0.118 0.227 0.541 rg")  # #1E3A8A
            cmds.append(f"0 {self.PAGE_HEIGHT - 28} {self.PAGE_WIDTH} 28 re f")
            cmds.append("1 1 1 rg")
            cmds.append(f"BT /F2 9 Tf {self.MARGIN_LEFT} {self.PAGE_HEIGHT - 18} Td ({_pdf_sanitize(self.title)}) Tj ET")
            cmds.append("0.059 0.090 0.165 rg")
            self.y = self.PAGE_HEIGHT - 56
        self.pages.append(cmds)

    def _ensure_space(self, height: float) -> None:
        if self.y - height < self.MARGIN_BOTTOM:
            self._start_page(first_page=False)

    def add_section_header(self, label: str) -> None:
        self._ensure_space(34)
        self.y -= 8
        cmds = self.pages[-1]
        cmds.append("0.114 0.306 0.847 rg")  # #1D4ED8
        cmds.append(f"BT /F2 12 Tf {self.MARGIN_LEFT} {self.y:.1f} Td ({_pdf_sanitize(label)}) Tj ET")
        self.y -= 6
        cmds.append("0.886 0.910 0.941 RG")  # #E2E8F0
        cmds.append("0.8 w")
        cmds.append(f"{self.MARGIN_LEFT} {self.y:.1f} m {self.PAGE_WIDTH - self.MARGIN_RIGHT} {self.y:.1f} l S")
        cmds.append("0.059 0.090 0.165 rg")
        self.y -= 14

    def add_text(self, text: str, font: str = "F1", size: float = 9.5, indent: float = 0, color: tuple[float, float, float] = (0.059, 0.090, 0.165), leading: float = 13.0) -> None:
        usable_width = self.CONTENT_WIDTH - indent
        # Conservative average glyph width for Helvetica ~0.50 * font size
        max_chars = max(25, int(usable_width / (size * 0.51)))
        wrapped_lines: list[str] = []
        for raw_line in str(text or "").splitlines() or [""]:
            chunks = textwrap.wrap(raw_line, width=max_chars) or [""]
            wrapped_lines.extend(chunks)

        r, g, b = color
        for line in wrapped_lines:
            self._ensure_space(leading + 2)
            cmds = self.pages[-1]
            cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")
            cmds.append(
                f"BT /{font} {size} Tf {self.MARGIN_LEFT + indent:.1f} {self.y:.1f} Td ({_pdf_sanitize(line)}) Tj ET"
            )
            self.y -= leading

    def add_spacer(self, pts: float = 6.0) -> None:
        self.y -= pts

    def build_bytes(self) -> bytes:
        total_pages = len(self.pages)
        # Stamp footers with page numbers
        for idx, cmds in enumerate(self.pages, start=1):
            footer = f"MeetMind AI Analysis Report  |  Page {idx} of {total_pages}"
            cmds.append("0.392 0.455 0.545 rg")
            cmds.append(f"BT /F1 8 Tf {self.MARGIN_LEFT} 24 Td ({_pdf_sanitize(footer)}) Tj ET")

        objects: list[bytes] = []

        def _add_obj(data: bytes) -> int:
            objects.append(data)
            return len(objects)

        catalog_id = _add_obj(b"")  # placeholder
        pages_id = _add_obj(b"")    # placeholder
        font_reg_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        font_bold_id = _add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        page_ids: list[int] = []
        for cmds in self.pages:
            stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")
            content_id = _add_obj(
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"endstream"
            )
            page_id = _add_obj(
                (
                    f"<< /Type /Page /Parent {pages_id} 0 R "
                    f"/MediaBox [0 0 {self.PAGE_WIDTH} {self.PAGE_HEIGHT}] "
                    f"/Resources << /Font << /F1 {font_reg_id} 0 R /F2 {font_bold_id} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_ids.append(page_id)

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
        objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, obj_data in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj_data)
            out.extend(b"\nendobj\n")

        xref_start = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_start}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)


def generate_analysis_pdf_bytes(bundle: dict[str, Any]) -> bytes:
    """Generate a formatted PDF 1.4 meeting analysis report from a DB analysis bundle."""
    meeting = bundle.get("meeting") or {}
    analysis = bundle.get("analysis") or {}
    discussion_points = bundle.get("discussion_points") or []
    decisions = bundle.get("decisions") or []
    action_items = bundle.get("action_items") or []
    unresolved_points = bundle.get("unresolved_points") or []
    risks = bundle.get("risks_dependencies") or []

    title = str(meeting.get("title") or "Meeting Analysis Report")
    date_str = str(meeting.get("meeting_date") or "Unspecified date")
    provider_str = f"{analysis.get('provider_name') or '—'} / {analysis.get('model_name') or '—'}"
    subtitle = f"Date: {date_str}  |  Status: {str(meeting.get('status') or 'analyzed').title()}  |  Model: {provider_str}"

    pdf = _SimplePDFBuilder(title=title, subtitle=subtitle)

    # 1. Executive Summary
    pdf.add_section_header("1. Executive Summary")
    if analysis.get("meeting_purpose"):
        pdf.add_text(f"Purpose: {analysis['meeting_purpose']}", font="F2", size=9.5)
        pdf.add_spacer(3)
    pdf.add_text(analysis.get("executive_summary") or meeting.get("summary") or "No summary recorded.")
    topics = analysis.get("main_topics") or []
    if topics:
        pdf.add_spacer(4)
        pdf.add_text("Main Topics: " + ", ".join(str(t) for t in topics), size=9, color=(0.278, 0.333, 0.412))
    outcomes = analysis.get("key_outcomes") or []
    if outcomes:
        pdf.add_spacer(4)
        pdf.add_text("Key Outcomes:", font="F2", size=9.5)
        for out_item in outcomes:
            pdf.add_text(f"- {out_item}", indent=10, size=9.2)

    # 2. Key Discussion Points
    pdf.add_section_header(f"2. Key Discussion Points ({len(discussion_points)})")
    if not discussion_points:
        pdf.add_text("No discussion points recorded.", color=(0.392, 0.455, 0.545))
    for dp in discussion_points:
        cite = ", ".join(dp.get("sentence_ids") or [])
        meta = f"[{dp.get('category', 'General')}] {dp.get('topic', '')}"
        if dp.get("speaker_name"):
            meta += f"  ({dp['speaker_name']})"
        if cite:
            meta += f"  [Refs: {cite}]"
        pdf.add_text(meta, font="F2", size=9.3)
        pdf.add_text(dp.get("summary") or "", indent=10, size=9.0)
        pdf.add_spacer(3)

    # 3. Decisions Made
    pdf.add_section_header(f"3. Decisions Made ({len(decisions)})")
    if not decisions:
        pdf.add_text("No decisions recorded.", color=(0.392, 0.455, 0.545))
    for dec in decisions:
        code = dec.get("decision_code") or f"D-{dec.get('id', '')}"
        conf = str(dec.get("confirmation_status") or "confirmed").title()
        cite = ", ".join(dec.get("sentence_ids") or [])
        header = f"{code} [{conf}] - {dec.get('decided_by') or 'Speaker unspecified'}"
        if cite:
            header += f"  [Refs: {cite}]"
        pdf.add_text(header, font="F2", size=9.3)
        pdf.add_text(dec.get("decision_text") or "", indent=10, size=9.1)
        pdf.add_spacer(3)

    # 4. Action Items
    pdf.add_section_header(f"4. Action Items ({len(action_items)})")
    if not action_items:
        pdf.add_text("No action items extracted.", color=(0.392, 0.455, 0.545))
    for item in action_items:
        code = item.get("action_code") or f"AI-{item.get('id', '')}"
        owner = item.get("owner_name") or "Unassigned"
        deadline = item.get("deadline") or "Not specified"
        priority = str(item.get("priority") or "medium").title()
        status = display_task_status(item.get("completion_status"))
        cite = ", ".join(item.get("sentence_ids") or [])
        edited_tag = " [User Edited]" if item.get("is_user_edited") else ""
        pdf.add_text(
            f"{code}: {item.get('task_description') or ''}{edited_tag}",
            font="F2",
            size=9.2,
        )
        meta = f"Owner: {owner}  |  Deadline: {deadline}  |  Priority: {priority}  |  Status: {status}"
        if cite:
            meta += f"  |  Refs: {cite}"
        pdf.add_text(meta, indent=10, size=8.6, color=(0.278, 0.333, 0.412))
        pdf.add_spacer(3)

    # 5. Unresolved Questions & Postponed Decisions
    pdf.add_section_header(f"5. Unresolved Discussion Points ({len(unresolved_points)})")
    if not unresolved_points:
        pdf.add_text("No unresolved points recorded.", color=(0.392, 0.455, 0.545))
    for u in unresolved_points:
        issue = str(u.get("issue_type") or "needs_followup").replace("_", " ").title()
        cite = ", ".join(u.get("sentence_ids") or [])
        header = f"[{issue}] {u.get('speaker_name') or 'Speaker unspecified'}"
        if cite:
            header += f"  [Refs: {cite}]"
        pdf.add_text(header, font="F2", size=9.2)
        pdf.add_text(u.get("description") or "", indent=10, size=9.0)
        if u.get("reason_unresolved"):
            pdf.add_text(f"Reason: {u['reason_unresolved']}", indent=10, size=8.6, color=(0.392, 0.455, 0.545))
        pdf.add_spacer(3)

    # 6. Risks & Dependencies
    pdf.add_section_header(f"6. Risks and Dependencies ({len(risks)})")
    if not risks:
        pdf.add_text("No risks or dependencies recorded.", color=(0.392, 0.455, 0.545))
    for r in risks:
        kind = str(r.get("item_type") or "risk").title()
        impact = str(r.get("impact_level") or "medium").title()
        cite = ", ".join(r.get("sentence_ids") or [])
        header = f"[{kind} | Impact: {impact}]"
        related = r.get("related_action_ids") or []
        if related:
            header += f"  Related: {', '.join(related)}"
        if cite:
            header += f"  [Refs: {cite}]"
        pdf.add_text(header, font="F2", size=9.2)
        pdf.add_text(r.get("description") or "", indent=10, size=9.0)
        pdf.add_spacer(3)

    # 7. Speaker Insights (strictly factual)
    speaker_insights = compute_speaker_insights(
        sentences=bundle.get("sentences") or [],
        discussion_points=discussion_points,
        decisions=decisions,
        action_items=action_items,
    )
    pdf.add_section_header(f"7. Speaker Insights ({len(speaker_insights)})")
    if not speaker_insights:
        pdf.add_text("No speaker-attributed lines recorded.", color=(0.392, 0.455, 0.545))
    for sp in speaker_insights:
        pdf.add_text(
            f"{sp['speaker']}  |  Sentences: {sp['sentence_count']}  |  {sp['line_range']}  |  "
            f"Decisions: {len(sp['decisions_communicated'])}  |  Tasks Assigned: {len(sp['tasks_assigned'])}",
            font="F2",
            size=9.1,
        )
        if sp["discussion_topics"]:
            pdf.add_text("Topics: " + ", ".join(sp["discussion_topics"]), indent=10, size=8.6, color=(0.278, 0.333, 0.412))
        for t in sp["tasks_assigned"]:
            pdf.add_text(f"- Task {t['code']} ({display_task_status(t['status'])}, Due: {t['deadline']}): {t['task']}", indent=10, size=8.6)
        pdf.add_spacer(3)

    return pdf.build_bytes()
