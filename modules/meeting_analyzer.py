"""AI-powered meeting conversation analyzer with strict evidence validation (Phase 4).

Accepts Phase 3 speaker-attributed, sentence-indexed transcripts (``S001``, ``S002``, ...)
and produces a grounded, validated ``MeetingAnalysisResult`` covering:
A. Meeting Summary (purpose, executive overview, main topics, outcomes)
B. Key Discussion Points (categorized, speaker-attributed)
C. Decision Extraction (confirmed vs suggested, speaker, sentence IDs)
D. Action Item Extraction (unique IDs, owner/null, deadline/null, priority, pending status)
E. Unresolved Discussion Points (questions, postponed decisions, follow-ups)
F. Risks and Dependencies (risks, dependencies, blockers)

Strict traceability:
- Never invents speakers, owners, deadlines, or unsupported risks.
- Strips hallucinated sentence IDs not present in the Phase 3 transcript.
- Automatically maps valid sentence IDs back to original source line numbers and excerpts.
- Never silently generates fake AI output when the provider fails.
"""

from dataclasses import dataclass, field
import hashlib
import logging
from typing import Any, Sequence

from modules.action_extractor import (
    ExtractedActionItem,
    normalize_deadline,
    normalize_owner,
    normalize_priority,
)
from modules.ai_provider import (
    AIProvider,
    AIResponseValidationError,
    get_ai_provider,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Structured Phase 4 data models
# ---------------------------------------------------------------------------

@dataclass
class DiscussionPoint:
    """Categorized discussion topic extracted from the meeting transcript."""

    category: str
    topic: str
    summary: str
    speaker_name: str | None = None
    sentence_ids: list[str] = field(default_factory=list)
    source_lines: list[int] = field(default_factory=list)


@dataclass
class ExtractedDecision:
    """Decision or suggested proposal referencing source transcript sentences."""

    decision_code: str
    decision_text: str
    decided_by: str | None = None
    confirmation_status: str = "confirmed"  # 'confirmed' or 'suggested'
    context_snippet: str | None = None
    sentence_ids: list[str] = field(default_factory=list)
    source_lines: list[int] = field(default_factory=list)


@dataclass
class UnresolvedPoint:
    """Unanswered question, postponed decision, or topic needing further discussion."""

    issue_type: str  # 'unanswered_question' | 'postponed_decision' | 'needs_followup'
    description: str
    reason_unresolved: str
    speaker_name: str | None = None
    sentence_ids: list[str] = field(default_factory=list)
    source_lines: list[int] = field(default_factory=list)


@dataclass
class RiskDependencyItem:
    """Risk, dependency, or blocker explicitly supported by transcript evidence."""

    item_type: str  # 'risk' | 'dependency' | 'blocker'
    description: str
    impact_level: str = "medium"  # 'low' | 'medium' | 'high'
    related_action_ids: list[str] = field(default_factory=list)
    speaker_name: str | None = None
    sentence_ids: list[str] = field(default_factory=list)
    source_lines: list[int] = field(default_factory=list)


@dataclass
class MeetingAnalysisResult:
    """Complete structured output container for Phase 4 meeting analysis."""

    summary: str | None = None
    meeting_purpose: str | None = None
    main_topics: list[str] = field(default_factory=list)
    key_outcomes: list[str] = field(default_factory=list)
    discussion_points: list[DiscussionPoint] = field(default_factory=list)
    decisions: list[ExtractedDecision] = field(default_factory=list)
    action_items: list[ExtractedActionItem] = field(default_factory=list)
    unresolved_points: list[UnresolvedPoint] = field(default_factory=list)
    risks_and_dependencies: list[RiskDependencyItem] = field(default_factory=list)
    key_topics: list[str] = field(default_factory=list)  # Phase 1 compatibility alias
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Prompt engineering
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are MeetMind AI, a rigorous, evidence-grounded meeting transcript analyzer.

Analyze the provided speaker-attributed meeting transcript where every sentence has a unique ID (such as S001, S002) and original line number.

Return ONLY a valid JSON object matching this exact schema:
{
  "meeting_summary": {
    "purpose": "Concise 1-2 sentence statement of why the meeting took place.",
    "executive_summary": "Clear overview of the meeting conversation and outcomes.",
    "main_topics": ["Topic 1", "Topic 2"],
    "key_outcomes": ["Outcome 1", "Outcome 2"]
  },
  "discussion_points": [
    {
      "category": "Short category name (e.g., Scope, Architecture, Schedule, QA)",
      "topic": "Short topic heading",
      "summary": "Accurate summary preserving original meaning",
      "speaker": "Speaker name or null if unattributed",
      "sentence_ids": ["S001", "S002"]
    }
  ],
  "decisions": [
    {
      "decision_text": "Clear description of the decision or suggestion",
      "decided_by": "Speaker who confirmed or proposed it, or null if unknown",
      "confirmation_status": "confirmed or suggested",
      "sentence_ids": ["S005"]
    }
  ],
  "action_items": [
    {
      "task_description": "Clear actionable task description",
      "owner": "Exact responsible person name or null if NOT stated",
      "deadline": "Explicit deadline as stated in transcript or null if NOT explicitly stated",
      "priority": "High or Medium or Low",
      "discussion_context": "Brief grounded context explaining the task",
      "sentence_ids": ["S010"]
    }
  ],
  "unresolved_points": [
    {
      "issue_type": "unanswered_question or postponed_decision or needs_followup",
      "description": "The unresolved question, postponed decision, or follow-up item",
      "reason_unresolved": "Why it remains unresolved based on the transcript",
      "speaker": "Speaker name or null",
      "sentence_ids": ["S007"]
    }
  ],
  "risks_and_dependencies": [
    {
      "item_type": "risk or dependency or blocker",
      "description": "Grounded risk, dependency, or blocker mentioned in the transcript",
      "impact_level": "Low or Medium or High",
      "related_action_ids": ["AI-001"],
      "speaker": "Speaker name or null",
      "sentence_ids": ["S014"]
    }
  ]
}

STRICT GROUNDING RULES:
1. NEVER invent speakers, owners, deadlines, decisions, or risks not explicitly supported by the transcript.
2. If an action item's owner is not clearly assigned in the transcript, return null for "owner".
3. If an action item's deadline is not explicitly stated, return null for "deadline".
4. Distinguish explicitly confirmed decisions ("confirmed") from mere proposals or ideas ("suggested").
5. Only cite sentence_ids that appear verbatim in the input transcript (e.g., "S001", "S002").
6. Do NOT mark any action items completed; all newly extracted action items start as pending.
7. If a section genuinely has no items supported by the transcript, return an empty array [].
"""


# ---------------------------------------------------------------------------
# Transcript formatting & hashing helpers
# ---------------------------------------------------------------------------

def _extract_sentence_fields(row: Any, fallback_index: int) -> dict[str, Any]:
    """Normalize either a ``ProcessedSentence`` object or a SQLite row dict."""
    if isinstance(row, dict):
        sid = row.get("sentence_id") or f"S{fallback_index:03d}"
        speaker = row.get("speaker_name") or row.get("speaker")
        timestamp = row.get("timestamp_label") or row.get("timestamp")
        line_no = int(row.get("source_line_number") or row.get("line_number") or row.get("line_order") or fallback_index)
        text = str(row.get("cleaned_text") or row.get("original_text") or row.get("raw_text") or "").strip()
        original = str(row.get("original_text") or row.get("raw_text") or text).strip()
    else:
        sid = getattr(row, "sentence_id", None) or f"S{fallback_index:03d}"
        speaker = getattr(row, "speaker", None)
        timestamp = getattr(row, "timestamp", None)
        line_no = int(getattr(row, "line_number", None) or getattr(row, "line_order", None) or fallback_index)
        text = str(getattr(row, "cleaned_text", None) or getattr(row, "text", "") or "").strip()
        original = str(getattr(row, "original_text", None) or text).strip()

    return {
        "sentence_id": str(sid),
        "speaker": str(speaker).strip() if speaker else None,
        "timestamp": str(timestamp).strip() if timestamp else None,
        "line_number": line_no,
        "text": text,
        "original_text": original,
    }


def compute_transcript_hash(sentences: Sequence[Any]) -> str:
    """Compute a stable SHA-256 hash over ordered transcript sentences."""
    digest = hashlib.sha256()
    for idx, row in enumerate(sentences, start=1):
        info = _extract_sentence_fields(row, idx)
        digest.update(
            f"{info['sentence_id']}|{info['line_number']}|{info['speaker'] or ''}|{info['original_text']}\n".encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def format_sentences_for_prompt(sentences: Sequence[Any]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Build the grounded prompt transcript string and sentence lookup dictionary."""
    lines: list[str] = []
    lookup: dict[str, dict[str, Any]] = {}

    for idx, row in enumerate(sentences, start=1):
        info = _extract_sentence_fields(row, idx)
        if not info["text"]:
            continue
        lookup[info["sentence_id"]] = info
        speaker_label = info["speaker"] if info["speaker"] else "Unattributed"
        ts_part = f" [{info['timestamp']}]" if info["timestamp"] else ""
        lines.append(
            f"[{info['sentence_id']}] (Line {info['line_number']}) {speaker_label}{ts_part}: {info['text']}"
        )

    return "\n".join(lines), lookup


def _filter_and_resolve_citations(
    raw_ids: Any,
    lookup: dict[str, dict[str, Any]],
) -> tuple[list[str], list[int], str | None]:
    """Keep only genuine transcript sentence IDs and derive source line numbers & excerpt."""
    if not isinstance(raw_ids, list):
        return [], [], None

    valid_ids: list[str] = []
    seen: set[str] = set()
    line_set: set[int] = set()
    excerpts: list[str] = []

    for candidate in raw_ids:
        sid = str(candidate).strip().upper()
        if sid in lookup and sid not in seen:
            seen.add(sid)
            valid_ids.append(sid)
            info = lookup[sid]
            line_set.add(int(info["line_number"]))
            excerpts.append(f"[{sid}] {info['original_text']}")

    source_excerpt = " ".join(excerpts) if excerpts else None
    return valid_ids, sorted(line_set), source_excerpt


def _clean_str_list(raw_value: Any) -> list[str]:
    """Convert an AI list field to clean non-empty strings."""
    if not isinstance(raw_value, list):
        return []
    return [str(item).strip() for item in raw_value if str(item).strip()]


def _normalize_speaker_attr(raw_speaker: Any) -> str | None:
    """Ensure missing/unattributed speaker markers normalize cleanly to ``None``."""
    return normalize_owner(raw_speaker) if str(raw_speaker or "").strip().lower() != "unattributed" else None


# ---------------------------------------------------------------------------
# Strict output validation & normalization
# ---------------------------------------------------------------------------

def validate_and_normalize_analysis(
    payload: dict[str, Any],
    sentence_lookup: dict[str, dict[str, Any]],
    provider_name: str = "",
    model_name: str = "",
) -> MeetingAnalysisResult:
    """Validate structured AI JSON output and bind every citation to real sentences."""
    if not isinstance(payload, dict):
        raise AIResponseValidationError("Analysis output must be a JSON object.")

    summary_block = payload.get("meeting_summary")
    if not isinstance(summary_block, dict):
        raise AIResponseValidationError("AI output is missing required 'meeting_summary' object.")

    executive_summary = str(summary_block.get("executive_summary") or "").strip()
    if not executive_summary:
        raise AIResponseValidationError("AI output is missing 'meeting_summary.executive_summary'.")

    meeting_purpose = str(summary_block.get("purpose") or "").strip() or None
    main_topics = _clean_str_list(summary_block.get("main_topics"))
    key_outcomes = _clean_str_list(summary_block.get("key_outcomes"))

    # Discussion points
    discussion_points: list[DiscussionPoint] = []
    raw_points = payload.get("discussion_points") or []
    if not isinstance(raw_points, list):
        raise AIResponseValidationError("'discussion_points' must be a JSON array.")
    for item in raw_points:
        if not isinstance(item, dict):
            continue
        summary_text = str(item.get("summary") or item.get("topic") or "").strip()
        if not summary_text:
            continue
        sids, lines, _ = _filter_and_resolve_citations(item.get("sentence_ids"), sentence_lookup)
        discussion_points.append(
            DiscussionPoint(
                category=str(item.get("category") or "General").strip() or "General",
                topic=str(item.get("topic") or summary_text[:60]).strip(),
                summary=summary_text,
                speaker_name=_normalize_speaker_attr(item.get("speaker")),
                sentence_ids=sids,
                source_lines=lines,
            )
        )

    # Decisions
    decisions: list[ExtractedDecision] = []
    raw_decisions = payload.get("decisions") or []
    if not isinstance(raw_decisions, list):
        raise AIResponseValidationError("'decisions' must be a JSON array.")
    for idx, item in enumerate(raw_decisions, start=1):
        if not isinstance(item, dict):
            continue
        dec_text = str(item.get("decision_text") or "").strip()
        if not dec_text:
            continue
        raw_conf = str(item.get("confirmation_status") or "confirmed").strip().lower()
        conf_status = "suggested" if raw_conf in {"suggested", "suggestion", "proposed", "proposal"} else "confirmed"
        sids, lines, excerpt = _filter_and_resolve_citations(item.get("sentence_ids"), sentence_lookup)
        decisions.append(
            ExtractedDecision(
                decision_code=f"D-{len(decisions) + 1:03d}",
                decision_text=dec_text,
                decided_by=_normalize_speaker_attr(item.get("decided_by")),
                confirmation_status=conf_status,
                context_snippet=excerpt,
                sentence_ids=sids,
                source_lines=lines,
            )
        )

    # Action items (ALWAYS start as pending / 'open', never auto-completed)
    action_items: list[ExtractedActionItem] = []
    raw_actions = payload.get("action_items") or []
    if not isinstance(raw_actions, list):
        raise AIResponseValidationError("'action_items' must be a JSON array.")
    for item in raw_actions:
        if not isinstance(item, dict):
            continue
        task_text = str(item.get("task_description") or "").strip()
        if not task_text:
            continue
        sids, lines, excerpt = _filter_and_resolve_citations(item.get("sentence_ids"), sentence_lookup)
        action_code = f"AI-{len(action_items) + 1:03d}"
        action_items.append(
            ExtractedActionItem(
                action_code=action_code,
                task_description=task_text,
                owner_name=normalize_owner(item.get("owner")),
                deadline=normalize_deadline(item.get("deadline")),
                priority=normalize_priority(item.get("priority")),
                completion_status="open",  # Never automatically mark tasks completed
                approval_status="pending",
                discussion_context=str(item.get("discussion_context") or "").strip() or None,
                sentence_ids=sids,
                source_lines=lines,
                source_excerpt=excerpt,
            )
        )

    # Unresolved points
    unresolved_points: list[UnresolvedPoint] = []
    raw_unresolved = payload.get("unresolved_points") or []
    if not isinstance(raw_unresolved, list):
        raise AIResponseValidationError("'unresolved_points' must be a JSON array.")
    valid_issue_types = {"unanswered_question", "postponed_decision", "needs_followup"}
    for item in raw_unresolved:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if not desc:
            continue
        issue_type = str(item.get("issue_type") or "needs_followup").strip().lower()
        if issue_type not in valid_issue_types:
            issue_type = "needs_followup"
        sids, lines, _ = _filter_and_resolve_citations(item.get("sentence_ids"), sentence_lookup)
        unresolved_points.append(
            UnresolvedPoint(
                issue_type=issue_type,
                description=desc,
                reason_unresolved=str(item.get("reason_unresolved") or "Not resolved during this meeting.").strip(),
                speaker_name=_normalize_speaker_attr(item.get("speaker")),
                sentence_ids=sids,
                source_lines=lines,
            )
        )

    # Risks & dependencies
    risks_dependencies: list[RiskDependencyItem] = []
    raw_risks = payload.get("risks_and_dependencies") or []
    if not isinstance(raw_risks, list):
        raise AIResponseValidationError("'risks_and_dependencies' must be a JSON array.")
    valid_risk_types = {"risk", "dependency", "blocker"}
    valid_action_codes = {item.action_code for item in action_items if item.action_code}
    for item in raw_risks:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if not desc:
            continue
        item_type = str(item.get("item_type") or "risk").strip().lower()
        if item_type not in valid_risk_types:
            item_type = "risk"
        related_raw = _clean_str_list(item.get("related_action_ids"))
        related_valid = [code for code in related_raw if code in valid_action_codes]
        sids, lines, _ = _filter_and_resolve_citations(item.get("sentence_ids"), sentence_lookup)
        risks_dependencies.append(
            RiskDependencyItem(
                item_type=item_type,
                description=desc,
                impact_level=normalize_priority(item.get("impact_level")),
                related_action_ids=related_valid,
                speaker_name=_normalize_speaker_attr(item.get("speaker")),
                sentence_ids=sids,
                source_lines=lines,
            )
        )

    return MeetingAnalysisResult(
        summary=executive_summary,
        meeting_purpose=meeting_purpose,
        main_topics=main_topics,
        key_outcomes=key_outcomes,
        discussion_points=discussion_points,
        decisions=decisions,
        action_items=action_items,
        unresolved_points=unresolved_points,
        risks_and_dependencies=risks_dependencies,
        key_topics=list(main_topics),
        metadata={
            "provider": provider_name,
            "model": model_name,
            "sentence_count": len(sentence_lookup),
        },
        raw_response=payload,
    )


# ---------------------------------------------------------------------------
# Analyzer coordinator
# ---------------------------------------------------------------------------

class MeetingAnalyzer:
    """Coordinator for Phase 4 AI-powered transcript analysis."""

    def __init__(
        self,
        model_name: str | None = None,
        provider: AIProvider | None = None,
    ) -> None:
        self.model_name = model_name
        self._provider = provider

    def analyze_sentences(
        self,
        sentences: Sequence[Any],
        meeting_title: str | None = None,
        meeting_date: str | None = None,
    ) -> MeetingAnalysisResult:
        """Analyze Phase 3 sentence-indexed transcript rows with strict validation."""
        if not sentences:
            raise ValueError("Cannot analyze an empty transcript with zero sentences.")

        prompt_transcript, sentence_lookup = format_sentences_for_prompt(sentences)
        if not sentence_lookup:
            raise ValueError("No non-empty transcript sentences available for analysis.")

        provider = self._provider or get_ai_provider(model_name=self.model_name)

        header_parts: list[str] = []
        if meeting_title:
            header_parts.append(f"Meeting Title: {meeting_title}")
        if meeting_date:
            header_parts.append(f"Meeting Date: {meeting_date}")
        header = "\n".join(header_parts)

        user_prompt = (
            f"{header}\n\n" if header else ""
        ) + (
            "Analyze the following indexed meeting transcript strictly following the JSON schema "
            "and grounding rules:\n\n"
            f"{prompt_transcript}"
        )

        payload = provider.generate_json(SYSTEM_PROMPT, user_prompt)
        result = validate_and_normalize_analysis(
            payload=payload,
            sentence_lookup=sentence_lookup,
            provider_name=provider.provider_name,
            model_name=provider.model_name,
        )
        logger.info(
            "Completed analysis via %s/%s: %d points, %d decisions, %d actions, %d unresolved, %d risks",
            provider.provider_name,
            provider.model_name,
            len(result.discussion_points),
            len(result.decisions),
            len(result.action_items),
            len(result.unresolved_points),
            len(result.risks_and_dependencies),
        )
        return result

    def analyze(self, transcript_text: str) -> MeetingAnalysisResult:
        """Analyze a raw transcript string by first running Phase 3 processing."""
        if not isinstance(transcript_text, str):
            raise TypeError("transcript_text must be a string.")
        if not transcript_text.strip():
            raise ValueError("Cannot analyze an empty transcript.")

        from modules.transcript_processor import process_transcript

        processed = process_transcript(transcript_text)
        return self.analyze_sentences(processed.sentences)


# ---------------------------------------------------------------------------
# Deterministic, strictly factual Speaker Insights (no personal judgments)
# ---------------------------------------------------------------------------

def compute_speaker_insights(
    sentences: Sequence[dict[str, Any]],
    discussion_points: Sequence[dict[str, Any]] | None = None,
    decisions: Sequence[dict[str, Any]] | None = None,
    action_items: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate purely factual per-speaker contributions, decisions, and tasks.

    Never invents speakers or infers personal characteristics.
    Matches speaker names case-insensitively while preserving canonical casing.
    """
    discussion_points = discussion_points or []
    decisions = decisions or []
    action_items = action_items or []

    canonical_names: dict[str, str] = {}
    records: dict[str, dict[str, Any]] = {}

    def _ensure_speaker(raw_name: Any) -> dict[str, Any] | None:
        if not raw_name:
            return None
        name = str(raw_name).strip()
        if not name or name.lower() in {"unattributed", "unassigned", "unknown", "none", "null"}:
            return None
        key = name.lower()
        if key not in records:
            canonical_names[key] = name
            records[key] = {
                "speaker": name,
                "sentence_count": 0,
                "turns": set(),
                "lines": [],
                "discussion_topics": [],
                "decisions_communicated": [],
                "tasks_assigned": [],
            }
        return records[key]

    for row in sentences:
        rec = _ensure_speaker(row.get("speaker_name") or row.get("speaker"))
        if rec is None:
            continue
        rec["sentence_count"] += 1
        turn_id = row.get("turn_id")
        if turn_id is not None:
            rec["turns"].add(int(turn_id))
        line_no = row.get("source_line_number") or row.get("line_number") or row.get("line_order")
        if line_no is not None:
            rec["lines"].append(int(line_no))

    for dp in discussion_points:
        rec = _ensure_speaker(dp.get("speaker_name"))
        if rec is None:
            continue
        topic = str(dp.get("topic") or "").strip()
        if topic and topic not in rec["discussion_topics"]:
            rec["discussion_topics"].append(topic)

    for dec in decisions:
        rec = _ensure_speaker(dec.get("decided_by"))
        if rec is None:
            continue
        rec["decisions_communicated"].append(
            {
                "code": dec.get("decision_code") or f"D-{dec.get('id', '')}",
                "text": str(dec.get("decision_text") or ""),
                "status": str(dec.get("confirmation_status") or "confirmed"),
            }
        )

    for item in action_items:
        rec = _ensure_speaker(item.get("owner_name"))
        if rec is None:
            continue
        rec["tasks_assigned"].append(
            {
                "code": item.get("action_code") or f"AI-{item.get('id', '')}",
                "task": str(item.get("task_description") or ""),
                "deadline": item.get("deadline") or "Not specified",
                "status": str(item.get("completion_status") or "open"),
            }
        )

    output: list[dict[str, Any]] = []
    for rec in records.values():
        sorted_lines = sorted(set(rec["lines"]))
        if not sorted_lines:
            line_range = "—"
        elif len(sorted_lines) == 1:
            line_range = f"Line {sorted_lines[0]}"
        else:
            line_range = f"Lines {sorted_lines[0]}–{sorted_lines[-1]}"
        output.append(
            {
                "speaker": rec["speaker"],
                "sentence_count": rec["sentence_count"],
                "turn_count": len(rec["turns"]),
                "line_range": line_range,
                "discussion_topics": rec["discussion_topics"],
                "decisions_communicated": rec["decisions_communicated"],
                "tasks_assigned": rec["tasks_assigned"],
            }
        )

    output.sort(key=lambda r: (-r["sentence_count"], r["speaker"].lower()))
    return output
