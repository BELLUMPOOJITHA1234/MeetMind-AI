"""Action-item data models, normalization, and standalone extractor interface.

Phase 4 extends the Phase 1 contract with full traceability fields (action ID,
sentence references, source lines, discussion context) and strict anti-hallucination
normalization (unknown owners remain ``None``, missing deadlines remain ``None``,
and tasks are NEVER automatically marked completed).
"""

from dataclasses import dataclass, field
from typing import Any

from modules.ai_provider import AIProvider, get_ai_provider


VALID_PRIORITIES: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "critical": "high",  # Normalize Phase 4 priority display strictly to High/Medium/Low
}

VALID_TASK_STATUSES: dict[str, str] = {
    "pending": "open",
    "open": "open",
    "in progress": "in_progress",
    "in_progress": "in_progress",
    "completed": "completed",
    "blocked": "blocked",
}

DISPLAY_STATUS_LABELS: dict[str, str] = {
    "open": "Pending",
    "in_progress": "In Progress",
    "completed": "Completed",
    "blocked": "Blocked",
}

UNKNOWN_OWNER_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "unassigned", "tbd", "not specified"}
)

UNKNOWN_DEADLINE_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "tbd", "not specified", "unspecified"}
)


@dataclass
class ExtractedActionItem:
    """Represents a single traceable action item extracted from a meeting."""

    task_description: str
    owner_name: str | None = None
    deadline: str | None = None
    priority: str = "medium"
    completion_status: str = "open"
    approval_status: str = "pending"
    action_code: str | None = None
    discussion_context: str | None = None
    sentence_ids: list[str] = field(default_factory=list)
    source_lines: list[int] = field(default_factory=list)
    source_excerpt: str | None = None


def normalize_owner(raw_owner: Any) -> str | None:
    """Return a clean owner name or ``None`` when unknown/unassigned."""
    if raw_owner is None:
        return None
    text = str(raw_owner).strip()
    if text.lower() in UNKNOWN_OWNER_TOKENS:
        return None
    return text


def normalize_deadline(raw_deadline: Any) -> str | None:
    """Return a clean deadline string or ``None`` when not explicitly stated."""
    if raw_deadline is None:
        return None
    text = str(raw_deadline).strip()
    if text.lower() in UNKNOWN_DEADLINE_TOKENS:
        return None
    return text


def normalize_priority(raw_priority: Any) -> str:
    """Normalize priority strictly to ``low``, ``medium``, or ``high``."""
    if raw_priority is None:
        return "medium"
    key = str(raw_priority).strip().lower()
    return VALID_PRIORITIES.get(key, "medium")


def display_task_status(db_status: str | None) -> str:
    """Convert internal DB completion_status to user-facing Phase 4 label."""
    if not db_status:
        return "Pending"
    return DISPLAY_STATUS_LABELS.get(str(db_status).strip().lower(), str(db_status).replace("_", " ").title())


class ActionExtractor:
    """Standalone action-item extractor backed by the configured AI provider.

    For full meeting analysis (summary, decisions, discussion points, action items,
    unresolved issues, and risks in a single grounded pass), use
    ``modules.meeting_analyzer.MeetingAnalyzer``.
    """

    def __init__(
        self,
        model_name: str | None = None,
        provider: AIProvider | None = None,
    ) -> None:
        self.model_name = model_name
        self._provider = provider

    def extract(self, transcript_text: str) -> list[ExtractedActionItem]:
        """Extract traceable action items from a speaker-attributed transcript."""
        if not isinstance(transcript_text, str):
            raise TypeError("transcript_text must be a string.")
        if not transcript_text.strip():
            raise ValueError("Cannot extract action items from an empty transcript.")

        from modules.meeting_analyzer import MeetingAnalyzer
        from modules.transcript_processor import process_transcript

        processed = process_transcript(transcript_text)
        provider = self._provider or get_ai_provider(model_name=self.model_name)
        analyzer = MeetingAnalyzer(model_name=self.model_name, provider=provider)
        result = analyzer.analyze_sentences(processed.sentences)
        return result.action_items
