"""Evaluation framework & deterministic extraction quality analyzer (Phase 7).

Preserves the Phase 1 ``EvaluationMetrics`` / ``compute_prf1`` gold-standard API
and adds real-data quality evaluation derived strictly from SQLite meeting analyses:
- Discussion point extraction
- Decision extraction
- Action item extraction
- Owner identification
- Deadline identification
- Unresolved issue identification
- Risk & dependency identification
- Transcript sentence citation coverage

Never invents scores or assumes gold-standard labels when none exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from modules.action_extractor import UNKNOWN_DEADLINE_TOKENS, UNKNOWN_OWNER_TOKENS


@dataclass
class EvaluationMetrics:
    """Standard classification metrics for extracted decisions and action items."""

    precision: float
    recall: float
    f1_score: float
    notes: str = ""


def compute_prf1(true_positives: int, false_positives: int, false_negatives: int) -> EvaluationMetrics:
    """Compute exact precision, recall, and F1 score from confusion counts.

    Args:
        true_positives: Count of correctly extracted items.
        false_positives: Count of incorrectly extracted items.
        false_negatives: Count of missed reference items.

    Returns:
        ``EvaluationMetrics`` containing precision, recall, and F1 score.

    Raises:
        ValueError: If any count is negative.
    """
    if min(true_positives, false_positives, false_negatives) < 0:
        raise ValueError("Evaluation counts must be non-negative integers.")

    precision_denom = true_positives + false_positives
    recall_denom = true_positives + false_negatives

    precision = true_positives / precision_denom if precision_denom > 0 else 0.0
    recall = true_positives / recall_denom if recall_denom > 0 else 0.0
    f1_denom = precision + recall
    f1_score = (2 * precision * recall / f1_denom) if f1_denom > 0 else 0.0

    return EvaluationMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1_score, 4),
    )


# ---------------------------------------------------------------------------
# Phase 7: Real-Data AI Extraction Quality Evaluation
# ---------------------------------------------------------------------------

# Transparent weights summing to 100.0 for overall completeness scoring.
QUALITY_WEIGHTS: dict[str, float] = {
    "Discussion Points": 12.0,
    "Decisions": 15.0,
    "Action Items": 20.0,
    "Owner Identification": 15.0,
    "Deadline Identification": 13.0,
    "Unresolved Issues": 5.0,
    "Risks & Dependencies": 5.0,
    "Transcript Coverage": 15.0,
}


@dataclass(frozen=True)
class DimensionEvaluation:
    """Evaluation outcome for a single extraction quality dimension."""

    name: str
    score_pct: float
    weight: float
    status_label: str  # Strong | Good | Needs Review | Missing
    count_label: str
    detail: str


@dataclass(frozen=True)
class MeetingEvaluationReport:
    """Complete deterministic quality report for a single saved meeting."""

    meeting_id: int
    title: str
    meeting_date: str | None
    input_source: str
    analyzed: bool
    provider_name: str | None
    model_name: str | None
    sentence_count: int
    cited_sentence_count: int
    transcript_coverage_pct: float
    discussion_count: int
    decision_count: int
    action_item_count: int
    owner_identified_pct: float
    deadline_identified_pct: float
    unresolved_count: int
    risk_count: int
    completeness_score: float
    quality_label: str
    dimensions: list[DimensionEvaluation] = field(default_factory=list)
    missing_owner_items: list[dict[str, Any]] = field(default_factory=list)
    missing_deadline_items: list[dict[str, Any]] = field(default_factory=list)


def _has_known_value(value: Any, unknown_tokens: frozenset[str]) -> bool:
    """Return True when a field holds a genuine explicit value."""
    if value is None:
        return False
    return str(value).strip().lower() not in unknown_tokens


def _citation_ratio(items: Sequence[dict[str, Any]]) -> float:
    """Return fraction of items carrying at least one valid sentence citation."""
    if not items:
        return 0.0
    cited = sum(1 for item in items if item.get("sentence_ids"))
    return cited / len(items)


def _score_to_label(score_pct: float) -> str:
    """Map a 0–100 score to a concise quality indicator label."""
    if score_pct >= 80.0:
        return "Strong"
    if score_pct >= 55.0:
        return "Good"
    if score_pct > 0.0:
        return "Needs Review"
    return "Missing"


def evaluate_meeting_analysis(bundle: dict[str, Any]) -> MeetingEvaluationReport:
    """Evaluate extraction completeness & quality from a persisted DB analysis bundle.

    Every score and warning is derived strictly from stored SQLite records without
    fabricating missing owners, deadlines, or ground-truth accuracy figures.
    """
    meeting = bundle.get("meeting") or {}
    analysis = bundle.get("analysis")
    sentences = bundle.get("sentences") or []
    discussion_points = bundle.get("discussion_points") or []
    decisions = bundle.get("decisions") or []
    action_items = bundle.get("action_items") or []
    unresolved_points = bundle.get("unresolved_points") or []
    risks = bundle.get("risks_dependencies") or []

    meeting_id = int(meeting.get("id") or 0)
    title = str(meeting.get("title") or f"Meeting #{meeting_id}")
    meeting_date = meeting.get("meeting_date")
    input_source = str(meeting.get("input_source") or "text")
    analyzed = bool(analysis and str(analysis.get("analysis_status") or "").lower() == "completed")

    valid_sentence_ids = {
        str(s.get("sentence_id")).strip()
        for s in sentences
        if s.get("sentence_id")
    }
    sentence_count = len(sentences)

    if not analyzed:
        return MeetingEvaluationReport(
            meeting_id=meeting_id,
            title=title,
            meeting_date=meeting_date,
            input_source=input_source,
            analyzed=False,
            provider_name=analysis.get("provider_name") if analysis else None,
            model_name=analysis.get("model_name") if analysis else None,
            sentence_count=sentence_count,
            cited_sentence_count=0,
            transcript_coverage_pct=0.0,
            discussion_count=0,
            decision_count=0,
            action_item_count=0,
            owner_identified_pct=0.0,
            deadline_identified_pct=0.0,
            unresolved_count=0,
            risk_count=0,
            completeness_score=0.0,
            quality_label="Not Analyzed",
        )

    # Collect every unique valid sentence ID cited across extracted artifacts
    cited_ids: set[str] = set()
    for group in (discussion_points, decisions, action_items, unresolved_points, risks):
        for item in group:
            for sid in item.get("sentence_ids") or []:
                sid_str = str(sid).strip()
                if sid_str and (not valid_sentence_ids or sid_str in valid_sentence_ids):
                    cited_ids.add(sid_str)

    cited_count = len(cited_ids)
    total_ref_sentences = len(valid_sentence_ids) if valid_sentence_ids else sentence_count
    transcript_coverage_pct = round(min(100.0, (cited_count / total_ref_sentences) * 100.0), 1) if total_ref_sentences > 0 else 0.0

    # Action item owner & deadline accountability checks
    missing_owner_items: list[dict[str, Any]] = []
    missing_deadline_items: list[dict[str, Any]] = []
    for item in action_items:
        has_owner = _has_known_value(item.get("owner_name"), UNKNOWN_OWNER_TOKENS)
        has_deadline = _has_known_value(item.get("deadline"), UNKNOWN_DEADLINE_TOKENS)
        ref = {
            "id": item.get("id"),
            "action_code": item.get("action_code") or f"AI-{item.get('id')}",
            "task_description": item.get("task_description") or "",
            "owner_name": item.get("owner_name") or "Unassigned",
            "deadline": item.get("deadline") or "Not specified",
            "meeting_title": title,
            "meeting_id": meeting_id,
        }
        if not has_owner:
            missing_owner_items.append(ref)
        if not has_deadline:
            missing_deadline_items.append(ref)

    action_count = len(action_items)
    if action_count > 0:
        owner_pct = round(((action_count - len(missing_owner_items)) / action_count) * 100.0, 1)
        deadline_pct = round(((action_count - len(missing_deadline_items)) / action_count) * 100.0, 1)
    else:
        owner_pct = 0.0
        deadline_pct = 0.0

    # Dimension scores (0–100%)
    dp_score = (55.0 + 45.0 * _citation_ratio(discussion_points)) if discussion_points else 0.0
    dec_score = (55.0 + 45.0 * _citation_ratio(decisions)) if decisions else 0.0
    act_score = (55.0 + 45.0 * _citation_ratio(action_items)) if action_items else 0.0
    unres_score = (60.0 + 40.0 * _citation_ratio(unresolved_points)) if unresolved_points else 0.0
    risk_score = (60.0 + 40.0 * _citation_ratio(risks)) if risks else 0.0

    dimensions = [
        DimensionEvaluation(
            name="Discussion Points",
            score_pct=round(dp_score, 1),
            weight=QUALITY_WEIGHTS["Discussion Points"],
            status_label=_score_to_label(dp_score),
            count_label=f"{len(discussion_points)} extracted",
            detail=(
                f"{int(round(_citation_ratio(discussion_points) * 100))}% linked to transcript sentence IDs."
                if discussion_points
                else "No discussion points recorded in analysis."
            ),
        ),
        DimensionEvaluation(
            name="Decisions",
            score_pct=round(dec_score, 1),
            weight=QUALITY_WEIGHTS["Decisions"],
            status_label=_score_to_label(dec_score),
            count_label=f"{len(decisions)} extracted",
            detail=(
                f"{int(round(_citation_ratio(decisions) * 100))}% linked to source sentences."
                if decisions
                else "No explicit decisions extracted."
            ),
        ),
        DimensionEvaluation(
            name="Action Items",
            score_pct=round(act_score, 1),
            weight=QUALITY_WEIGHTS["Action Items"],
            status_label=_score_to_label(act_score),
            count_label=f"{action_count} extracted",
            detail=(
                f"{int(round(_citation_ratio(action_items) * 100))}% linked to source sentences."
                if action_items
                else "No action items extracted from this meeting."
            ),
        ),
        DimensionEvaluation(
            name="Owner Identification",
            score_pct=owner_pct,
            weight=QUALITY_WEIGHTS["Owner Identification"],
            status_label=_score_to_label(owner_pct),
            count_label=f"{action_count - len(missing_owner_items)}/{action_count} assigned" if action_count else "0/0 tasks",
            detail=(
                f"{len(missing_owner_items)} task(s) missing an explicit owner."
                if missing_owner_items
                else ("All extracted tasks have explicit owners." if action_count else "No tasks to inspect.")
            ),
        ),
        DimensionEvaluation(
            name="Deadline Identification",
            score_pct=deadline_pct,
            weight=QUALITY_WEIGHTS["Deadline Identification"],
            status_label=_score_to_label(deadline_pct),
            count_label=f"{action_count - len(missing_deadline_items)}/{action_count} dated" if action_count else "0/0 tasks",
            detail=(
                f"{len(missing_deadline_items)} task(s) missing an explicit deadline."
                if missing_deadline_items
                else ("All extracted tasks have explicit deadlines." if action_count else "No tasks to inspect.")
            ),
        ),
        DimensionEvaluation(
            name="Unresolved Issues",
            score_pct=round(unres_score, 1),
            weight=QUALITY_WEIGHTS["Unresolved Issues"],
            status_label=_score_to_label(unres_score),
            count_label=f"{len(unresolved_points)} identified",
            detail=(
                f"{int(round(_citation_ratio(unresolved_points) * 100))}% linked to source sentences."
                if unresolved_points
                else "None recorded (may be absent in transcript)."
            ),
        ),
        DimensionEvaluation(
            name="Risks & Dependencies",
            score_pct=round(risk_score, 1),
            weight=QUALITY_WEIGHTS["Risks & Dependencies"],
            status_label=_score_to_label(risk_score),
            count_label=f"{len(risks)} identified",
            detail=(
                f"{int(round(_citation_ratio(risks) * 100))}% linked to source sentences."
                if risks
                else "None recorded (may be absent in transcript)."
            ),
        ),
        DimensionEvaluation(
            name="Transcript Coverage",
            score_pct=transcript_coverage_pct,
            weight=QUALITY_WEIGHTS["Transcript Coverage"],
            status_label=_score_to_label(transcript_coverage_pct),
            count_label=f"{cited_count}/{total_ref_sentences} sentences",
            detail=(
                f"{transcript_coverage_pct:.1f}% of transcript sentences cited across analysis outputs."
                if total_ref_sentences
                else "No processed transcript sentences available."
            ),
        ),
    ]

    total_weight = sum(d.weight for d in dimensions)
    completeness_score = (
        round(sum(d.score_pct * d.weight for d in dimensions) / total_weight, 1)
        if total_weight > 0
        else 0.0
    )

    return MeetingEvaluationReport(
        meeting_id=meeting_id,
        title=title,
        meeting_date=meeting_date,
        input_source=input_source,
        analyzed=True,
        provider_name=analysis.get("provider_name") if analysis else None,
        model_name=analysis.get("model_name") if analysis else None,
        sentence_count=total_ref_sentences,
        cited_sentence_count=cited_count,
        transcript_coverage_pct=transcript_coverage_pct,
        discussion_count=len(discussion_points),
        decision_count=len(decisions),
        action_item_count=action_count,
        owner_identified_pct=owner_pct,
        deadline_identified_pct=deadline_pct,
        unresolved_count=len(unresolved_points),
        risk_count=len(risks),
        completeness_score=completeness_score,
        quality_label=_score_to_label(completeness_score),
        dimensions=dimensions,
        missing_owner_items=missing_owner_items,
        missing_deadline_items=missing_deadline_items,
    )


def evaluate_workspace_analyses(bundles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate extraction quality reports across all saved meetings."""
    reports = [evaluate_meeting_analysis(b) for b in bundles]
    analyzed_reports = [r for r in reports if r.analyzed]

    if not analyzed_reports:
        return {
            "reports": reports,
            "analyzed_count": 0,
            "total_meetings": len(reports),
            "avg_completeness": 0.0,
            "avg_transcript_coverage": 0.0,
            "avg_owner_pct": 0.0,
            "avg_deadline_pct": 0.0,
            "dimension_averages": {},
            "missing_owner_items": [],
            "missing_deadline_items": [],
        }

    dim_totals: dict[str, float] = {name: 0.0 for name in QUALITY_WEIGHTS}
    for rep in analyzed_reports:
        for dim in rep.dimensions:
            dim_totals[dim.name] = dim_totals.get(dim.name, 0.0) + dim.score_pct

    n = len(analyzed_reports)
    dimension_averages = {name: round(total / n, 1) for name, total in dim_totals.items()}
    all_missing_owners = [item for r in analyzed_reports for item in r.missing_owner_items]
    all_missing_deadlines = [item for r in analyzed_reports for item in r.missing_deadline_items]

    # Overall weighted owner/deadline pct across actual tasks
    total_tasks = sum(r.action_item_count for r in analyzed_reports)
    if total_tasks > 0:
        owner_pct_global = round(((total_tasks - len(all_missing_owners)) / total_tasks) * 100.0, 1)
        deadline_pct_global = round(((total_tasks - len(all_missing_deadlines)) / total_tasks) * 100.0, 1)
    else:
        owner_pct_global = 0.0
        deadline_pct_global = 0.0

    return {
        "reports": reports,
        "analyzed_count": n,
        "total_meetings": len(reports),
        "avg_completeness": round(sum(r.completeness_score for r in analyzed_reports) / n, 1),
        "avg_transcript_coverage": round(sum(r.transcript_coverage_pct for r in analyzed_reports) / n, 1),
        "avg_owner_pct": owner_pct_global,
        "avg_deadline_pct": deadline_pct_global,
        "dimension_averages": dimension_averages,
        "missing_owner_items": all_missing_owners,
        "missing_deadline_items": all_missing_deadlines,
    }
