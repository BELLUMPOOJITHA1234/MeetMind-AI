"""Local-timezone deadline parsing, classification, and duplicate-free reminders (Phase 7).

Resolves exact ISO dates, explicit month/day phrases (e.g., ``December 26, 2026`` or
``25 December``), and relative weekday/term phrases (e.g., ``Thursday afternoon``,
``today``, ``tomorrow``) relative to the meeting's date without inventing deadlines
when a task has none or the phrase is ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import re
from typing import Any, Sequence


_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_TIME_OF_DAY_DEFAULTS: tuple[tuple[str, time], ...] = (
    ("morning", time(12, 0)),
    ("noon", time(12, 0)),
    ("afternoon", time(17, 0)),
    ("evening", time(20, 0)),
    ("tonight", time(21, 0)),
    ("eod", time(18, 0)),
    ("end of day", time(18, 0)),
)

_UNKNOWN_DEADLINE_TOKENS = frozenset(
    {"", "none", "null", "n/a", "na", "unknown", "tbd", "not specified", "unspecified"}
)

_ISO_DATETIME_RE = re.compile(
    r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?:[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?\b"
)
_MONTH_DAY_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_DAY_MONTH_YEAR_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
    r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_EXPLICIT_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_WEEKDAY_RE = re.compile(
    r"\b(?:(next|this)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"mon|tues?|wed|thurs?|fri|sat|sun)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedDeadline:
    """Structured deadline resolved in the user's local timezone."""

    raw_text: str | None
    due_dt: datetime | None
    is_relative: bool = False
    has_explicit_time: bool = False
    parse_source: str = "unparsed"


@dataclass(frozen=True)
class DeadlineAssessment:
    """Human-readable deadline status for a single action item."""

    bucket: str  # overdue | due_24h | due_7d | later | completed | not_specified | unparsed
    label: str
    due_dt: datetime | None
    hours_remaining: float | None
    days_remaining: int | None
    is_relative: bool = False


def get_local_now() -> datetime:
    """Return current timezone-aware datetime in the user's local timezone."""
    return datetime.now().astimezone()


def get_local_today(now: datetime | None = None) -> date:
    """Return today's date in the user's local timezone."""
    ref = now.astimezone() if now and now.tzinfo else (now or get_local_now())
    return ref.date()


def _parse_reference_date(reference_date: str | date | datetime | None, local_today: date) -> date:
    """Parse an optional meeting date into a ``date`` anchor."""
    if isinstance(reference_date, datetime):
        return reference_date.date()
    if isinstance(reference_date, date):
        return reference_date
    if isinstance(reference_date, str) and reference_date.strip():
        raw = reference_date.strip()[:10]
        try:
            return date.fromisoformat(raw)
        except ValueError:
            pass
    return local_today


def _extract_time_component(text: str) -> tuple[time, bool]:
    """Extract explicit clock time or natural time-of-day, defaulting to 23:59:00."""
    lower = text.lower()
    time_match = _EXPLICIT_TIME_RE.search(lower)
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or 0)
        meridiem = time_match.group(3).lower()
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            if meridiem == "pm" and hour != 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            return time(hour, minute), True

    for keyword, default_t in _TIME_OF_DAY_DEFAULTS:
        if re.search(rf"\b{re.escape(keyword)}\b", lower):
            return default_t, False

    return time(23, 59), False


def _resolve_yearless_month_day(month: int, day: int, anchor: date) -> date | None:
    """Build a valid ``date`` for a yearless month/day relative to the meeting anchor."""
    try:
        candidate = date(anchor.year, month, day)
    except ValueError:
        return None
    # If the meeting occurred late in the year and mentions January, roll to next year.
    if (anchor - candidate).days > 180:
        try:
            return date(anchor.year + 1, month, day)
        except ValueError:
            return None
    return candidate


def parse_deadline(
    deadline_text: str | None,
    reference_date: str | date | datetime | None = None,
    now: datetime | None = None,
) -> ParsedDeadline:
    """Parse a deadline phrase into a local-timezone-aware ``datetime`` when unambiguous."""
    if deadline_text is None:
        return ParsedDeadline(None, None, parse_source="missing")

    raw = str(deadline_text).strip()
    if raw.lower() in _UNKNOWN_DEADLINE_TOKENS:
        return ParsedDeadline(None, None, parse_source="missing")

    local_now = now.astimezone() if (now and now.tzinfo) else (now or get_local_now())
    tz = local_now.tzinfo or get_local_now().tzinfo
    anchor = _parse_reference_date(reference_date, local_now.date())
    t_part, has_time = _extract_time_component(raw)
    lower = raw.lower()

    # 1. Explicit ISO date / datetime
    iso_m = _ISO_DATETIME_RE.search(raw)
    if iso_m:
        try:
            d_val = date(int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3)))
            if iso_m.group(4) is not None and iso_m.group(5) is not None:
                t_val = time(int(iso_m.group(4)), int(iso_m.group(5)), int(iso_m.group(6) or 0))
                has_time = True
            else:
                t_val = t_part
            return ParsedDeadline(raw, datetime.combine(d_val, t_val, tzinfo=tz), False, has_time, "iso")
        except ValueError:
            pass

    # 2. Month Day [Year] (e.g. "December 26, 2026" or "Dec 26")
    mdy_m = _MONTH_DAY_YEAR_RE.search(raw)
    if mdy_m:
        month = _MONTHS[mdy_m.group(1).lower()]
        day = int(mdy_m.group(2))
        year_str = mdy_m.group(3)
        try:
            d_val = date(int(year_str), month, day) if year_str else _resolve_yearless_month_day(month, day, anchor)
            if d_val is not None:
                return ParsedDeadline(
                    raw,
                    datetime.combine(d_val, t_part, tzinfo=tz),
                    is_relative=not bool(year_str),
                    has_explicit_time=has_time,
                    parse_source="month_day",
                )
        except ValueError:
            pass

    # 3. Day Month [Year] (e.g. "25 December" or "25th Dec 2026")
    dmy_m = _DAY_MONTH_YEAR_RE.search(raw)
    if dmy_m:
        day = int(dmy_m.group(1))
        month = _MONTHS[dmy_m.group(2).lower()]
        year_str = dmy_m.group(3)
        try:
            d_val = date(int(year_str), month, day) if year_str else _resolve_yearless_month_day(month, day, anchor)
            if d_val is not None:
                return ParsedDeadline(
                    raw,
                    datetime.combine(d_val, t_part, tzinfo=tz),
                    is_relative=not bool(year_str),
                    has_explicit_time=has_time,
                    parse_source="day_month",
                )
        except ValueError:
            pass

    # 4. Today / Tonight / Tomorrow relative to meeting date
    if re.search(r"\b(today|tonight|eod|end of day)\b", lower):
        return ParsedDeadline(raw, datetime.combine(anchor, t_part, tzinfo=tz), True, has_time, "relative_day")
    if re.search(r"\btomorrow\b", lower):
        d_val = anchor + timedelta(days=1)
        return ParsedDeadline(raw, datetime.combine(d_val, t_part, tzinfo=tz), True, has_time, "relative_day")

    # 5. Relative weekday anchored to meeting date (e.g. "Thursday afternoon", "next Monday")
    wd_m = _WEEKDAY_RE.search(raw)
    if wd_m:
        qualifier = (wd_m.group(1) or "").lower()
        target_wd = _WEEKDAYS[wd_m.group(2).lower()]
        delta_days = (target_wd - anchor.weekday()) % 7
        if delta_days == 0:
            delta_days = 7 if qualifier == "next" else 0
        elif qualifier == "next" and delta_days <= 2:
            delta_days += 7
        d_val = anchor + timedelta(days=delta_days)
        return ParsedDeadline(raw, datetime.combine(d_val, t_part, tzinfo=tz), True, has_time, "weekday")

    return ParsedDeadline(raw, None, parse_source="unparsed")


def classify_deadline(
    action_item: dict[str, Any],
    now: datetime | None = None,
) -> DeadlineAssessment:
    """Classify an action item's deadline state in the user's local timezone."""
    local_now = now.astimezone() if (now and now.tzinfo) else (now or get_local_now())
    raw_deadline = action_item.get("deadline")
    meeting_date = action_item.get("meeting_date")
    status = str(action_item.get("completion_status") or "open").strip().lower()

    parsed = parse_deadline(raw_deadline, reference_date=meeting_date, now=local_now)
    if status == "completed":
        return DeadlineAssessment("completed", "Completed", parsed.due_dt, None, None, parsed.is_relative)

    if parsed.parse_source == "missing":
        return DeadlineAssessment("not_specified", "Not specified", None, None, None, False)

    if parsed.due_dt is None:
        return DeadlineAssessment("unparsed", f"Custom: {parsed.raw_text}", None, None, None, False)

    delta_sec = (parsed.due_dt - local_now).total_seconds()
    hours_rem = delta_sec / 3600.0
    days_rem = (parsed.due_dt.date() - local_now.date()).days

    if delta_sec < 0:
        overdue_days = max(0, (local_now.date() - parsed.due_dt.date()).days)
        if overdue_days == 0:
            label = "Overdue (earlier today)"
        elif overdue_days == 1:
            label = "Overdue (1 day)"
        else:
            label = f"Overdue ({overdue_days} days)"
        return DeadlineAssessment("overdue", label, parsed.due_dt, round(hours_rem, 1), days_rem, parsed.is_relative)

    if hours_rem <= 24.0:
        hrs_int = max(1, int(round(hours_rem)))
        label = f"Due in ~{hrs_int}h" if parsed.has_explicit_time else "Due within 24h"
        return DeadlineAssessment("due_24h", label, parsed.due_dt, round(hours_rem, 1), days_rem, parsed.is_relative)

    if days_rem <= 7:
        return DeadlineAssessment("due_7d", f"Due in {days_rem}d", parsed.due_dt, round(hours_rem, 1), days_rem, parsed.is_relative)

    return DeadlineAssessment(
        "later",
        parsed.due_dt.strftime("%Y-%m-%d"),
        parsed.due_dt,
        round(hours_rem, 1),
        days_rem,
        parsed.is_relative,
    )


def build_active_reminders(
    action_items: Sequence[dict[str, Any]],
    acknowledged_keys: set[tuple[int, str, str]] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build deduplicated in-app reminders for overdue, 24h, and 7-day tasks.

    No external emails or push notifications are sent. Each reminder carries a
    stable ``(action_item_id, reminder_type, due_key)`` tuple so acknowledgements
    persist cleanly and duplicate reminders are never generated.
    """
    local_now = now.astimezone() if (now and now.tzinfo) else (now or get_local_now())
    ack_set = acknowledged_keys or set()
    reminders: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str]] = set()

    for item in action_items:
        assessment = classify_deadline(item, now=local_now)
        if assessment.bucket not in {"overdue", "due_24h", "due_7d"}:
            continue

        item_id = int(item["id"])
        due_key = assessment.due_dt.strftime("%Y-%m-%d") if assessment.due_dt else str(item.get("deadline") or "")
        key = (item_id, assessment.bucket, due_key)
        if key in seen_keys or key in ack_set:
            continue
        seen_keys.add(key)

        reminders.append(
            {
                "action_item_id": item_id,
                "action_code": item.get("action_code") or f"AI-{item_id}",
                "meeting_id": item.get("meeting_id"),
                "meeting_title": item.get("meeting_title") or "",
                "task_description": item.get("task_description") or "",
                "owner_name": item.get("owner_name") or "Unassigned",
                "priority": str(item.get("priority") or "medium").lower(),
                "deadline": item.get("deadline") or "Not specified",
                "due_date_iso": due_key,
                "reminder_type": assessment.bucket,
                "label": assessment.label,
                "is_relative": assessment.is_relative,
            }
        )

    order = {"overdue": 0, "due_24h": 1, "due_7d": 2}
    reminders.sort(key=lambda r: (order.get(r["reminder_type"], 9), r["due_date_iso"], r["action_item_id"]))
    return reminders
