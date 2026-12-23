"""Thread-safe per-workspace and global sliding-window rate limiter (Phase 9).

Protects expensive Gemini API calls, Speech-to-Text transcriptions, and uploads
from abuse on public deployments without requiring user logins.
"""

from __future__ import annotations

from collections import deque
import threading
import time

import config


_LOCK = threading.Lock()
_BUCKETS: dict[tuple[str, str], deque[float]] = {}
_GLOBAL_BUCKETS: dict[str, deque[float]] = {}


def _prune(window: deque[float], cutoff: float) -> None:
    while window and window[0] < cutoff:
        window.popleft()


def _limits_for_category(category: str) -> tuple[int, int, int]:
    """Return ``(per_ws_hour, per_ws_day, global_hour)`` for a category."""
    cat = category.strip().lower()
    if cat == "ai":
        return (
            max(1, int(config.AI_MAX_CALLS_PER_HOUR)),
            max(1, int(config.AI_MAX_CALLS_PER_DAY)),
            max(1, int(config.AI_GLOBAL_MAX_PER_HOUR)),
        )
    if cat == "stt":
        per_hr = max(1, int(config.STT_MAX_CALLS_PER_HOUR))
        return (per_hr, per_hr * 4, max(1, int(config.STT_GLOBAL_MAX_PER_HOUR)))
    # uploads
    per_hr = max(1, int(config.UPLOAD_MAX_PER_HOUR))
    return (per_hr, per_hr * 6, max(1, int(config.UPLOAD_GLOBAL_MAX_PER_HOUR)))


def check_and_consume(category: str, workspace_id: str) -> tuple[bool, str | None]:
    """Check both per-workspace and global rate limits, recording one usage event if allowed."""
    now = time.monotonic()
    hour_ago = now - 3600.0
    day_ago = now - 86400.0
    per_ws_hr, per_ws_day, global_hr = _limits_for_category(category)

    ws_key = (category, workspace_id)
    with _LOCK:
        ws_q = _BUCKETS.setdefault(ws_key, deque())
        _prune(ws_q, day_ago)
        ws_last_hour = sum(1 for ts in ws_q if ts >= hour_ago)
        ws_last_day = len(ws_q)

        gl_q = _GLOBAL_BUCKETS.setdefault(category, deque())
        _prune(gl_q, hour_ago)
        gl_last_hour = len(gl_q)

        label = {"ai": "AI analysis", "stt": "transcription", "upload": "upload"}.get(category, category)
        if ws_last_hour >= per_ws_hr:
            return False, f"Rate limit reached: maximum {per_ws_hr} {label} requests per hour per workspace. Please retry shortly."
        if ws_last_day >= per_ws_day:
            return False, f"Daily quota reached: maximum {per_ws_day} {label} requests per day per workspace."
        if gl_last_hour >= global_hr:
            return False, f"Server {label} capacity is temporarily busy. Please try again in a few minutes."

        ws_q.append(now)
        gl_q.append(now)
        return True, None


def get_workspace_usage_summary(workspace_id: str) -> dict[str, dict[str, int]]:
    """Return current hourly/daily usage counts for a single workspace."""
    now = time.monotonic()
    hour_ago = now - 3600.0
    day_ago = now - 86400.0
    summary: dict[str, dict[str, int]] = {}
    with _LOCK:
        for cat in ("ai", "stt", "upload"):
            per_ws_hr, per_ws_day, _ = _limits_for_category(cat)
            ws_q = _BUCKETS.get((cat, workspace_id))
            if ws_q:
                _prune(ws_q, day_ago)
                hr_used = sum(1 for ts in ws_q if ts >= hour_ago)
                day_used = len(ws_q)
            else:
                hr_used = 0
                day_used = 0
            summary[cat] = {
                "hour_used": hr_used,
                "hour_limit": per_ws_hr,
                "day_used": day_used,
                "day_limit": per_ws_day,
            }
    return summary


def reset_rate_limits() -> None:
    """Clear all in-memory rate-limit counters (used only in automated tests)."""
    with _LOCK:
        _BUCKETS.clear()
        _GLOBAL_BUCKETS.clear()
