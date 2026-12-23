"""Automated tests for MeetMind AI Phase 7: History, Action Items, Deadlines & Evaluation."""

from datetime import datetime, timedelta
from pathlib import Path
import shutil
import tempfile
import unittest

import config
from database import (
    acknowledge_reminder,
    create_action_item,
    delete_action_item,
    get_meeting_analysis,
    init_database,
    list_acknowledged_reminder_keys,
    list_action_items,
    list_all_meeting_analyses,
    list_meetings,
    save_completed_analysis,
    save_meeting_with_transcript,
    update_action_item,
    update_action_item_status,
)
from modules.action_extractor import ExtractedActionItem
from modules.evaluation import compute_prf1, evaluate_meeting_analysis, evaluate_workspace_analyses
from modules.meeting_analyzer import (
    DiscussionPoint,
    ExtractedDecision,
    MeetingAnalysisResult,
    RiskDependencyItem,
    UnresolvedPoint,
)
from modules.transcript_processor import process_transcript
from utils.deadlines import build_active_reminders, classify_deadline, get_local_now, parse_deadline


class TestDeadlinesAndReminders(unittest.TestCase):
    """Verify local-timezone deadline parsing, bucketing, and deduplication."""

    def setUp(self) -> None:
        self.tz = get_local_now().tzinfo
        # Wednesday, 2026-12-23 10:00 local time
        self.now = datetime(2026, 12, 23, 10, 0, tzinfo=self.tz)

    def test_parse_iso_and_month_day_formats(self) -> None:
        p1 = parse_deadline("2026-12-25", reference_date="2026-12-23", now=self.now)
        self.assertIsNotNone(p1.due_dt)
        self.assertEqual(p1.due_dt.date().isoformat(), "2026-12-25")
        self.assertFalse(p1.is_relative)

        p2 = parse_deadline("December 26, 2026", reference_date="2026-12-23", now=self.now)
        self.assertEqual(p2.due_dt.date().isoformat(), "2026-12-26")

        p3 = parse_deadline("25 December", reference_date="2026-12-23", now=self.now)
        self.assertEqual(p3.due_dt.date().isoformat(), "2026-12-25")
        self.assertTrue(p3.is_relative)

    def test_parse_relative_weekdays_and_missing(self) -> None:
        p_thu = parse_deadline("Thursday afternoon", reference_date="2026-12-22", now=self.now)
        self.assertEqual(p_thu.due_dt.date().isoformat(), "2026-12-24")
        self.assertEqual(p_thu.due_dt.hour, 17)

        p_miss = parse_deadline("Not specified", now=self.now)
        self.assertIsNone(p_miss.due_dt)
        self.assertEqual(p_miss.parse_source, "missing")

        p_unparsed = parse_deadline("after board sign-off", now=self.now)
        self.assertIsNone(p_unparsed.due_dt)
        self.assertEqual(p_unparsed.parse_source, "unparsed")

    def test_classify_all_buckets(self) -> None:
        self.assertEqual(
            classify_deadline({"deadline": "2026-12-20", "completion_status": "open"}, now=self.now).bucket,
            "overdue",
        )
        self.assertEqual(
            classify_deadline({"deadline": "2026-12-23 18:00", "completion_status": "open"}, now=self.now).bucket,
            "due_24h",
        )
        self.assertEqual(
            classify_deadline({"deadline": "2026-12-27", "completion_status": "open"}, now=self.now).bucket,
            "due_7d",
        )
        self.assertEqual(
            classify_deadline({"deadline": "2027-01-15", "completion_status": "open"}, now=self.now).bucket,
            "later",
        )
        self.assertEqual(
            classify_deadline({"deadline": "2026-12-20", "completion_status": "completed"}, now=self.now).bucket,
            "completed",
        )
        self.assertEqual(
            classify_deadline({"deadline": None, "completion_status": "open"}, now=self.now).bucket,
            "not_specified",
        )

    def test_reminders_are_deduplicated_and_respect_acknowledgements(self) -> None:
        items = [
            {"id": 1, "meeting_id": 1, "meeting_title": "Sync", "task_description": "A", "deadline": "2026-12-21", "completion_status": "open"},
            {"id": 1, "meeting_id": 1, "meeting_title": "Sync", "task_description": "A", "deadline": "2026-12-21", "completion_status": "open"},
            {"id": 2, "meeting_id": 1, "meeting_title": "Sync", "task_description": "B", "deadline": "2026-12-24", "completion_status": "open"},
        ]
        rems = build_active_reminders(items, now=self.now)
        self.assertEqual(len(rems), 2)
        self.assertEqual(rems[0]["reminder_type"], "overdue")

        acked = {(1, "overdue", "2026-12-21")}
        rems_after = build_active_reminders(items, acknowledged_keys=acked, now=self.now)
        self.assertEqual(len(rems_after), 1)
        self.assertEqual(rems_after[0]["action_item_id"], 2)


class TestPhase7DatabaseAndEvaluation(unittest.TestCase):
    """Verify transcript search, filters, sorting, action CRUD, reminders, and evaluation."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="meetmind_p7_"))
        self.db_path = self.tmpdir / "test_meetmind.db"
        init_database(self.db_path)

        t1 = (
            "Priya: We will deploy PostgreSQL migrations before Friday.\n"
            "Rahul: I agree, let's freeze schema changes on Thursday.\n"
            "Priya: Someone should check the caching latency bottleneck later.\n"
        )
        p1 = process_transcript(t1)
        self.m1 = save_meeting_with_transcript(
            title="Alpha Architecture Sync",
            meeting_date="2026-12-20",
            raw_text=t1,
            sentences=p1.sentences,
            db_path=self.db_path,
        )

        t2 = "Ananya: Prepare the capstone demo slides by tomorrow.\n"
        p2 = process_transcript(t2)
        self.m2 = save_meeting_with_transcript(
            title="Beta Demo Prep",
            meeting_date="2026-12-22",
            raw_text=t2,
            sentences=p2.sentences,
            db_path=self.db_path,
        )

        # Save a completed analysis on m1 (intentionally one missing owner & one missing deadline)
        result = MeetingAnalysisResult(
            meeting_purpose="Align on database migration and risks.",
            summary="Team aligned on PostgreSQL migration timing and noted caching risk.",
            main_topics=["PostgreSQL", "Caching"],
            key_outcomes=["Freeze schema on Thursday"],
            discussion_points=[
                DiscussionPoint(category="Backend", topic="Schema Freeze", summary="Freeze schema on Thursday.", speaker_name="Rahul", sentence_ids=["S002"])
            ],
            decisions=[
                ExtractedDecision(decision_code="D-01", decision_text="Freeze schema changes on Thursday.", decided_by="Rahul", confirmation_status="confirmed", sentence_ids=["S002"])
            ],
            action_items=[
                ExtractedActionItem(action_code="AI-01", task_description="Deploy PostgreSQL migrations.", owner_name="Priya", deadline="2026-12-25", priority="high", sentence_ids=["S001"]),
                ExtractedActionItem(action_code="AI-02", task_description="Check caching latency bottleneck.", owner_name=None, deadline=None, priority="medium", sentence_ids=["S003"]),
            ],
            unresolved_points=[
                UnresolvedPoint(issue_type="needs_followup", description="Cache TTL target not decided.", reason_unresolved="Needs benchmark.", speaker_name="Priya", sentence_ids=["S003"])
            ],
            risks_and_dependencies=[
                RiskDependencyItem(item_type="risk", description="Caching latency bottleneck.", impact_level="medium", related_action_ids=["AI-02"], speaker_name="Priya", sentence_ids=["S003"])
            ],
        )
        save_completed_analysis(
            meeting_id=self.m1,
            analysis_result=result,
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
            transcript_hash="hash1",
            sentence_count=len(p1.sentences),
            db_path=self.db_path,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_meeting_search_by_transcript_filter_and_sort(self) -> None:
        # Search inside transcript body (word not in title)
        found = list_meetings(search_query="caching latency", db_path=self.db_path)
        self.assertEqual([m["id"] for m in found], [self.m1])

        # Filter by status
        analyzed = list_meetings(status_filter="analyzed", db_path=self.db_path)
        self.assertEqual([m["id"] for m in analyzed], [self.m1])
        not_analyzed = list_meetings(status_filter="not_analyzed", db_path=self.db_path)
        self.assertEqual([m["id"] for m in not_analyzed], [self.m2])

        # Date range filter
        in_range = list_meetings(date_from="2026-12-21", date_to="2026-12-23", db_path=self.db_path)
        self.assertEqual([m["id"] for m in in_range], [self.m2])

        # Sorting
        oldest = list_meetings(sort_by="oldest", db_path=self.db_path)
        self.assertEqual([m["id"] for m in oldest], [self.m1, self.m2])
        title_desc = list_meetings(sort_by="title_desc", db_path=self.db_path)
        self.assertEqual([m["id"] for m in title_desc], [self.m2, self.m1])

    def test_manual_action_crud_completed_at_and_reminder_dedup(self) -> None:
        # Create manual critical task with blank owner/deadline -> stored as NULL
        new_id = create_action_item(
            meeting_id=self.m2,
            task_description="Audit backup restore script",
            owner_name="Unassigned",
            deadline="Not specified",
            priority="critical",
            completion_status="open",
            db_path=self.db_path,
        )
        items = list_action_items(db_path=self.db_path)
        manual = next(i for i in items if i["id"] == new_id)
        self.assertEqual(manual["priority"], "critical")
        self.assertIsNone(manual["owner_name"])
        self.assertIsNone(manual["deadline"])
        self.assertEqual(manual["is_manual"], 1)
        self.assertIsNone(manual["completed_at"])

        # Mark completed -> sets completed_at; reopen -> clears completed_at
        self.assertTrue(update_action_item_status(new_id, "completed", db_path=self.db_path))
        manual_done = next(i for i in list_action_items(db_path=self.db_path) if i["id"] == new_id)
        self.assertIsNotNone(manual_done["completed_at"])
        self.assertTrue(update_action_item_status(new_id, "in_progress", db_path=self.db_path))
        manual_re = next(i for i in list_action_items(db_path=self.db_path) if i["id"] == new_id)
        self.assertIsNone(manual_re["completed_at"])

        # Acknowledge reminder twice -> no duplicate row
        self.assertTrue(acknowledge_reminder(new_id, "overdue", "2026-12-20", db_path=self.db_path))
        self.assertFalse(acknowledge_reminder(new_id, "overdue", "2026-12-20", db_path=self.db_path))
        keys = list_acknowledged_reminder_keys(db_path=self.db_path)
        self.assertEqual(keys, {(new_id, "overdue", "2026-12-20")})

        # Edit AI task -> preserves AI original values
        ai_item = next(i for i in items if i.get("action_code") == "AI-02")
        update_action_item(
            action_item_id=ai_item["id"],
            task_description="Benchmark and check caching latency",
            owner_name="Rahul",
            deadline="2026-12-28",
            priority="high",
            completion_status="open",
            db_path=self.db_path,
        )
        edited = next(i for i in list_action_items(db_path=self.db_path) if i["id"] == ai_item["id"])
        self.assertEqual(edited["owner_name"], "Rahul")
        self.assertIsNone(edited["ai_original_owner"])
        self.assertEqual(edited["is_user_edited"], 1)

        # Delete manual item cascades reminder_log
        self.assertTrue(delete_action_item(new_id, db_path=self.db_path))
        self.assertEqual(list_acknowledged_reminder_keys(db_path=self.db_path), set())

    def test_evaluation_scores_warnings_and_unanalyzed(self) -> None:
        bundles = list_all_meeting_analyses(db_path=self.db_path)
        self.assertEqual(len(bundles), 2)

        summary = evaluate_workspace_analyses(bundles)
        self.assertEqual(summary["analyzed_count"], 1)
        self.assertEqual(summary["total_meetings"], 2)
        self.assertEqual(len(summary["missing_owner_items"]), 1)
        self.assertEqual(len(summary["missing_deadline_items"]), 1)
        self.assertGreater(summary["avg_completeness"], 70.0)
        self.assertEqual(summary["avg_transcript_coverage"], 100.0)

        rep_un = evaluate_meeting_analysis(get_meeting_analysis(self.m2, db_path=self.db_path))
        self.assertFalse(rep_un.analyzed)
        self.assertEqual(rep_un.quality_label, "Not Analyzed")
        self.assertEqual(rep_un.completeness_score, 0.0)

        # Gold-standard P/R/F1 helper preserved
        m = compute_prf1(8, 2, 2)
        self.assertEqual(m.precision, 0.8)
        self.assertEqual(m.recall, 0.8)
        self.assertEqual(m.f1_score, 0.8)

    def test_streamlit_pages_smoke_render(self) -> None:
        from streamlit.testing.v1 import AppTest

        orig_db = config.DB_PATH
        try:
            config.DB_PATH = self.db_path
            app_path = str(config.BASE_DIR / "app.py")
            for page_name in ("Meeting History", "Action Items", "Evaluation"):
                at = AppTest.from_file(app_path, default_timeout=20)
                at.session_state["current_page"] = page_name
                at.run()
                self.assertFalse(
                    at.exception,
                    msg=f"Page '{page_name}' raised exception: {at.exception}",
                )
        finally:
            config.DB_PATH = orig_db


if __name__ == "__main__":
    unittest.main()
