"""Automated tests for MeetMind AI Phase 4 (using mocked providers only inside tests)."""

import csv
import io
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest

import config
from database import (
    get_meeting_analysis,
    init_database,
    save_completed_analysis,
    save_meeting_with_transcript,
    update_action_item,
    update_meeting_metadata,
)
from modules.ai_provider import (
    AIProvider,
    AIProviderError,
    AIResponseValidationError,
    extract_json_object,
    get_ai_provider_status,
)
from modules.meeting_analyzer import (
    compute_speaker_insights,
    compute_transcript_hash,
    format_sentences_for_prompt,
    validate_and_normalize_analysis,
)
from modules.transcript_processor import (
    TranscriptValidationError,
    process_transcript,
    read_uploaded_transcript,
)
from services.analysis_service import (
    get_analysis_status,
    get_complete_meeting_analysis,
    get_meeting_action_items,
    get_meeting_decisions,
    get_meeting_unresolved_points,
    retry_failed_analysis,
    start_meeting_analysis,
)
from utils.exporters import generate_action_items_csv_bytes, generate_analysis_pdf_bytes


class _StubProvider(AIProvider):
    """Test-only stub provider (never used in production runtime)."""

    provider_name = "stub"

    def __init__(self, responses: list[object]) -> None:
        super().__init__(model_name="stub-model-v1", max_retries=2, retry_backoff_seconds=0.01)
        self._responses = list(responses)
        self.calls = 0

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return str(item)


SAMPLE_VALID_PAYLOAD_JSON = """```json
{
  "meeting_summary": {
    "purpose": "Plan Sprint 1 scope and assign owners before the mid-semester review.",
    "executive_summary": "The team aligned on MVP scope, deferred email notifications, finalized React with Tailwind CSS, and assigned Sprint 1 deliverables.",
    "main_topics": ["MVP Scope", "Tech Stack", "Sprint 1 Deadlines"],
    "key_outcomes": ["Defer AR maps and email notifications", "Use React with Tailwind CSS"]
  },
  "discussion_points": [
    {
      "category": "Scope",
      "topic": "MVP Boundaries",
      "summary": "Keep MVP limited to study room and lab equipment search without AR maps.",
      "speaker": "Prof. Meera Nair",
      "sentence_ids": ["S004", "S005", "S999"]
    }
  ],
  "decisions": [
    {
      "decision_text": "Defer automated email notifications to Sprint 2.",
      "decided_by": "Aarav Sharma",
      "confirmation_status": "confirmed",
      "sentence_ids": ["S010"]
    },
    {
      "decision_text": "Possibly add automated booking conflict tests before the dry run.",
      "decided_by": "Ananya Iyer",
      "confirmation_status": "suggested",
      "sentence_ids": ["S012"]
    }
  ],
  "action_items": [
    {
      "task_description": "Finalize PostgreSQL schema and OpenAPI contract.",
      "owner": "Priya Verma",
      "deadline": "December 26, 2026",
      "priority": "High",
      "discussion_context": "Unblocks frontend integration.",
      "sentence_ids": ["S001", "S002"]
    },
    {
      "task_description": "Investigate optional export format.",
      "owner": "Unknown",
      "deadline": "Not specified",
      "priority": "Low",
      "discussion_context": "Mentioned without explicit assignment.",
      "sentence_ids": ["S003", "S888"]
    }
  ],
  "unresolved_points": [
    {
      "issue_type": "postponed_decision",
      "description": "Automated email notifications deferred to Sprint 2.",
      "reason_unresolved": "Avoid slipping the January 8th mid-semester deadline.",
      "speaker": "Aarav Sharma",
      "sentence_ids": ["S010"]
    }
  ],
  "risks_and_dependencies": [
    {
      "item_type": "dependency",
      "description": "Frontend search UI depends on backend OpenAPI contract and dataset column names.",
      "impact_level": "High",
      "related_action_ids": ["AI-001", "AI-999"],
      "speaker": "Priya Verma",
      "sentence_ids": ["S001"]
    }
  ]
}
```"""


class TestPhase4Analysis(unittest.TestCase):
    """Test AI provider helpers, grounding validation, service layer, edits, and exports."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="meetmind_p4_"))
        self.db_path = self.tmp_dir / "phase4_test.db"
        init_database(self.db_path)

        raw = read_uploaded_transcript(config.SAMPLE_TRANSCRIPT_PATH)
        self.processed = process_transcript(raw, source_name="sample_meeting.txt")
        self.meeting_id = save_meeting_with_transcript(
            title="Phase 4 Test Meeting",
            meeting_date="2026-12-22",
            raw_text=self.processed.original_transcript,
            sentences=self.processed.sentences,
            source_filename="sample_meeting.txt",
            db_path=self.db_path,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_provider_json_parsing_and_retry(self) -> None:
        parsed = extract_json_object(SAMPLE_VALID_PAYLOAD_JSON)
        self.assertIn("meeting_summary", parsed)

        with self.assertRaises(AIResponseValidationError):
            extract_json_object("This is not JSON at all.")

        # Retry succeeds after one transient error
        stub = _StubProvider(
            [
                AIProviderError("Temporary rate limit", status_code=429, retryable=True),
                SAMPLE_VALID_PAYLOAD_JSON,
            ]
        )
        out = stub.generate_json("sys", "user")
        self.assertEqual(stub.calls, 2)
        self.assertIn("action_items", out)

        # Non-retryable error stops immediately
        stub_fail = _StubProvider(
            [AIProviderError("Invalid API key", status_code=401, retryable=False)]
        )
        with self.assertRaises(AIProviderError):
            stub_fail.generate_json("sys", "user")
        self.assertEqual(stub_fail.calls, 1)

        # Provider status never exposes secret keys
        status = get_ai_provider_status()
        self.assertNotIn("api_key", status)
        self.assertIn("configured", status)

    def test_grounding_validation_strips_hallucinations(self) -> None:
        payload = extract_json_object(SAMPLE_VALID_PAYLOAD_JSON)
        _, lookup = format_sentences_for_prompt(self.processed.sentences)
        result = validate_and_normalize_analysis(payload, lookup, "stub", "stub-model-v1")

        # Hallucinated sentence IDs S999 & S888 stripped
        self.assertNotIn("S999", result.discussion_points[0].sentence_ids)
        self.assertEqual(result.discussion_points[0].sentence_ids, ["S004", "S005"])
        self.assertTrue(len(result.discussion_points[0].source_lines) > 0)

        # Confirmed vs suggested preserved
        self.assertEqual(result.decisions[0].confirmation_status, "confirmed")
        self.assertEqual(result.decisions[1].confirmation_status, "suggested")

        # Action items normalized strictly; unknown owner/deadline -> None; status -> open (Pending)
        self.assertEqual(result.action_items[0].action_code, "AI-001")
        self.assertEqual(result.action_items[0].owner_name, "Priya Verma")
        self.assertEqual(result.action_items[0].deadline, "December 26, 2026")
        self.assertEqual(result.action_items[0].priority, "high")
        self.assertEqual(result.action_items[0].completion_status, "open")

        self.assertEqual(result.action_items[1].action_code, "AI-002")
        self.assertIsNone(result.action_items[1].owner_name)
        self.assertIsNone(result.action_items[1].deadline)
        self.assertNotIn("S888", result.action_items[1].sentence_ids)

        # Invalid related action code AI-999 stripped
        self.assertEqual(result.risks_and_dependencies[0].related_action_ids, ["AI-001"])

    def test_service_layer_full_lifecycle_and_guards(self) -> None:
        # Invalid meeting IDs
        self.assertEqual(start_meeting_analysis(-1, db_path=self.db_path).status_code, 400)
        self.assertEqual(start_meeting_analysis(99999, db_path=self.db_path).status_code, 404)

        # Failed provider preserves transcript & records failed state
        failing_stub = _StubProvider(
            [AIProviderError("Provider offline", status_code=503, retryable=False)]
        )
        fail_resp = start_meeting_analysis(self.meeting_id, provider=failing_stub, db_path=self.db_path)
        self.assertFalse(fail_resp.ok)
        self.assertEqual(fail_resp.status_code, 503)
        st_fail = get_analysis_status(self.meeting_id, db_path=self.db_path)
        self.assertEqual(st_fail.data["analysis_status"], "failed")
        bundle_after_fail = get_meeting_analysis(self.meeting_id, db_path=self.db_path)
        self.assertEqual(len(bundle_after_fail["sentences"]), len(self.processed.sentences))

        # Retry succeeds
        ok_stub = _StubProvider([SAMPLE_VALID_PAYLOAD_JSON])
        retry_resp = retry_failed_analysis(self.meeting_id, provider=ok_stub, db_path=self.db_path)
        self.assertTrue(retry_resp.ok)
        self.assertEqual(retry_resp.status_code, 200)

        # Duplicate non-forced run is blocked with 409
        dup_resp = start_meeting_analysis(self.meeting_id, provider=ok_stub, db_path=self.db_path)
        self.assertFalse(dup_resp.ok)
        self.assertEqual(dup_resp.status_code, 409)

        # Retrieval endpoints work
        self.assertEqual(get_analysis_status(self.meeting_id, db_path=self.db_path).data["analysis_status"], "completed")
        full = get_complete_meeting_analysis(self.meeting_id, db_path=self.db_path)
        self.assertEqual(len(full.data["action_items"]), 2)
        self.assertEqual(len(get_meeting_action_items(self.meeting_id, db_path=self.db_path).data["items"]), 2)
        self.assertEqual(len(get_meeting_decisions(self.meeting_id, db_path=self.db_path).data["items"]), 2)
        self.assertEqual(len(get_meeting_unresolved_points(self.meeting_id, db_path=self.db_path).data["items"]), 1)

        # Background execution check (202 Accepted)
        bg_stub = _StubProvider([SAMPLE_VALID_PAYLOAD_JSON])
        bg_resp = retry_failed_analysis(
            self.meeting_id,
            run_in_background=True,
            provider=bg_stub,
            db_path=self.db_path,
        )
        self.assertEqual(bg_resp.status_code, 202)
        # Wait briefly for background daemon thread to finish writing
        for _ in range(40):
            st = get_analysis_status(self.meeting_id, db_path=self.db_path).data["analysis_status"]
            if st == "completed":
                break
            time.sleep(0.05)
        self.assertEqual(st, "completed")

    def test_action_item_edit_preserves_original_ai_values_and_exports(self) -> None:
        ok_stub = _StubProvider([SAMPLE_VALID_PAYLOAD_JSON])
        resp = start_meeting_analysis(self.meeting_id, provider=ok_stub, db_path=self.db_path)
        self.assertTrue(resp.ok)

        bundle = get_meeting_analysis(self.meeting_id, db_path=self.db_path)
        second_item = bundle["action_items"][1]
        self.assertIsNone(second_item["owner_name"])
        self.assertEqual(second_item["completion_status"], "open")

        updated = update_action_item(
            action_item_id=second_item["id"],
            task_description="Investigate CSV and JSON export formats.",
            owner_name="Rohan Kulkarni",
            deadline="December 30, 2026",
            priority="medium",
            completion_status="in_progress",
            approval_status="approved",
            db_path=self.db_path,
        )
        self.assertTrue(updated)

        bundle_after = get_meeting_analysis(self.meeting_id, db_path=self.db_path)
        edited = next(i for i in bundle_after["action_items"] if i["id"] == second_item["id"])
        self.assertEqual(edited["owner_name"], "Rohan Kulkarni")
        self.assertEqual(edited["completion_status"], "in_progress")
        self.assertEqual(edited["approval_status"], "approved")
        self.assertEqual(edited["is_user_edited"], 1)
        # Original AI values untouched!
        self.assertEqual(edited["ai_original_task"], "Investigate optional export format.")
        self.assertIsNone(edited["ai_original_owner"])
        self.assertIsNone(edited["ai_original_deadline"])

        # CSV Export check
        csv_bytes = generate_action_items_csv_bytes(
            [{**i, "meeting_title": "Phase 4 Test Meeting"} for i in bundle_after["action_items"]]
        )
        reader = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(len(reader), 2)
        self.assertEqual(reader[1]["Owner"], "Rohan Kulkarni")
        self.assertEqual(reader[1]["Approval Status"], "Approved")
        self.assertEqual(reader[1]["User Edited"], "Yes")
        self.assertEqual(reader[1]["AI Original Task"], "Investigate optional export format.")

        # PDF Export check (valid PDF 1.4 header, xref, EOF + Speaker Insights)
        pdf_bytes = generate_analysis_pdf_bytes(bundle_after)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"xref", pdf_bytes)
        self.assertTrue(pdf_bytes.rstrip().endswith(b"%%EOF"))
        self.assertIn(b"Executive Summary", pdf_bytes)
        self.assertIn(b"Action Items", pdf_bytes)
        self.assertIn(b"Speaker Insights", pdf_bytes)

    def test_oversized_file_metadata_edit_and_speaker_insights(self) -> None:
        # Oversized file rejected gracefully
        with self.assertRaises(TranscriptValidationError):
            read_uploaded_transcript(b"A: Hello world. " * 20, filename="huge.txt", max_bytes=100)

        # Meeting title/date update preserves transcript rows
        self.assertTrue(
            update_meeting_metadata(self.meeting_id, "Renamed Meeting", "2026-12-25", db_path=self.db_path)
        )
        bundle = get_meeting_analysis(self.meeting_id, db_path=self.db_path)
        self.assertEqual(bundle["meeting"]["title"], "Renamed Meeting")
        self.assertEqual(bundle["meeting"]["meeting_date"], "2026-12-25")
        self.assertEqual(len(bundle["sentences"]), len(self.processed.sentences))

        # Speaker insights strictly factual
        ok_stub = _StubProvider([SAMPLE_VALID_PAYLOAD_JSON])
        start_meeting_analysis(self.meeting_id, provider=ok_stub, db_path=self.db_path)
        full = get_meeting_analysis(self.meeting_id, db_path=self.db_path)
        insights = compute_speaker_insights(
            sentences=full["sentences"],
            discussion_points=full["discussion_points"],
            decisions=full["decisions"],
            action_items=full["action_items"],
        )
        speakers = {s["speaker"]: s for s in insights}
        self.assertIn("Priya Verma", speakers)
        self.assertEqual(len(speakers["Priya Verma"]["tasks_assigned"]), 1)
        self.assertIn("Aarav Sharma", speakers)
        self.assertEqual(len(speakers["Aarav Sharma"]["decisions_communicated"]), 1)
        self.assertNotIn("Unattributed", speakers)
        self.assertNotIn("Unassigned", speakers)

    def test_streamlit_phase4_ui_all_pages(self) -> None:
        # Save a completed analysis in the temp DB and verify Meeting Analysis & Action Items UI
        payload = extract_json_object(SAMPLE_VALID_PAYLOAD_JSON)
        _, lookup = format_sentences_for_prompt(self.processed.sentences)
        result = validate_and_normalize_analysis(payload, lookup, "stub", "stub-model-v1")
        save_completed_analysis(
            meeting_id=self.meeting_id,
            analysis_result=result,
            provider_name="stub",
            model_name="stub-model-v1",
            transcript_hash=compute_transcript_hash(self.processed.sentences),
            sentence_count=len(self.processed.sentences),
            db_path=self.db_path,
        )

        old_db_path = config.DB_PATH
        config.DB_PATH = self.db_path
        try:
            from streamlit.testing.v1 import AppTest

            at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=30).run()
            assert not at.exception and not at.error, (at.exception, at.error)

            for nav_key in (
                "nav_btn_upload_meeting",
                "nav_btn_meeting_analysis",
                "nav_btn_meeting_history",
                "nav_btn_action_items",
                "nav_btn_evaluation",
                "nav_btn_dashboard",
            ):
                at.button(key=nav_key).click().run()
                self.assertEqual(len(at.exception), 0, f"{nav_key} raised exception: {[e.message for e in at.exception]}")
                self.assertEqual(len(at.error), 0, f"{nav_key} showed error: {[e.value for e in at.error]}")
        finally:
            config.DB_PATH = old_db_path


if __name__ == "__main__":
    unittest.main()
