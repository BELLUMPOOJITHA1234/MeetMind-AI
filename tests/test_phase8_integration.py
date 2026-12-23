"""Phase 8 End-to-End Integration, Security, Gemini Reliability & Backup Tests.

Note on external/hardware boundaries:
- Live Gemini calls and Whisper downloads are stubbed inside automated unit/E2E tests.
- Physical microphone capture (Workflow C) is NEVER simulated as passing in automated
  tests; automated checks strictly verify that silent/zero-valued audio is blocked.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import wave

import config
from database import (
    create_action_item,
    delete_meeting,
    get_dashboard_snapshot,
    get_meeting_analysis,
    get_meeting_details,
    init_database,
    list_action_items,
    list_all_meeting_analyses,
    list_meetings,
    update_action_item,
    update_action_item_status,
)
from modules.ai_provider import (
    AIProvider,
    AIProviderError,
    GeminiProvider,
    _redact_secrets,
)
from modules.audio_transcriber import AudioTranscriber, TranscriptionResult, TranscriptionSegment
from modules.evaluation import compute_prf1, evaluate_meeting_analysis, evaluate_workspace_analyses
from services.analysis_service import (
    save_audio_meeting,
    save_video_meeting,
    start_meeting_analysis,
    transcribe_and_save_meeting,
)
from ui.components import NAV_PAGES
from utils.audio_storage import analyze_audio_signal
from utils.db_backup import (
    create_backup,
    list_backups,
    resolve_safe_backup_path,
    restore_backup,
    restore_backup_bytes,
    validate_backup_bytes,
    validate_backup_file,
)
from utils.exporters import generate_action_items_csv_bytes


def _make_wav_bytes(duration_sec: float = 0.8, rate: int = 16000, amp: float = 0.4) -> bytes:
    """Create a valid mono PCM16 WAV buffer (audible sine wave or silence when amp=0)."""
    buf = io.BytesIO()
    count = int(duration_sec * rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = [
            int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * 440.0 * i / rate))) * 32767)
            for i in range(count)
        ]
        wf.writeframes(struct.pack(f"<{count}h", *frames))
    return buf.getvalue()


class _FakeSTT(AudioTranscriber):
    provider_name = "faster_whisper"
    model_name = "base"

    def __init__(self, transcript_text: str) -> None:
        self._text = transcript_text

    def transcribe(self, audio_path: Path | str, mime_type: str = "audio/wav", language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=self._text,
            segments=[TranscriptionSegment(timestamp_label="00:00", text=self._text, start_seconds=0.0, end_seconds=1.0)],
            language="en",
            duration_seconds=1.0,
        )


class _FakeGeminiAnalysisProvider(AIProvider):
    provider_name = "gemini"

    def __init__(self) -> None:
        super().__init__(model_name="gemini-3.5-flash-lite", max_retries=0)

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "meeting_summary": {
                    "purpose": "Review launch milestones and risks.",
                    "executive_summary": "Confirmed release freeze and assigned launch tasks.",
                    "main_topics": ["Release Freeze", "QA Checklist"],
                    "key_outcomes": ["Freeze schema on Friday"],
                },
                "discussion_points": [
                    {
                        "category": "Release",
                        "topic": "Schema Freeze",
                        "summary": "Schema will be frozen on Friday.",
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
                "decisions": [
                    {
                        "decision_text": "Freeze schema on Friday.",
                        "decided_by": None,
                        "confirmation_status": "confirmed",
                        "sentence_ids": ["S001"],
                    }
                ],
                "action_items": [
                    {
                        "task_description": "Run final regression suite before Friday.",
                        "owner": None,
                        "deadline": "2026-12-25",
                        "priority": "high",
                        "discussion_context": "Launch gate.",
                        "sentence_ids": ["S001"],
                    }
                ],
                "unresolved_points": [
                    {
                        "issue_type": "needs_followup",
                        "description": "Confirm cloud staging budget.",
                        "reason_unresolved": "Pending finance review.",
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
                "risks_and_dependencies": [
                    {
                        "item_type": "risk",
                        "description": "Late schema edits could delay release.",
                        "impact_level": "medium",
                        "related_action_ids": ["AI-01"],
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
            }
        )


class TestPhase8Workflows(unittest.TestCase):
    """End-to-end integration tests for Workflows A–E."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="meetmind_p8_"))
        self.db_path = self.tmpdir / "p8.db"
        self.backup_dir = self.tmpdir / "backups"
        self.rec_dir = self.tmpdir / "recordings"
        self.vid_dir = self.tmpdir / "videos"
        self.rec_dir.mkdir(parents=True)
        self.vid_dir.mkdir(parents=True)
        init_database(self.db_path)

        self._orig_rec = config.RECORDINGS_DIR
        self._orig_vid = config.VIDEOS_DIR
        config.RECORDINGS_DIR = self.rec_dir
        config.VIDEOS_DIR = self.vid_dir

    def tearDown(self) -> None:
        config.RECORDINGS_DIR = self._orig_rec
        config.VIDEOS_DIR = self._orig_vid
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_workflow_a_audio_meeting_e2e_and_csv_export(self) -> None:
        wav = _make_wav_bytes(duration_sec=0.8, amp=0.5)
        sig = analyze_audio_signal(wav, filename="sync.wav", mime_type="audio/wav")
        self.assertIsNotNone(sig)
        self.assertFalse(sig["is_digital_zero"])

        save_res = save_audio_meeting(
            title="Workflow A Audio Sync",
            meeting_date="2026-12-23",
            raw_bytes=wav,
            original_filename="sync.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(save_res.ok, save_res.message)
        mid = int(save_res.data["meeting_id"])

        tr_res = transcribe_and_save_meeting(
            meeting_id=mid,
            stt_provider_name="faster_whisper",
            transcriber=_FakeSTT("[00:00] Freeze schema on Friday and run final regression suite before Friday."),
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(tr_res.ok, tr_res.message)

        an_res = start_meeting_analysis(
            meeting_id=mid,
            provider=_FakeGeminiAnalysisProvider(),
            db_path=self.db_path,
        )
        self.assertTrue(an_res.ok, an_res.message)

        # Verify History, Details, Evaluation & CSV Export
        hist = list_meetings(search_query="regression suite", db_path=self.db_path)
        self.assertEqual([m["id"] for m in hist], [mid])
        details = get_meeting_details(mid, db_path=self.db_path)
        self.assertEqual(len(details["decisions"]), 1)
        self.assertEqual(len(details["action_items"]), 1)
        bundle = get_meeting_analysis(mid, db_path=self.db_path)
        self.assertEqual(len(bundle["unresolved_points"]), 1)
        self.assertEqual(len(bundle["risks_dependencies"]), 1)

        csv_bytes = generate_action_items_csv_bytes(list_action_items(db_path=self.db_path))
        rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][3], "Unassigned")

    def test_workflow_b_video_meeting_e2e(self) -> None:
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
        v_res = save_video_meeting(
            title="Workflow B Video Review",
            meeting_date="2026-12-23",
            raw_bytes=fake_mp4,
            original_filename="review.mp4",
            mime_type="video/mp4",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        self.assertTrue(v_res.ok, v_res.message)
        mid = int(v_res.data["meeting_id"])

        # Save an extracted WAV via the real secure storage helper
        from database import update_meeting_media_status
        from utils.audio_storage import save_audio_bytes

        wav = _make_wav_bytes(duration_sec=0.8, amp=0.5)
        audio_meta = save_audio_bytes(
            raw_bytes=wav,
            original_filename="extracted_review.wav",
            mime_type="audio/wav",
            input_source="video_upload",
            recordings_dir=self.rec_dir,
        )
        update_meeting_media_status(
            meeting_id=mid,
            transcription_status="audio_ready",
            extracted_audio_meta=audio_meta,
            db_path=self.db_path,
        )
        tr = transcribe_and_save_meeting(
            meeting_id=mid,
            stt_provider_name="faster_whisper",
            transcriber=_FakeSTT("[00:00] Confirm video deployment checklist."),
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(tr.ok, tr.message)
        an = start_meeting_analysis(
            meeting_id=mid,
            provider=_FakeGeminiAnalysisProvider(),
            db_path=self.db_path,
        )
        self.assertTrue(an.ok, an.message)
        self.assertEqual(get_meeting_details(mid, db_path=self.db_path)["meeting"]["status"], "analyzed")

    def test_workflow_c_silent_audio_is_never_treated_as_speech(self) -> None:
        silent_wav = _make_wav_bytes(duration_sec=1.0, amp=0.0)
        sig = analyze_audio_signal(silent_wav, filename="silent.wav", mime_type="audio/wav")
        self.assertIsNotNone(sig)
        self.assertTrue(sig["is_digital_zero"])
        self.assertTrue(sig["is_silent"])
        self.assertEqual(sig["peak_ratio"], 0.0)

    def test_workflow_d_action_items_persistence_and_evaluation_e(self) -> None:
        # Seed one meeting & run Workflow E evaluation check alongside Workflow D CRUD
        wav = _make_wav_bytes(duration_sec=0.6, amp=0.4)
        save_res = save_audio_meeting(
            title="Workflow DE Meeting",
            meeting_date="2026-12-23",
            raw_bytes=wav,
            original_filename="de.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(save_res.ok, save_res.message)
        mid = int(save_res.data["meeting_id"])
        tr_res = transcribe_and_save_meeting(
            meeting_id=mid,
            stt_provider_name="faster_whisper",
            transcriber=_FakeSTT("[00:00] Freeze schema on Friday."),
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(tr_res.ok, tr_res.message)
        an_res = start_meeting_analysis(meeting_id=mid, provider=_FakeGeminiAnalysisProvider(), db_path=self.db_path)
        self.assertTrue(an_res.ok, an_res.message)

        # Workflow D: Create -> Edit -> Complete -> Verify Dashboard Snapshot (simulated restart)
        tid = create_action_item(
            meeting_id=mid,
            task_description="Draft deployment runbook",
            owner_name="Priya",
            deadline="2026-12-26",
            priority="critical",
            completion_status="open",
            db_path=self.db_path,
        )
        update_action_item(
            action_item_id=tid,
            task_description="Finalize deployment runbook",
            owner_name="Priya Verma",
            deadline="2026-12-27",
            priority="critical",
            completion_status="in_progress",
            db_path=self.db_path,
        )
        update_action_item_status(tid, "completed", db_path=self.db_path)

        snap = get_dashboard_snapshot(db_path=self.db_path)
        self.assertEqual(snap["metrics"]["completed_tasks"], 1)
        self.assertEqual(snap["metrics"]["pending_action_items"], 1)

        # Workflow E: Evaluation uses real data + flags missing owner on AI-extracted task
        eval_summary = evaluate_workspace_analyses(list_all_meeting_analyses(db_path=self.db_path))
        self.assertEqual(eval_summary["analyzed_count"], 1)
        self.assertEqual(len(eval_summary["missing_owner_items"]), 1)
        self.assertEqual(compute_prf1(9, 1, 2).precision, 0.9)

    def test_backup_validate_and_restore_disposable_db(self) -> None:
        wav = _make_wav_bytes(duration_sec=0.5, amp=0.4)
        save_bak = save_audio_meeting(
            title="Backup Target Meeting",
            meeting_date="2026-12-23",
            raw_bytes=wav,
            original_filename="b.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(save_bak.ok, save_bak.message)
        mid = int(save_bak.data["meeting_id"])
        bak = create_backup(db_path=self.db_path, backup_dir=self.backup_dir, label="unit")
        self.assertEqual(bak["meeting_count"], 1)
        self.assertEqual(len(list_backups(self.backup_dir)), 1)

        # Reject invalid bytes
        self.assertFalse(validate_backup_bytes(b"not a database").valid)
        self.assertFalse(validate_backup_file(self.tmpdir / "missing.db").valid)

        # Delete meeting from disposable live DB, then restore from backup
        self.assertTrue(delete_meeting(mid, db_path=self.db_path))
        self.assertEqual(len(list_meetings(db_path=self.db_path)), 0)

        res = restore_backup(
            bak["path"],
            target_db_path=self.db_path,
            backup_dir=self.backup_dir,
            create_safety_backup=True,
        )
        self.assertIsNotNone(res["safety_backup"])
        self.assertEqual(res["meeting_count"], 1)
        self.assertEqual(len(list_meetings(db_path=self.db_path)), 1)


class TestPhase8SecurityAndReliability(unittest.TestCase):
    """Security audit, Gemini HTTP error handling, path safety, and UI navigation tests."""

    def test_gemini_http_error_codes_and_secret_redaction(self) -> None:
        fake_key = "AIzaSyTESTSECRETKEY1234567890"
        provider = GeminiProvider(api_key=fake_key, model_name="gemini-3.5-flash-lite", max_retries=0)

        for code in (400, 401, 403, 404, 429, 500):
            mock_resp = MagicMock()
            mock_resp.status_code = code
            mock_resp.json.return_value = {"error": {"message": f"Error referencing key {fake_key}"}}
            mock_resp.text = f"Error {fake_key}"
            with patch("modules.ai_provider.requests.post", return_value=mock_resp):
                with self.assertRaises(AIProviderError) as ctx:
                    provider.generate_json("sys", "user")
                self.assertEqual(ctx.exception.status_code, code)
                self.assertNotIn(fake_key, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))

        self.assertNotIn("sk-1234567890abcdefghijklmnop", _redact_secrets("bad key sk-1234567890abcdefghijklmnop"))

    def test_path_traversal_gitignore_sql_injection_and_no_hardcoded_keys(self) -> None:
        self.assertIsNone(resolve_safe_backup_path("../../etc/passwd.db"))
        self.assertIsNone(resolve_safe_backup_path("..\\secret.db"))

        gitignore = (config.BASE_DIR / ".gitignore").read_text(encoding="utf-8")
        for token in (".env", ".venv/", "data/", "*.db"):
            self.assertIn(token, gitignore)

        # Scan Python source files for accidentally hardcoded Google/OpenAI API keys
        key_pat = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|sk-[0-9A-Za-z]{32,}")
        for folder in ("database", "modules", "services", "utils", "ui"):
            for py_file in (config.BASE_DIR / folder).rglob("*.py"):
                self.assertIsNone(
                    key_pat.search(py_file.read_text(encoding="utf-8")),
                    msg=f"Potential hardcoded API key found in {py_file}",
                )

        # Parameterized SQL search neutralizes injection strings
        tmp = Path(tempfile.mkdtemp(prefix="meetmind_sqli_"))
        try:
            db = tmp / "sqli.db"
            init_database(db)
            rows = list_meetings(search_query="'; DROP TABLE meetings; --", db_path=db)
            self.assertEqual(rows, [])
            self.assertTrue(validate_backup_file(db).valid)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_nav_pages_unique_and_all_pages_render(self) -> None:
        from streamlit.testing.v1 import AppTest

        page_names = [p[0] for p in NAV_PAGES]
        self.assertEqual(len(page_names), len(set(page_names)), "Duplicate sidebar navigation entries found!")

        tmp = Path(tempfile.mkdtemp(prefix="meetmind_nav_"))
        orig_db = config.DB_PATH
        orig_bak = config.BACKUPS_DIR
        try:
            config.DB_PATH = tmp / "nav.db"
            config.BACKUPS_DIR = tmp / "backups"
            init_database(config.DB_PATH)
            app_path = str(config.BASE_DIR / "app.py")
            for page_name in page_names:
                at = AppTest.from_file(app_path, default_timeout=20)
                at.session_state["current_page"] = page_name
                at.run()
                self.assertFalse(at.exception, msg=f"Page '{page_name}' crashed: {at.exception}")
        finally:
            config.DB_PATH = orig_db
            config.BACKUPS_DIR = orig_bak
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
