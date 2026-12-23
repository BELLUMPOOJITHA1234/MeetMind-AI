"""Automated security, privacy & complete-delete tests for anonymous private workspaces."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
import struct
import tempfile
import unittest
import wave

import config
from database import (
    acknowledge_reminder,
    clear_workspace_data,
    create_action_item,
    delete_action_item,
    delete_meeting,
    delete_meeting_analysis_data,
    delete_meeting_audio,
    delete_meeting_transcript,
    delete_meeting_video,
    find_meeting_by_media_hash,
    get_dashboard_snapshot,
    get_meeting_analysis,
    get_meeting_details,
    init_database,
    list_acknowledged_reminder_keys,
    list_action_items,
    list_all_meeting_analyses,
    list_decisions,
    list_meetings,
    list_risks_dependencies,
    list_unresolved_points,
    save_meeting_with_transcript,
    update_action_item,
    update_action_item_status,
    update_meeting_metadata,
)
from modules.ai_provider import AIProvider
from modules.audio_transcriber import AudioTranscriber, TranscriptionResult, TranscriptionSegment
from modules.evaluation import evaluate_workspace_analyses
from modules.transcript_processor import process_transcript
from services.analysis_service import (
    extract_audio_for_meeting,
    get_analysis_status,
    get_complete_meeting_analysis,
    get_meeting_action_items,
    get_meeting_decisions,
    get_meeting_unresolved_points,
    save_audio_meeting,
    save_video_meeting,
    start_meeting_analysis,
    transcribe_and_save_meeting,
)
from utils.audio_storage import resolve_safe_audio_path, resolve_safe_video_path
from utils.rate_limiter import check_and_consume, get_workspace_usage_summary, reset_rate_limits
from utils.workspace import (
    get_workspace_signing_secret,
    mint_workspace_token,
    verify_workspace_token,
)


def _make_wav_bytes(duration_sec: float = 0.6, rate: int = 16000, freq: float = 440.0) -> bytes:
    buf = io.BytesIO()
    count = int(duration_sec * rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = [int(0.4 * math.sin(2.0 * math.pi * freq * i / rate) * 32767) for i in range(count)]
        wf.writeframes(struct.pack(f"<{count}h", *frames))
    return buf.getvalue()


def _make_mp4_bytes(tag: bytes = b"A") -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + tag * 64


class _StubSTT(AudioTranscriber):
    provider_name = "faster_whisper"
    model_name = "base"

    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, audio_path: Path | str, mime_type: str = "audio/wav", language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=self._text,
            segments=[TranscriptionSegment(timestamp_label="00:00", text=self._text, start_seconds=0.0, end_seconds=1.0)],
            language="en",
            duration_seconds=1.0,
        )


class _StubAI(AIProvider):
    provider_name = "gemini"

    def __init__(self, label: str) -> None:
        super().__init__(model_name="gemini-3.5-flash-lite", max_retries=0)
        self._label = label

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "meeting_summary": {
                    "purpose": f"Purpose for {self._label}",
                    "executive_summary": f"Confidential summary for {self._label}.",
                    "main_topics": [f"Topic {self._label}"],
                    "key_outcomes": [f"Outcome {self._label}"],
                },
                "discussion_points": [
                    {
                        "category": "Strategy",
                        "topic": f"Secret {self._label}",
                        "summary": f"Discussion strictly for {self._label}.",
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
                "decisions": [
                    {
                        "decision_text": f"Decision for {self._label}.",
                        "decided_by": None,
                        "confirmation_status": "confirmed",
                        "sentence_ids": ["S001"],
                    }
                ],
                "action_items": [
                    {
                        "task_description": f"Task for {self._label}.",
                        "owner": f"Owner {self._label}",
                        "deadline": "2026-12-30",
                        "priority": "high",
                        "discussion_context": f"Context {self._label}",
                        "sentence_ids": ["S001"],
                    }
                ],
                "unresolved_points": [
                    {
                        "issue_type": "needs_followup",
                        "description": f"Open question for {self._label}.",
                        "reason_unresolved": "Pending review.",
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
                "risks_and_dependencies": [
                    {
                        "item_type": "risk",
                        "description": f"Risk for {self._label}.",
                        "impact_level": "medium",
                        "related_action_ids": ["AI-01"],
                        "speaker": None,
                        "sentence_ids": ["S001"],
                    }
                ],
            }
        )


class TestAnonymousWorkspaceTokens(unittest.TestCase):
    """Verify cryptographic token minting, verification, tamper rejection, and restart persistence."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="meetmind_wstok_"))
        self.secret_path = self.tmpdir / ".workspace_secret"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_mint_verify_and_restart_persistence(self) -> None:
        secret1 = get_workspace_signing_secret(secret_path=self.secret_path)
        tok_a, ws_a = mint_workspace_token(secret=secret1)
        tok_b, ws_b = mint_workspace_token(secret=secret1)

        self.assertNotEqual(tok_a, tok_b)
        self.assertNotEqual(ws_a, ws_b)
        self.assertTrue(ws_a.startswith("ws_"))
        self.assertEqual(verify_workspace_token(tok_a, secret=secret1), ws_a)
        self.assertEqual(verify_workspace_token(tok_b, secret=secret1), ws_b)

        # Simulate server restart by re-reading persisted secret from disk
        secret2 = get_workspace_signing_secret(secret_path=self.secret_path)
        self.assertEqual(secret1, secret2)
        self.assertEqual(verify_workspace_token(tok_a, secret=secret2), ws_a)
        self.assertEqual(verify_workspace_token(tok_b, secret=secret2), ws_b)

    def test_tampered_or_forged_tokens_are_rejected(self) -> None:
        secret = get_workspace_signing_secret(secret_path=self.secret_path)
        wrong_secret = b"X" * 32
        tok_a, ws_a = mint_workspace_token(secret=secret)

        # Flip one character in signature
        tampered = tok_a[:-1] + ("A" if tok_a[-1] != "A" else "B")
        self.assertIsNone(verify_workspace_token(tampered, secret=secret))
        # Direct raw workspace_id supplied by browser MUST be rejected
        self.assertIsNone(verify_workspace_token(ws_a, secret=secret))
        # Token signed with a different secret MUST be rejected
        self.assertIsNone(verify_workspace_token(tok_a, secret=wrong_secret))
        # Empty/malformed/wrong-version tokens
        for bad in ("", "v2.abc.def", "invalid", "v1.onlytwo", None):
            self.assertIsNone(verify_workspace_token(bad, secret=secret))


class TestCrossWorkspaceIsolationAndDeletes(unittest.TestCase):
    """Test two independent anonymous workspaces (Person A vs Person B) across every feature."""

    def setUp(self) -> None:
        reset_rate_limits()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="meetmind_iso_"))
        self.db_path = self.tmpdir / "iso.db"
        self.rec_dir = self.tmpdir / "recordings"
        self.vid_dir = self.tmpdir / "videos"
        self.rec_dir.mkdir(parents=True)
        self.vid_dir.mkdir(parents=True)
        init_database(self.db_path)

        self._orig_rec = config.RECORDINGS_DIR
        self._orig_vid = config.VIDEOS_DIR
        config.RECORDINGS_DIR = self.rec_dir
        config.VIDEOS_DIR = self.vid_dir

        secret = b"S" * 32
        _, self.ws_a = mint_workspace_token(secret=secret)
        _, self.ws_b = mint_workspace_token(secret=secret)

        # Person A: audio + video + transcript + full AI analysis + manual action item
        self.wav_a = _make_wav_bytes(freq=440.0)
        res_a = save_audio_meeting(
            title="Alpha Private Strategy",
            meeting_date="2026-12-23",
            raw_bytes=self.wav_a,
            original_filename="alpha.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            workspace_id=self.ws_a,
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(res_a.ok, res_a.message)
        self.mid_a = int(res_a.data["meeting_id"])
        self.audio_path_a = resolve_safe_audio_path(res_a.data["audio_file_path"], recordings_dir=self.rec_dir)
        transcribe_and_save_meeting(
            meeting_id=self.mid_a,
            transcriber=_StubSTT("[00:00] Alpha confidential launch plan secretword_alpha."),
            workspace_id=self.ws_a,
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        start_meeting_analysis(
            meeting_id=self.mid_a,
            provider=_StubAI("ALPHA"),
            workspace_id=self.ws_a,
            db_path=self.db_path,
        )
        self.task_a = create_action_item(
            meeting_id=self.mid_a,
            task_description="Alpha manual secret task",
            owner_name="Alice",
            deadline="2026-12-29",
            priority="critical",
            workspace_id=self.ws_a,
            db_path=self.db_path,
        )

        # Person A also uploads a video meeting
        self.vid_a = save_video_meeting(
            title="Alpha Board Video",
            meeting_date="2026-12-23",
            raw_bytes=_make_mp4_bytes(b"A"),
            original_filename="alpha_board.mp4",
            mime_type="video/mp4",
            workspace_id=self.ws_a,
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        self.vid_mid_a = int(self.vid_a.data["meeting_id"])
        self.video_path_a = resolve_safe_video_path(self.vid_a.data["video_file_path"], videos_dir=self.vid_dir)

        # Person B: separate audio + full AI analysis + identical audio bytes MUST NOT collide across workspaces
        res_b = save_audio_meeting(
            title="Beta Private Roadmap",
            meeting_date="2026-12-23",
            raw_bytes=self.wav_a,  # same bytes as Person A — cross-workspace duplicate check must NOT leak A!
            original_filename="beta.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            workspace_id=self.ws_b,
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(res_b.ok, f"Person B should NOT be blocked by Person A's audio hash: {res_b.message}")
        self.mid_b = int(res_b.data["meeting_id"])
        self.audio_path_b = resolve_safe_audio_path(res_b.data["audio_file_path"], recordings_dir=self.rec_dir)
        transcribe_and_save_meeting(
            meeting_id=self.mid_b,
            transcriber=_StubSTT("[00:00] Beta confidential roadmap secretword_beta."),
            workspace_id=self.ws_b,
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        start_meeting_analysis(
            meeting_id=self.mid_b,
            provider=_StubAI("BETA"),
            workspace_id=self.ws_b,
            db_path=self.db_path,
        )

    def tearDown(self) -> None:
        config.RECORDINGS_DIR = self._orig_rec
        config.VIDEOS_DIR = self._orig_vid
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_read_isolation_across_every_feature(self) -> None:
        # Dashboard
        snap_a = get_dashboard_snapshot(workspace_id=self.ws_a, db_path=self.db_path)
        snap_b = get_dashboard_snapshot(workspace_id=self.ws_b, db_path=self.db_path)
        self.assertEqual(snap_a["metrics"]["total_meetings"], 2)
        self.assertEqual(snap_b["metrics"]["total_meetings"], 1)
        self.assertEqual(snap_a["metrics"]["total_action_items"], 2)
        self.assertEqual(snap_b["metrics"]["total_action_items"], 1)

        # Meeting History & Search
        list_a = list_meetings(workspace_id=self.ws_a, db_path=self.db_path)
        list_b = list_meetings(workspace_id=self.ws_b, db_path=self.db_path)
        self.assertEqual({m["id"] for m in list_a}, {self.mid_a, self.vid_mid_a})
        self.assertEqual({m["id"] for m in list_b}, {self.mid_b})
        self.assertEqual(list_meetings(search_query="secretword_beta", workspace_id=self.ws_a, db_path=self.db_path), [])
        self.assertEqual(list_meetings(search_query="secretword_alpha", workspace_id=self.ws_b, db_path=self.db_path), [])

        # Direct ID access denied (returns None / 404)
        self.assertIsNone(get_meeting_details(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertIsNone(get_meeting_details(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertIsNone(get_meeting_analysis(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertFalse(get_analysis_status(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path).ok)
        self.assertFalse(get_complete_meeting_analysis(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path).ok)
        self.assertFalse(get_meeting_action_items(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path).ok)
        self.assertFalse(get_meeting_decisions(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path).ok)
        self.assertFalse(get_meeting_unresolved_points(self.mid_b, workspace_id=self.ws_a, db_path=self.db_path).ok)

        # Child tables isolation
        self.assertEqual(len(list_decisions(workspace_id=self.ws_a, db_path=self.db_path)), 1)
        self.assertIn("ALPHA", list_decisions(workspace_id=self.ws_a, db_path=self.db_path)[0]["decision_text"])
        self.assertIn("BETA", list_decisions(workspace_id=self.ws_b, db_path=self.db_path)[0]["decision_text"])
        self.assertIn("ALPHA", list_unresolved_points(workspace_id=self.ws_a, db_path=self.db_path)[0]["description"])
        self.assertIn("BETA", list_risks_dependencies(workspace_id=self.ws_b, db_path=self.db_path)[0]["description"])

        # Action items & Evaluation isolation
        actions_b = list_action_items(workspace_id=self.ws_b, db_path=self.db_path)
        self.assertTrue(all("BETA" in a["task_description"] for a in actions_b))
        eval_b = evaluate_workspace_analyses(list_all_meeting_analyses(workspace_id=self.ws_b, db_path=self.db_path))
        self.assertEqual(eval_b["total_meetings"], 1)
        self.assertEqual(eval_b["analyzed_count"], 1)

    def test_cross_workspace_mutations_and_deletes_are_blocked(self) -> None:
        # Person B attempts every mutating/delete operation against Person A's records
        self.assertFalse(update_meeting_metadata(self.mid_a, "Hacked", "2026-12-23", workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(update_action_item(self.task_a, "Hacked", "Eve", "2026-12-31", "low", "completed", workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(update_action_item_status(self.task_a, "completed", workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_action_item(self.task_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(acknowledge_reminder(self.task_a, "overdue", "2026-12-20", workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_meeting_audio(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_meeting_video(self.vid_mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_meeting_analysis_data(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_meeting_transcript(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(delete_meeting(self.mid_a, workspace_id=self.ws_b, db_path=self.db_path))
        self.assertFalse(extract_audio_for_meeting(self.vid_mid_a, workspace_id=self.ws_b, db_path=self.db_path, videos_dir=self.vid_dir, recordings_dir=self.rec_dir).ok)
        self.assertFalse(transcribe_and_save_meeting(self.mid_a, transcriber=_StubSTT("hacked"), workspace_id=self.ws_b, db_path=self.db_path, recordings_dir=self.rec_dir).ok)
        self.assertFalse(start_meeting_analysis(self.mid_a, force_retry=True, provider=_StubAI("HACKED"), workspace_id=self.ws_b, db_path=self.db_path).ok)

        # Confirm Person A's data & files are 100% untouched
        self.assertIsNotNone(get_meeting_details(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertTrue(self.audio_path_a.is_file())
        self.assertTrue(self.video_path_a.is_file())
        self.assertEqual(list_acknowledged_reminder_keys(workspace_id=self.ws_a, db_path=self.db_path), set())

    def test_owner_granular_deletes_and_clear_workspace(self) -> None:
        # Delete Person A's audio file only -> video & meeting stay intact
        self.assertTrue(delete_meeting_audio(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertFalse(self.audio_path_a.exists())
        self.assertTrue(self.audio_path_b.is_file())  # Person B's separate copy untouched
        self.assertIsNone(get_meeting_details(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path)["meeting"]["audio_file_path"])

        # Delete Person A's video file only -> video meeting metadata stays intact
        self.assertTrue(delete_meeting_video(self.vid_mid_a, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertFalse(self.video_path_a.exists())

        # Delete individual action item for Person A
        self.assertTrue(delete_action_item(self.task_a, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertEqual(len(list_action_items(meeting_id=self.mid_a, workspace_id=self.ws_a, db_path=self.db_path)), 1)

        # Delete analysis only (transcript remains!)
        self.assertTrue(delete_meeting_analysis_data(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path))
        det = get_meeting_details(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path)
        self.assertGreater(len(det["transcripts"]), 0)
        self.assertEqual(len(det["decisions"]), 0)

        # Delete transcript
        self.assertTrue(delete_meeting_transcript(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path))
        self.assertEqual(len(get_meeting_details(self.mid_a, workspace_id=self.ws_a, db_path=self.db_path)["transcripts"]), 0)

        # Clear Person A's entire workspace -> Person B is 100% preserved!
        cleared = clear_workspace_data(self.ws_a, db_path=self.db_path)
        self.assertEqual(cleared["deleted_meetings"], 2)
        self.assertEqual(list_meetings(workspace_id=self.ws_a, db_path=self.db_path), [])
        self.assertEqual(len(list_meetings(workspace_id=self.ws_b, db_path=self.db_path)), 1)
        self.assertTrue(self.audio_path_b.is_file())


class TestRateLimitsAdminGuardAndMigrationCopy(unittest.TestCase):
    """Verify rate limiting, admin backup restriction, and real-DB copy migration."""

    def tearDown(self) -> None:
        reset_rate_limits()

    def test_per_workspace_rate_limiter_isolates_visitors(self) -> None:
        orig_limit = config.AI_MAX_CALLS_PER_HOUR
        orig_global = config.AI_GLOBAL_MAX_PER_HOUR
        try:
            config.AI_MAX_CALLS_PER_HOUR = 2
            config.AI_GLOBAL_MAX_PER_HOUR = 10
            self.assertTrue(check_and_consume("ai", "ws_one")[0])
            self.assertTrue(check_and_consume("ai", "ws_one")[0])
            ok3, msg3 = check_and_consume("ai", "ws_one")
            self.assertFalse(ok3)
            self.assertIn("Rate limit", msg3 or "")
            # Another visitor is NOT blocked by ws_one's quota
            self.assertTrue(check_and_consume("ai", "ws_two")[0])
            self.assertEqual(get_workspace_usage_summary("ws_one")["ai"]["hour_used"], 2)
        finally:
            config.AI_MAX_CALLS_PER_HOUR = orig_limit
            config.AI_GLOBAL_MAX_PER_HOUR = orig_global

    def test_admin_backup_disabled_by_default_and_no_password_gate(self) -> None:
        self.assertFalse(config.ENABLE_ADMIN_BACKUP)
        self.assertFalse(hasattr(config, "MEETMIND_ACCESS_PASSWORD"))
        app_src = (config.BASE_DIR / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("MEETMIND_ACCESS_PASSWORD", app_src)

    def test_non_destructive_migration_on_real_db_copy(self) -> None:
        if not config.DB_PATH.is_file():
            self.skipTest("No data/meetmind.db present")
        tmp = Path(tempfile.mkdtemp(prefix="meetmind_p9mig_"))
        try:
            db_copy = tmp / "real_copy.db"
            shutil.copy2(config.DB_PATH, db_copy)
            init_database(db_copy)

            conn = sqlite3.connect(str(db_copy))
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            cols = {r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()}
            m_count = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
            valid_ws_count = conn.execute(
                "SELECT COUNT(*) FROM meetings WHERE workspace_id = 'legacy_local' OR workspace_id LIKE 'ws_%'"
            ).fetchone()[0]
            a_count = conn.execute("SELECT COUNT(*) FROM meeting_analyses").fetchone()[0]
            t_count = conn.execute("SELECT COUNT(*) FROM action_items").fetchone()[0]
            fk_errs = len(conn.execute("PRAGMA foreign_key_check").fetchall())
            conn.close()

            self.assertEqual(len(tables), 8)
            self.assertIn("workspace_id", cols)
            self.assertEqual(m_count, valid_ws_count)
            self.assertEqual(fk_errs, 0)
            self.assertGreaterEqual(m_count, 1)
            self.assertGreaterEqual(a_count, 1)
            self.assertGreaterEqual(t_count, 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
