"""Automated tests for MeetMind AI offline & multimodal live meeting audio recording."""

import io
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import tempfile
import unittest
import wave

import config
from database import (
    delete_meeting,
    get_meeting_analysis,
    get_meeting_details,
    init_database,
)
from modules.ai_provider import AIProvider
from modules.audio_transcriber import (
    AudioTranscriber,
    AudioTranscriptionError,
    FasterWhisperTranscriber,
    GeminiAudioTranscriber,
    TranscriptionResult,
    TranscriptionSegment,
    format_segments_as_transcript,
    get_stt_provider_status,
    is_faster_whisper_installed,
)
from services.analysis_service import (
    process_recorded_meeting,
    save_audio_meeting,
    transcribe_and_save_meeting,
)
from utils.audio_storage import (
    AudioValidationError,
    analyze_wav_signal,
    delete_audio_file,
    get_wav_duration_seconds,
    resolve_safe_audio_path,
    save_audio_bytes,
    validate_audio_bytes,
)


def _make_wav_bytes(
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    amplitude: int = 8000,
) -> bytes:
    """Synthesize a valid mono 16-bit PCM WAV byte payload."""
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            sample = int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) if amplitude > 0 else 0
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class _StubTranscriber(AudioTranscriber):
    """Test-only stub transcriber (never used in production)."""

    provider_name = "stub_stt"
    model_name = "stub-whisper"

    def __init__(self, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls = 0

    def transcribe(
        self,
        audio_path: Path | str,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise AudioTranscriptionError("Simulated STT outage", status_code=503)
        segs = [
            TranscriptionSegment("00:02", "We confirmed the React frontend choice."),
            TranscriptionSegment("00:08", "Priya will share the API contract by Friday."),
        ]
        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=format_segments_as_transcript(segs),
            segments=segs,
            language="en",
            duration_seconds=1.0,
        )


class _StubGeminiAI(AIProvider):
    """Test-only AI provider stub verifying end-to-end orchestration."""

    provider_name = "gemini"

    def __init__(self) -> None:
        super().__init__(model_name="gemini-3.5-flash-lite", max_retries=0)

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        return """{
          "meeting_summary": {
            "purpose": "Confirm frontend choice and API contract.",
            "executive_summary": "The team confirmed React and assigned the API contract task.",
            "main_topics": ["Frontend", "API Contract"],
            "key_outcomes": ["React confirmed"]
          },
          "discussion_points": [],
          "decisions": [
            {
              "decision_text": "Confirmed React frontend choice.",
              "decided_by": null,
              "confirmation_status": "confirmed",
              "sentence_ids": ["S001"]
            }
          ],
          "action_items": [
            {
              "task_description": "Share the API contract.",
              "owner": "Priya",
              "deadline": "Friday",
              "priority": "High",
              "discussion_context": "Mentioned in recording.",
              "sentence_ids": ["S002"]
            }
          ],
          "unresolved_points": [],
          "risks_and_dependencies": []
        }"""


class TestAudioRecording(unittest.TestCase):
    """Test audio validation, secure storage, migration, retry, and UI integration."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="meetmind_audio_"))
        self.db_path = self.tmp_dir / "audio_test.db"
        self.rec_dir = self.tmp_dir / "recordings"
        self.old_rec_dir = config.RECORDINGS_DIR
        config.RECORDINGS_DIR = self.rec_dir
        init_database(self.db_path)

    def tearDown(self) -> None:
        config.RECORDINGS_DIR = self.old_rec_dir
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_audio_validation_and_secure_storage(self) -> None:
        wav = _make_wav_bytes(duration_sec=1.5)
        self.assertAlmostEqual(get_wav_duration_seconds(wav) or 0.0, 1.5, places=1)

        ext, mime = validate_audio_bytes(wav, filename="room_sync.wav")
        self.assertEqual((ext, mime), (".wav", "audio/wav"))

        # Reject empty, wrong extension, spoofed header, and oversized audio
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(b"", filename="empty.wav")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(wav, filename="script.exe")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(b"NOT A REAL WAV FILE AT ALL", filename="fake.wav")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(wav, filename="big.wav", max_bytes=100)

        # Save securely with UUID filename (never uses user filename on disk)
        meta = save_audio_bytes(
            wav,
            original_filename="../../evil_name.wav",
            input_source="audio_recording",
            recordings_dir=self.rec_dir,
        )
        self.assertEqual(meta["audio_filename"], "evil_name.wav")
        self.assertNotIn("evil", meta["audio_file_path"])
        self.assertEqual(len(meta["audio_sha256"]), 64)
        self.assertAlmostEqual(meta["audio_duration_seconds"], 1.5, places=1)

        # Path traversal blocked
        self.assertIsNone(resolve_safe_audio_path("../../Windows/System32/cmd.exe", recordings_dir=self.rec_dir))
        safe = resolve_safe_audio_path(meta["audio_file_path"], recordings_dir=self.rec_dir)
        self.assertIsNotNone(safe)
        self.assertTrue(safe.is_file())
        self.assertTrue(delete_audio_file(meta["audio_file_path"], recordings_dir=self.rec_dir))
        self.assertFalse(safe.exists())

    def test_non_destructive_migration_on_real_db_copy(self) -> None:
        if not config.DB_PATH.is_file():
            self.skipTest("No existing data/meetmind.db present")
        db_copy = self.tmp_dir / "real_copy.db"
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
        meeting_count = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        analysis_count = conn.execute("SELECT COUNT(*) FROM meeting_analyses").fetchone()[0]
        conn.close()

        # Still exactly 8 tables (no duplicate tables created!)
        self.assertEqual(len(tables), 8)
        self.assertIn("audio_file_path", cols)
        self.assertIn("input_source", cols)
        self.assertIn("transcription_provider", cols)
        self.assertGreaterEqual(meeting_count, 1)
        self.assertGreaterEqual(analysis_count, 1)

    def test_save_failure_retry_analyze_and_delete_cleanup(self) -> None:
        wav = _make_wav_bytes(duration_sec=1.0)
        save_resp = save_audio_meeting(
            title="Live Room Sync",
            meeting_date="2026-12-22",
            raw_bytes=wav,
            original_filename="sync.wav",
            mime_type="audio/wav",
            input_source="audio_recording",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(save_resp.ok)
        mid = int(save_resp.data["meeting_id"])
        stored_path = resolve_safe_audio_path(save_resp.data["audio_file_path"], recordings_dir=self.rec_dir)
        self.assertTrue(stored_path is not None and stored_path.is_file())

        # Attempt 1 fails STT -> recording & meeting row MUST stay preserved
        flaky_stt = _StubTranscriber(fail_first=True)
        fail_resp = transcribe_and_save_meeting(
            meeting_id=mid,
            transcriber=flaky_stt,
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertFalse(fail_resp.ok)
        self.assertTrue(stored_path.is_file())
        self.assertIsNotNone(get_meeting_details(mid, db_path=self.db_path))

        # Retry succeeds -> attaches S001/S002 with NO invented speaker names -> runs AI analysis
        full_resp = process_recorded_meeting(
            meeting_id=mid,
            analyze_immediately=True,
            transcriber=flaky_stt,
            ai_provider=_StubGeminiAI(),
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(full_resp.ok, full_resp.message)

        bundle = get_meeting_analysis(mid, db_path=self.db_path)
        self.assertEqual(len(bundle["sentences"]), 2)
        self.assertTrue(all(s["speaker_name"] is None for s in bundle["sentences"]))
        self.assertEqual(len(bundle["decisions"]), 1)
        self.assertEqual(len(bundle["action_items"]), 1)
        self.assertEqual(bundle["action_items"][0]["owner_name"], "Priya")
        self.assertEqual(bundle["action_items"][0]["sentence_ids"], ["S002"])

        # Deleting meeting deletes linked audio file cleanly
        self.assertTrue(delete_meeting(mid, db_path=self.db_path))
        self.assertFalse(stored_path.exists())

    def test_stt_provider_status_and_missing_faster_whisper_message(self) -> None:
        fw_status = get_stt_provider_status("faster_whisper")
        self.assertEqual(fw_status["selected_provider"], "faster_whisper")
        gem_status = get_stt_provider_status("gemini")
        self.assertEqual(gem_status["selected_provider"], "gemini")

        if not is_faster_whisper_installed():
            wav_path = self.tmp_dir / "sample.wav"
            wav_path.write_bytes(_make_wav_bytes(0.5))
            with self.assertRaises(AudioTranscriptionError) as ctx:
                FasterWhisperTranscriber().transcribe(wav_path)
            self.assertIn("pip install faster-whisper", str(ctx.exception))

    def test_wav_signal_diagnostics_empty_silent_and_valid(self) -> None:
        # Empty audio payload
        self.assertIsNone(analyze_wav_signal(b""))
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(b"", filename="empty.wav")

        # Exact digital-zero silent WAV (reproduces the Win/browser silence issue)
        silent_wav = _make_wav_bytes(duration_sec=2.0, sample_rate=16000, amplitude=0)
        sig_zero = analyze_wav_signal(silent_wav)
        self.assertIsNotNone(sig_zero)
        self.assertTrue(sig_zero["is_digital_zero"])
        self.assertTrue(sig_zero["is_silent"])
        self.assertEqual(sig_zero["nonzero_samples"], 0)
        self.assertEqual(sig_zero["peak_ratio"], 0.0)
        self.assertEqual(sig_zero["rms_ratio"], 0.0)
        self.assertAlmostEqual(sig_zero["duration_seconds"], 2.0, places=1)

        # Near-silent very quiet WAV
        quiet_wav = _make_wav_bytes(duration_sec=1.0, sample_rate=48000, amplitude=20)
        sig_quiet = analyze_wav_signal(quiet_wav)
        self.assertFalse(sig_quiet["is_digital_zero"])
        self.assertTrue(sig_quiet["is_silent"])

        # Valid audible native-rate 48 kHz WAV
        valid_wav = _make_wav_bytes(duration_sec=1.5, sample_rate=48000, amplitude=12000)
        sig_ok = analyze_wav_signal(valid_wav)
        self.assertIsNotNone(sig_ok)
        self.assertFalse(sig_ok["is_digital_zero"])
        self.assertFalse(sig_ok["is_silent"])
        self.assertEqual(sig_ok["sample_rate"], 48000)
        self.assertGreater(sig_ok["peak_ratio"], 0.3)
        self.assertGreater(sig_ok["rms_ratio"], 0.2)
        self.assertGreater(sig_ok["nonzero_samples"], 0)

    def test_streamlit_live_meeting_page_navigation(self) -> None:
        old_db = config.DB_PATH
        config.DB_PATH = self.db_path
        try:
            from streamlit.testing.v1 import AppTest

            at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=30).run()
            self.assertEqual(len(at.exception), 0)
            at.button(key="nav_btn_live_meeting").click().run()
            self.assertEqual(at.session_state["current_page"], "Live Meeting")
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.error), 0)
            # Default mode is the bidirectional Live Microphone Recorder (bypasses Streamlit 16 kHz bug)
            self.assertEqual(
                at.radio(key="live_audio_mode").value,
                "Live Microphone Recorder (Recommended)",
            )
            # Switch to Streamlit Built-in Mic (48 kHz) cleanly
            at.radio(key="live_audio_mode").set_value("Streamlit Built-in Mic (48 kHz)").run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.error), 0)
            # Switch to Upload Audio File mode cleanly
            at.radio(key="live_audio_mode").set_value("Upload Audio File (Long Meetings)").run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.error), 0)
            # Navigate to Meeting History cleanly
            at.button(key="nav_btn_meeting_history").click().run()
            self.assertEqual(len(at.exception), 0)
        finally:
            config.DB_PATH = old_db


if __name__ == "__main__":
    unittest.main()
