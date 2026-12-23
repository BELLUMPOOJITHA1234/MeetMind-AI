"""Automated tests for MeetMind AI Phase 5: Audio & Video Upload Integration."""

import io
import math
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

import config
from database import (
    delete_meeting,
    get_meeting_details,
    init_database,
    list_meetings,
)
from modules.ai_provider import AIProviderError
from modules.audio_transcriber import (
    AudioTranscriptionError,
    FasterWhisperTranscriber,
    GeminiAudioTranscriber,
    TranscriptionResult,
    TranscriptionSegment,
    format_segments_as_transcript,
)
from modules.video_processor import VideoProcessingError, extract_audio_from_video
from services.analysis_service import (
    extract_audio_for_meeting,
    save_audio_meeting,
    save_video_meeting,
    transcribe_and_save_meeting,
)
from utils.audio_storage import (
    AudioValidationError,
    resolve_safe_audio_path,
    resolve_safe_video_path,
    validate_audio_bytes,
    validate_video_bytes,
)


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [int(7000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_frames)]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


def _make_mp3_bytes() -> bytes:
    """Minimal syntactically valid ID3v2-tagged MP3 header payload for validation tests."""
    return b"ID3\x03\x00\x00\x00\x00\x00\x0f" + b"\xff\xfb\x90\x00" + (b"\x00" * 64)


def _make_mp4_bytes() -> bytes:
    """Minimal ISO BMFF MP4 container header payload for validation tests."""
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + (b"\x00" * 64)


class TestPhase5MediaUpload(unittest.TestCase):
    """Covers all 18 Phase 5 audio/video upload, extraction, STT, DB, and cleanup scenarios."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="meetmind_p5_"))
        self.db_path = self.tmp_dir / "phase5_test.db"
        self.rec_dir = self.tmp_dir / "recordings"
        self.vid_dir = self.tmp_dir / "videos"
        self.old_rec_dir = config.RECORDINGS_DIR
        self.old_vid_dir = config.VIDEOS_DIR
        config.RECORDINGS_DIR = self.rec_dir
        config.VIDEOS_DIR = self.vid_dir
        init_database(self.db_path)

    def tearDown(self) -> None:
        config.RECORDINGS_DIR = self.old_rec_dir
        config.VIDEOS_DIR = self.old_vid_dir
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1. Valid MP3 upload
    def test_01_valid_mp3_upload(self) -> None:
        resp = save_audio_meeting(
            title="MP3 Sync",
            meeting_date="2026-12-23",
            raw_bytes=_make_mp3_bytes(),
            original_filename="sync.mp3",
            mime_type="audio/mpeg",
            input_source="audio_upload",
            participants="Aarav, Priya",
            description="Weekly check-in",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(resp.ok)
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.data["audio_mime_type"], "audio/mpeg")
        self.assertEqual(resp.data["input_source"], "audio_upload")

    # 2. Valid WAV upload
    def test_02_valid_wav_upload(self) -> None:
        resp = save_audio_meeting(
            title="WAV Sync",
            meeting_date="2026-12-23",
            raw_bytes=_make_wav_bytes(0.5),
            original_filename="sync.wav",
            mime_type="audio/wav",
            input_source="audio_upload",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(resp.ok)
        self.assertAlmostEqual(resp.data["audio_duration_seconds"], 0.5, places=1)

    # 3. Valid MP4 upload + duplicate detection
    def test_03_valid_mp4_upload_and_duplicate_guard(self) -> None:
        mp4 = _make_mp4_bytes()
        resp = save_video_meeting(
            title="MP4 Townhall",
            meeting_date="2026-12-23",
            raw_bytes=mp4,
            original_filename="townhall.mp4",
            mime_type="video/mp4",
            participants="Team Alpha",
            description="Quarterly review",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        self.assertTrue(resp.ok)
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.data["video_mime_type"], "video/mp4")

        dup_resp = save_video_meeting(
            title="MP4 Townhall Copy",
            meeting_date="2026-12-23",
            raw_bytes=mp4,
            original_filename="townhall_dup.mp4",
            mime_type="video/mp4",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        self.assertFalse(dup_resp.ok)
        self.assertEqual(dup_resp.status_code, 409)

        allow_resp = save_video_meeting(
            title="MP4 Townhall Copy",
            meeting_date="2026-12-23",
            raw_bytes=mp4,
            original_filename="townhall_dup.mp4",
            mime_type="video/mp4",
            allow_duplicate=True,
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        self.assertTrue(allow_resp.ok)

    # 4. Invalid extensions, 5. Empty files, 6. Oversized files, 7. Corrupted audio, 8. Corrupted video
    def test_04_to_08_validation_edge_cases(self) -> None:
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(_make_wav_bytes(), filename="bad.flac")
        with self.assertRaises(AudioValidationError):
            validate_video_bytes(_make_mp4_bytes(), filename="bad.avi")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(b"", filename="empty.mp3")
        with self.assertRaises(AudioValidationError):
            validate_video_bytes(b"", filename="empty.mp4")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(_make_wav_bytes(1.0), filename="big.wav", max_bytes=100)
        with self.assertRaises(AudioValidationError):
            validate_video_bytes(_make_mp4_bytes(), filename="big.mp4", max_bytes=20)
        # Corrupted audio + MIME mismatch
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(b"CORRUPT GARBAGE BYTES", filename="broken.mp3")
        with self.assertRaises(AudioValidationError):
            validate_audio_bytes(_make_wav_bytes(), filename="note.wav", mime_type="image/png")
        # Corrupted video
        with self.assertRaises(AudioValidationError):
            validate_video_bytes(b"NOT A REAL MP4 CONTAINER", filename="broken.mp4")

    # 9. Video without audio track
    def test_09_video_without_audio_track(self) -> None:
        vid_path = self.tmp_dir / "silent_vid.mp4"
        vid_path.write_bytes(_make_mp4_bytes())
        with (
            patch("modules.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
            patch(
                "modules.video_processor.probe_media_file",
                return_value={"probed": True, "has_audio_stream": False, "has_video_stream": True},
            ),
        ):
            with self.assertRaises(VideoProcessingError) as ctx:
                extract_audio_from_video(vid_path, output_dir=self.rec_dir)
            self.assertEqual(ctx.exception.code, "no_audio_track")

    # 10. FFmpeg unavailable
    def test_10_ffmpeg_unavailable(self) -> None:
        resp = save_video_meeting(
            title="No FFmpeg Video",
            meeting_date="2026-12-23",
            raw_bytes=_make_mp4_bytes(),
            original_filename="demo.mp4",
            mime_type="video/mp4",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        mid = int(resp.data["meeting_id"])
        with patch("modules.video_processor.find_ffmpeg_binary", return_value=None):
            ext = extract_audio_for_meeting(
                mid, db_path=self.db_path, videos_dir=self.vid_dir, recordings_dir=self.rec_dir
            )
        self.assertFalse(ext.ok)
        self.assertEqual(ext.data["error_code"], "ffmpeg_missing")
        self.assertEqual(ext.data["transcription_status"], "failed")
        # Original video MUST remain preserved
        details = get_meeting_details(mid, db_path=self.db_path)
        safe_v = resolve_safe_video_path(details["meeting"]["video_file_path"], videos_dir=self.vid_dir)
        self.assertTrue(safe_v is not None and safe_v.is_file())

    # 11. Audio extraction success (mocked FFmpeg subprocess)
    def test_11_audio_extraction_success_and_original_preserved(self) -> None:
        resp = save_video_meeting(
            title="Extractable Video",
            meeting_date="2026-12-23",
            raw_bytes=_make_mp4_bytes(),
            original_filename="meeting.mp4",
            mime_type="video/mp4",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        mid = int(resp.data["meeting_id"])
        wav_bytes = _make_wav_bytes(0.75)

        def _fake_run(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(wav_bytes)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            patch("modules.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
            patch("modules.video_processor.probe_media_file", return_value={"probed": True, "has_audio_stream": True}),
            patch("modules.video_processor.subprocess.run", side_effect=_fake_run),
        ):
            ext = extract_audio_for_meeting(
                mid, db_path=self.db_path, videos_dir=self.vid_dir, recordings_dir=self.rec_dir
            )
        self.assertTrue(ext.ok, ext.message)
        details = get_meeting_details(mid, db_path=self.db_path)
        m = details["meeting"]
        self.assertEqual(m["transcription_status"], "audio_ready")
        self.assertIsNotNone(m["extracted_audio_path"])
        self.assertTrue(resolve_safe_video_path(m["video_file_path"], videos_dir=self.vid_dir).is_file())
        self.assertTrue(resolve_safe_audio_path(m["extracted_audio_path"], recordings_dir=self.rec_dir).is_file())

    # 12. Audio extraction failure
    def test_12_audio_extraction_failure(self) -> None:
        vid_path = self.tmp_dir / "bad_video.mp4"
        vid_path.write_bytes(_make_mp4_bytes())
        fake_fail = subprocess.CompletedProcess(["ffmpeg"], 1, stdout="", stderr="Invalid data found when processing input")
        with (
            patch("modules.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
            patch("modules.video_processor.probe_media_file", return_value={"probed": False}),
            patch("modules.video_processor.subprocess.run", return_value=fake_fail),
        ):
            with self.assertRaises(VideoProcessingError) as ctx:
                extract_audio_from_video(vid_path, output_dir=self.rec_dir)
            self.assertEqual(ctx.exception.code, "corrupted_video")

    # 13. Gemini transcription failure
    def test_13_gemini_transcription_failure_preserves_file(self) -> None:
        wav_path = self.tmp_dir / "clip.wav"
        wav_path.write_bytes(_make_wav_bytes(0.5))

        class _FailGemini:
            model_name = "gemini-3.5-flash-lite"

            def transcribe_audio(self, **kwargs):
                raise AIProviderError("Simulated Gemini outage", status_code=503)

        tr = GeminiAudioTranscriber(gemini_provider=_FailGemini())  # type: ignore[arg-type]
        with patch("modules.audio_transcriber.isinstance", return_value=True):
            with self.assertRaises(AudioTranscriptionError):
                tr.transcribe(wav_path)
        self.assertTrue(wav_path.is_file())

    # 14. Faster-Whisper transcription (real PyAV decode + mocked WhisperModel) + corrupt audio error
    def test_14_faster_whisper_transcription_mocked(self) -> None:
        wav_path = self.tmp_dir / "fw_clip.wav"
        wav_path.write_bytes(_make_wav_bytes(0.5))

        captured: dict[str, object] = {}

        class _Seg:
            start = 1.2
            end = 3.5
            text = "Let's finalize the sprint schedule."

        class _Info:
            language = "en"
            duration = 4.0

        class _FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, audio, **kwargs):
                captured["audio"] = audio
                return iter([_Seg()]), _Info()

        fake_mod = types.ModuleType("faster_whisper")
        fake_mod.WhisperModel = _FakeWhisperModel

        with (
            patch("modules.audio_transcriber.is_faster_whisper_installed", return_value=True),
            patch.dict(sys.modules, {"faster_whisper": fake_mod}),
        ):
            res = FasterWhisperTranscriber(model_size="base").transcribe(wav_path)
        self.assertEqual(res.provider_name, "faster_whisper")
        self.assertEqual(res.language, "en")
        self.assertEqual(res.raw_transcript_text, "[00:01] Let's finalize the sprint schedule.")
        # Ensure we passed decoded float32 NumPy samples instead of raw path (avoids PyAV metadata_errors bug)
        audio_input = captured["audio"]
        self.assertFalse(isinstance(audio_input, str))
        self.assertEqual(str(getattr(audio_input, "dtype", "")), "float32")
        self.assertGreater(len(audio_input), 7000)

        # Corrupted audio raises AudioTranscriptionError cleanly (no fake transcript)
        bad_wav = self.tmp_dir / "corrupt.wav"
        bad_wav.write_bytes(b"NOT A VALID AUDIO STREAM")
        with (
            patch("modules.audio_transcriber.is_faster_whisper_installed", return_value=True),
            patch.dict(sys.modules, {"faster_whisper": fake_mod}),
        ):
            with self.assertRaises(AudioTranscriptionError):
                FasterWhisperTranscriber(model_size="base").transcribe(bad_wav)

    # 15. Retry transcription, 16. DB persistence, 17. History retrieval, 18. Cleanup on delete
    def test_15_to_18_retry_persistence_history_and_cleanup(self) -> None:
        resp = save_video_meeting(
            title="Full Lifecycle Video",
            meeting_date="2026-12-23",
            raw_bytes=_make_mp4_bytes(),
            original_filename="lifecycle.mp4",
            mime_type="video/mp4",
            participants="Aarav, Ananya",
            description="End-to-end test",
            db_path=self.db_path,
            videos_dir=self.vid_dir,
        )
        mid = int(resp.data["meeting_id"])

        def _fake_extract(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(_make_wav_bytes(0.6))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            patch("modules.video_processor.find_ffmpeg_binary", return_value="ffmpeg"),
            patch("modules.video_processor.probe_media_file", return_value={"probed": True, "has_audio_stream": True}),
            patch("modules.video_processor.subprocess.run", side_effect=_fake_extract),
        ):
            ext = extract_audio_for_meeting(
                mid, db_path=self.db_path, videos_dir=self.vid_dir, recordings_dir=self.rec_dir
            )
        self.assertTrue(ext.ok)

        class _FlakySTT:
            provider_name = "stub_stt"
            model_name = "stub-model"
            calls = 0

            def transcribe(self, audio_path, mime_type="audio/wav", language=None):
                self.calls += 1
                if self.calls == 1:
                    raise AudioTranscriptionError("Temporary STT failure", status_code=503)
                segs = [TranscriptionSegment("00:03", "We agreed on the release date.")]
                return TranscriptionResult(
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    raw_transcript_text=format_segments_as_transcript(segs),
                    segments=segs,
                    language="en",
                )

        flaky = _FlakySTT()
        # Attempt 1 fails -> video & extracted audio preserved, status='failed'
        fail_tr = transcribe_and_save_meeting(
            mid, transcriber=flaky, db_path=self.db_path, recordings_dir=self.rec_dir
        )
        self.assertFalse(fail_tr.ok)
        d_fail = get_meeting_details(mid, db_path=self.db_path)["meeting"]
        self.assertEqual(d_fail["transcription_status"], "failed")
        self.assertIsNotNone(d_fail["processing_error"])

        # Attempt 2 succeeds
        ok_tr = transcribe_and_save_meeting(
            mid, transcriber=flaky, db_path=self.db_path, recordings_dir=self.rec_dir
        )
        self.assertTrue(ok_tr.ok, ok_tr.message)
        history = list_meetings(search_query="Full Lifecycle", db_path=self.db_path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["input_source"], "video_upload")
        self.assertEqual(history[0]["transcription_status"], "completed")
        self.assertEqual(history[0]["participants"], "Aarav, Ananya")

        details = get_meeting_details(mid, db_path=self.db_path)["meeting"]
        vid_file = resolve_safe_video_path(details["video_file_path"], videos_dir=self.vid_dir)
        aud_file = resolve_safe_audio_path(details["extracted_audio_path"], recordings_dir=self.rec_dir)
        self.assertTrue(vid_file.is_file() and aud_file.is_file())

        # Deletion removes both original video AND extracted audio
        self.assertTrue(delete_meeting(mid, db_path=self.db_path))
        self.assertFalse(vid_file.exists())
        self.assertFalse(aud_file.exists())

    def test_migration_on_real_db_copy_preserves_all_existing_records(self) -> None:
        if not config.DB_PATH.is_file():
            self.skipTest("No data/meetmind.db present")
        db_copy = self.tmp_dir / "real_p5_copy.db"
        shutil.copy2(config.DB_PATH, db_copy)

        before_conn = sqlite3.connect(str(db_copy))
        before_meetings = before_conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        before_analyses = before_conn.execute("SELECT COUNT(*) FROM meeting_analyses").fetchone()[0]
        before_conn.close()

        init_database(db_copy)
        after_conn = sqlite3.connect(str(db_copy))
        after_meetings = after_conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        after_analyses = after_conn.execute("SELECT COUNT(*) FROM meeting_analyses").fetchone()[0]
        cols = {r[1] for r in after_conn.execute("PRAGMA table_info(meetings)").fetchall()}
        after_conn.close()

        self.assertEqual(after_meetings, before_meetings)
        self.assertEqual(after_analyses, before_analyses)
        for expected in ("participants", "description", "video_file_path", "extracted_audio_path", "transcription_status", "processing_error"):
            self.assertIn(expected, cols)

    def test_streamlit_upload_meeting_all_modes(self) -> None:
        old_db = config.DB_PATH
        config.DB_PATH = self.db_path
        try:
            from streamlit.testing.v1 import AppTest

            at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=30).run()
            at.button(key="nav_btn_upload_meeting").click().run()
            for mode in ("Upload Audio", "Upload Video", "Upload TXT File", "Paste Transcript"):
                at.radio(key="upload_input_mode").set_value(mode).run()
                self.assertEqual(len(at.exception), 0, f"{mode}: {[e.message for e in at.exception]}")
                self.assertEqual(len(at.error), 0, f"{mode}: {[e.value for e in at.error]}")
            at.button(key="nav_btn_meeting_history").click().run()
            self.assertEqual(len(at.exception), 0)
        finally:
            config.DB_PATH = old_db


if __name__ == "__main__":
    unittest.main()
