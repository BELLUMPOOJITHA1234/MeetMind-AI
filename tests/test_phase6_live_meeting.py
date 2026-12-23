"""Automated tests for Phase 6: Bidirectional Live Meeting Recording & STT."""

import base64
import io
import math
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import unittest
import wave

import config
from database import get_meeting_analysis, init_database, list_meetings
from modules.ai_provider import AIProvider
from modules.audio_transcriber import (
    AudioTranscriber,
    TranscriptionResult,
    TranscriptionSegment,
    _decode_audio_compatible,
    format_segments_as_transcript,
)
from services.analysis_service import (
    process_recorded_meeting,
    save_audio_meeting,
    transcribe_and_save_meeting,
)
from ui.components_audio_recorder import _COMPONENT_JS, decode_recorder_payload
from ui.pages.record_meeting import _is_recording_audible
from utils.audio_storage import analyze_audio_signal


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 48000, amplitude: int = 12000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amplitude > 0:
            samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_frames)]
        else:
            samples = [0] * n_frames
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


class _StubSTT(AudioTranscriber):
    provider_name = "faster_whisper"
    model_name = "base"

    def transcribe(self, audio_path, mime_type="audio/wav", language=None):
        segs = [
            TranscriptionSegment("00:00", "We decided to keep the SQLite schema."),
            TranscriptionSegment("00:05", "Review the export module next week."),
        ]
        return TranscriptionResult(
            provider_name=self.provider_name,
            model_name=self.model_name,
            raw_transcript_text=format_segments_as_transcript(segs),
            segments=segs,
            language="en",
            duration_seconds=1.0,
        )


class _StubGemini(AIProvider):
    provider_name = "gemini"

    def __init__(self):
        super().__init__(model_name="gemini-3.5-flash-lite", max_retries=0)

    def _send_request(self, system_prompt: str, user_prompt: str) -> str:
        return """{
          "meeting_summary": {
            "purpose": "Confirm database schema and export review.",
            "executive_summary": "The team decided to keep SQLite and requested an export module review.",
            "main_topics": ["Database", "Export"],
            "key_outcomes": ["Keep SQLite schema"]
          },
          "discussion_points": [],
          "decisions": [
            {
              "decision_text": "Keep the SQLite schema.",
              "decided_by": null,
              "confirmation_status": "confirmed",
              "sentence_ids": ["S001"]
            }
          ],
          "action_items": [
            {
              "task_description": "Review the export module.",
              "owner": null,
              "deadline": null,
              "priority": "Medium",
              "discussion_context": "Unassigned follow-up.",
              "sentence_ids": ["S002"]
            }
          ],
          "unresolved_points": [],
          "risks_and_dependencies": []
        }"""


class TestPhase6LiveMeeting(unittest.TestCase):
    """Verify universal signal validation, silence blocking, PyAV 19 decoder, and UI."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="meetmind_p6_"))
        self.db_path = self.tmp_dir / "p6.db"
        self.rec_dir = self.tmp_dir / "recordings"
        self.old_rec = config.RECORDINGS_DIR
        config.RECORDINGS_DIR = self.rec_dir
        init_database(self.db_path)

    def tearDown(self) -> None:
        config.RECORDINGS_DIR = self.old_rec
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_universal_signal_validation_and_audibility_guard(self) -> None:
        self.assertIsNone(analyze_audio_signal(b"", filename="empty.wav"))
        self.assertFalse(_is_recording_audible(None))

        zero_wav = _make_wav_bytes(duration_sec=2.0, sample_rate=48000, amplitude=0)
        z_sig = analyze_audio_signal(zero_wav, filename="zero.wav")
        self.assertTrue(z_sig["is_digital_zero"])
        self.assertFalse(_is_recording_audible(z_sig))

        too_short = _make_wav_bytes(duration_sec=0.1, sample_rate=48000, amplitude=10000)
        s_sig = analyze_audio_signal(too_short, filename="short.wav")
        self.assertFalse(_is_recording_audible(s_sig))

        good_wav = _make_wav_bytes(duration_sec=1.2, sample_rate=48000, amplitude=12000)
        g_sig = analyze_audio_signal(good_wav, filename="good.wav")
        self.assertEqual(g_sig["sample_rate"], 48000)
        self.assertTrue(_is_recording_audible(g_sig))

        # Corrupt bytes return None safely (never pass guard)
        self.assertIsNone(analyze_audio_signal(b"NOT AUDIO", filename="bad.mp3"))

    def test_pyav_decoder_preserved_and_real_wav_decodes(self) -> None:
        wav_path = self.tmp_dir / "decode_me.wav"
        wav_path.write_bytes(_make_wav_bytes(duration_sec=1.0, sample_rate=48000, amplitude=10000))
        arr = _decode_audio_compatible(wav_path, sampling_rate=16000)
        self.assertEqual(str(arr.dtype), "float32")
        self.assertAlmostEqual(len(arr) / 16000.0, 1.0, places=1)
        self.assertGreater(float(abs(arr).max()), 0.2)

    def test_full_phase6_flow_edit_transcript_no_fake_owners(self) -> None:
        wav = _make_wav_bytes(duration_sec=1.5, sample_rate=48000, amplitude=10000)
        save_resp = save_audio_meeting(
            title="Live Room Planning",
            meeting_date="2026-12-23",
            raw_bytes=wav,
            original_filename="live.wav",
            mime_type="audio/wav",
            input_source="audio_recording",
            participants="Priya, Rahul",
            description="Room 304",
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(save_resp.ok)
        mid = int(save_resp.data["meeting_id"])

        tr_resp = transcribe_and_save_meeting(
            mid, transcriber=_StubSTT(), db_path=self.db_path, recordings_dir=self.rec_dir
        )
        self.assertTrue(tr_resp.ok)

        # User edits transcript to add explicit speaker labels before analysis
        edited = "[00:00] Priya: We decided to keep the SQLite schema.\n[00:05] Review the export module next week."
        edit_resp = process_recorded_meeting(
            mid,
            analyze_immediately=True,
            override_transcript_text=edited,
            ai_provider=_StubGemini(),
            db_path=self.db_path,
            recordings_dir=self.rec_dir,
        )
        self.assertTrue(edit_resp.ok, edit_resp.message)

        bundle = get_meeting_analysis(mid, db_path=self.db_path)
        self.assertEqual(bundle["meeting"]["status"], "analyzed")
        self.assertEqual(bundle["meeting"]["participants"], "Priya, Rahul")
        self.assertEqual(bundle["sentences"][0]["speaker_name"], "Priya")
        self.assertIsNone(bundle["sentences"][1]["speaker_name"])
        # No fabricated owner or deadline
        self.assertIsNone(bundle["action_items"][0]["owner_name"])
        self.assertIsNone(bundle["action_items"][0]["deadline"])
        self.assertEqual(len(list_meetings(search_query="Live Room", db_path=self.db_path)), 1)

    def test_component_shadowroot_safety_and_js_syntax(self) -> None:
        # Regression guard for: Cannot read properties of undefined (reading 'mmInit')
        self.assertNotIn("root.dataset", _COMPONENT_JS)
        self.assertNotIn("host.dataset", _COMPONENT_JS)
        self.assertNotIn("parentElement.dataset", _COMPONENT_JS)
        self.assertIn('querySelector(".mm-rec-card")', _COMPONENT_JS)
        self.assertIn("card.dataset && card.dataset.mmInit", _COMPONENT_JS)
        self.assertIn("AudioWorkletNode", _COMPONENT_JS)
        self.assertIn("createScriptProcessor", _COMPONENT_JS)
        self.assertIn("getFloatTimeDomainData", _COMPONENT_JS)
        self.assertIn("probeAllMicrophones", _COMPONENT_JS)
        self.assertIn("track.onended", _COMPONENT_JS)
        # Multi-channel capture & parallel MediaRecorder cross-check + 7-stage diagnostics
        self.assertIn("per_channel_peaks", _COMPONENT_JS)
        self.assertIn("pushMultiChannel", _COMPONENT_JS)
        self.assertIn("parallel_media_recorder", _COMPONENT_JS)
        self.assertIn("merged_pcm_float32", _COMPONENT_JS)
        self.assertIn("encoded_wav_int16", _COMPONENT_JS)
        self.assertIn("state_before_resume", _COMPONENT_JS)
        self.assertIn("state_after_resume", _COMPONENT_JS)
        self.assertIn("chkSimple", _COMPONENT_JS)

        node_bin = shutil.which("node")
        if node_bin:
            js_file = self.tmp_dir / "recorder.mjs"
            js_file.write_text(_COMPONENT_JS, encoding="utf-8")
            proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"JS syntax error: {proc.stderr}")

    def test_decode_recorder_payload_transfer_and_errors(self) -> None:
        wav = _make_wav_bytes(duration_sec=1.0, sample_rate=48000, amplitude=10000)
        b64 = base64.b64encode(wav).decode("ascii")

        decoded = decode_recorder_payload(
            {
                "base64": b64,
                "filename": "live.wav",
                "mime_type": "audio/wav",
                "duration_seconds": 1.0,
                "sample_rate": 48000,
                "track_label": "Realtek Mic",
                "capture_engine": "AudioWorklet",
                "diagnostics": {
                    "encoded_wav_int16": {"nonzero_samples": 47000, "peak": 0.36},
                },
            }
        )
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded["audio_bytes"], wav)
        self.assertEqual(decoded["capture_engine"], "AudioWorklet")
        self.assertEqual(decoded["diagnostics"]["encoded_wav_int16"]["nonzero_samples"], 47000)
        # Verify PCM samples remain completely intact after Base64 transfer to Python
        py_sig = analyze_audio_signal(decoded["audio_bytes"], filename="live.wav")
        self.assertFalse(py_sig["is_digital_zero"])
        self.assertFalse(py_sig["is_silent"])
        self.assertGreater(py_sig["peak_ratio"], 0.3)
        self.assertGreater(py_sig["nonzero_samples"], 40000)

        # Invalid / missing / empty payloads fail cleanly (return None)
        self.assertIsNone(decode_recorder_payload(None))
        self.assertIsNone(decode_recorder_payload({}))
        self.assertIsNone(decode_recorder_payload({"base64": "!!!not-base64!!!"}))
        self.assertIsNone(decode_recorder_payload({"base64": ""}))

        # Oversized inline transfer flag handled cleanly
        too_big = decode_recorder_payload({"too_large": True, "size_bytes": 20_000_000, "duration_seconds": 210.0})
        self.assertTrue(too_big["too_large"])
        self.assertEqual(too_big["size_bytes"], 20_000_000)

    def test_streamlit_phase6_live_meeting_all_modes(self) -> None:
        old_db = config.DB_PATH
        config.DB_PATH = self.db_path
        try:
            from streamlit.testing.v1 import AppTest

            at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=30).run()
            at.button(key="nav_btn_live_meeting").click().run()
            self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
            self.assertEqual(len(at.error), 0, [e.value for e in at.error])

            for mode in (
                "Live Microphone Recorder (Recommended)",
                "Streamlit Built-in Mic (48 kHz)",
                "Upload Audio File (Long Meetings)",
            ):
                at.radio(key="live_audio_mode").set_value(mode).run()
                self.assertEqual(len(at.exception), 0, f"{mode}: {[e.message for e in at.exception]}")
                self.assertEqual(len(at.error), 0, f"{mode}: {[e.value for e in at.error]}")
        finally:
            config.DB_PATH = old_db


if __name__ == "__main__":
    unittest.main()
