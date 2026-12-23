"""Automated unit & integration tests for MeetMind AI Phase 3 transcript processing."""

from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

import config
from database import (
    get_meeting_details,
    init_database,
    save_meeting_with_transcript,
)
from modules.transcript_processor import (
    TranscriptValidationError,
    clean_transcript_text,
    parse_transcript_lines,
    process_transcript,
    read_uploaded_transcript,
)


TEST_DATA_DIR = config.SAMPLE_DATA_DIR / "test_transcripts"


class TestTranscriptProcessor(unittest.TestCase):
    """Test suite covering cleaning, speaker separation, sentences, IDs, and edge cases."""

    def test_multi_speaker_formats_and_abbreviations(self) -> None:
        raw = read_uploaded_transcript(TEST_DATA_DIR / "multi_speaker_meeting.txt")
        result = process_transcript(raw, source_name="multi_speaker_meeting.txt")

        self.assertFalse(result.is_empty)
        self.assertEqual(
            result.speakers,
            ["Prof. Meera Nair", "Dr. A. K. Rao", "Priya Verma", "Aarav Sharma"],
        )
        self.assertEqual(len(result.metadata_lines), 3)
        self.assertEqual(result.stats["unattributed_sentences"], 0)
        # Ensure unique sequential sentence IDs
        ids = [s.sentence_id for s in result.sentences]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "S001")
        # Ensure URL and abbreviations were NOT broken apart
        texts = [s.cleaned_text for s in result.sentences]
        self.assertTrue(any("https://example.com/docs/api" in t for t in texts))
        self.assertTrue(any("e.g., search endpoints" in t for t in texts))
        self.assertTrue(any("Dec. 24, 2026" in t for t in texts))
        self.assertTrue(any("v2.0!" in t for t in texts))
        # Ensure "Speaker [09:33]: Great news." does NOT leak "33]:" into sentence text
        self.assertIn("Great news.", texts)
        self.assertFalse(any("33]:" in t for t in texts))
        # Ensure sentences split cleanly after "5:00 p.m." and "Sprint 2."
        self.assertIn("Should we include CSV export too?", texts)
        self.assertIn("Yes, let's plan CSV export for Sprint 2.", texts)
        # Ensure original transcript preserved verbatim
        self.assertEqual(result.original_transcript, raw)

    def test_missing_speakers_never_invented(self) -> None:
        raw = read_uploaded_transcript(TEST_DATA_DIR / "missing_speakers.txt")
        result = process_transcript(raw, source_name="missing_speakers.txt")

        self.assertEqual(result.speakers, ["Aarav Sharma"])
        unattributed = [s for s in result.sentences if s.speaker is None]
        self.assertGreaterEqual(len(unattributed), 4)
        # "Note:" must NOT be treated as a speaker name
        self.assertNotIn("Note", result.speakers)
        # Warning raised for missing speaker before colon & unattributed sentences
        self.assertTrue(any("Missing speaker name before colon" in w for w in result.warnings))
        self.assertTrue(any("no speaker invented" in w for w in result.warnings))

    def test_multiline_punctuation_and_extra_spaces(self) -> None:
        raw = read_uploaded_transcript(TEST_DATA_DIR / "multiline_punctuation.txt")
        result = process_transcript(raw, source_name="multiline_punctuation.txt")

        # Rohan Kulkarni has an empty label with no dialogue, so only speakers with sentences are listed
        self.assertEqual(result.speakers, ["Aarav Sharma", "Priya Verma"])
        # Bullet continuation lines under Aarav Sharma inherit speaker & turn 1
        aarav_sents = [s for s in result.sentences if s.speaker == "Aarav Sharma"]
        self.assertEqual(len(aarav_sents), 3)
        self.assertTrue(all(s.turn_id == 1 for s in aarav_sents))
        self.assertEqual(aarav_sents[0].line_number, 1)
        self.assertEqual(aarav_sents[1].line_number, 2)
        self.assertEqual(aarav_sents[2].line_number, 3)
        # Extra spaces collapsed in cleaned_text while original_text keeps source wording
        self.assertNotIn("   ", aarav_sents[0].cleaned_text)
        self.assertIn("   ", aarav_sents[0].original_text)
        # Decimal version & localhost URL kept intact
        self.assertTrue(any("3.1.4" in s.cleaned_text for s in aarav_sents))
        priya_sents = [s for s in result.sentences if s.speaker == "Priya Verma"]
        self.assertTrue(any("http://localhost:8501?" in s.cleaned_text for s in priya_sents))
        # Empty speaker label "Rohan Kulkarni:" triggers safe warning without crashing
        self.assertTrue(any("Rohan Kulkarni" in w for w in result.warnings))

    def test_empty_transcript_and_invalid_files(self) -> None:
        # Empty string
        empty_res = process_transcript("   \n\t\n  ")
        self.assertTrue(empty_res.is_empty)
        self.assertEqual(empty_res.sentences, [])
        self.assertEqual(empty_res.speakers, [])

        # Empty TXT file raises TranscriptValidationError
        with self.assertRaises(TranscriptValidationError):
            read_uploaded_transcript(TEST_DATA_DIR / "empty_transcript.txt")

        # Non-TXT extension rejected
        with self.assertRaises(TranscriptValidationError):
            read_uploaded_transcript(b"hello world", filename="notes.pdf")

        # Binary file rejected
        with self.assertRaises(TranscriptValidationError):
            read_uploaded_transcript(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", filename="image.txt")

    def test_sample_meeting_and_backward_compatibility(self) -> None:
        raw = read_uploaded_transcript(config.SAMPLE_TRANSCRIPT_PATH)
        result = process_transcript(raw, source_name="sample_meeting.txt")
        self.assertEqual(
            result.speakers,
            ["Aarav Sharma", "Prof. Meera Nair", "Priya Verma", "Rohan Kulkarni", "Ananya Iyer"],
        )
        self.assertEqual(result.stats["unattributed_sentences"], 0)
        # Check sentence order is strictly monotonic
        orders = [s.sentence_order for s in result.sentences]
        self.assertEqual(orders, list(range(1, len(result.sentences) + 1)))

        # Phase 1 parser still works cleanly
        legacy_segments = parse_transcript_lines(raw)
        self.assertGreater(len(legacy_segments), 0)
        cleaned = clean_transcript_text("  A:  Hello   world  \n\n\n---\n\n  B:  Done.  ")
        self.assertEqual(cleaned, "A: Hello world\n\nB: Done.")

    def test_sqlite_evidence_persistence_and_migration(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="meetmind_p3_"))
        try:
            db_path = tmp_dir / "legacy.db"
            # Simulate a pre-Phase-3 SQLite database without the new evidence columns
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE meetings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    meeting_date TEXT,
                    summary TEXT,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id INTEGER NOT NULL,
                    source_filename TEXT,
                    speaker_name TEXT,
                    line_order INTEGER NOT NULL DEFAULT 0,
                    timestamp_label TEXT,
                    raw_text TEXT NOT NULL,
                    cleaned_text TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
                );
                CREATE TABLE decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id INTEGER NOT NULL,
                    decision_text TEXT NOT NULL,
                    decided_by TEXT,
                    context_snippet TEXT,
                    approval_status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE action_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id INTEGER NOT NULL,
                    task_description TEXT NOT NULL,
                    owner_name TEXT,
                    deadline TEXT,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    approval_status TEXT NOT NULL DEFAULT 'pending',
                    completion_status TEXT NOT NULL DEFAULT 'open',
                    source_excerpt TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                INSERT INTO meetings (title, meeting_date, status)
                VALUES ('Legacy Meeting', '2026-12-20', 'uploaded');
                INSERT INTO transcripts (meeting_id, speaker_name, line_order, raw_text, cleaned_text)
                VALUES (1, 'Aarav', 1, 'Legacy line.', 'Legacy line.');
                """
            )
            conn.commit()
            conn.close()

            # Migration must succeed without losing legacy row
            init_database(db_path)
            legacy_details = get_meeting_details(1, db_path=db_path)
            self.assertIsNotNone(legacy_details)
            self.assertEqual(legacy_details["transcripts"][0]["raw_text"], "Legacy line.")

            # Save new Phase 3 processed transcript with full sentence evidence
            raw = read_uploaded_transcript(TEST_DATA_DIR / "multi_speaker_meeting.txt")
            processed = process_transcript(raw, source_name="multi_speaker_meeting.txt")
            new_id = save_meeting_with_transcript(
                title="Phase 3 Evidence Meeting",
                meeting_date="2026-12-22",
                raw_text=processed.original_transcript,
                sentences=processed.sentences,
                source_filename="multi_speaker_meeting.txt",
                db_path=db_path,
            )
            details = get_meeting_details(new_id, db_path=db_path)
            self.assertIsNotNone(details)
            self.assertEqual(details["meeting"]["raw_transcript"], raw)
            self.assertEqual(len(details["transcripts"]), len(processed.sentences))
            first_row = details["transcripts"][0]
            self.assertEqual(first_row["sentence_id"], "S001")
            self.assertEqual(first_row["speaker_name"], "Prof. Meera Nair")
            self.assertIsNotNone(first_row["source_line_number"])
            self.assertEqual(first_row["original_text"], processed.sentences[0].original_text)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
