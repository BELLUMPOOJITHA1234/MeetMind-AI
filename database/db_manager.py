"""SQLite database connection and schema initialization for MeetMind AI.

Phase 1 scope:
- Manage SQLite connection configuration with foreign-key enforcement.
- Initialize the foundational database schema covering meetings, transcripts,
  decisions, and action items (including owners, deadlines, and approval status).
- Provide a lightweight status check for the application startup view.

Full CRUD operations and query helpers will be implemented in later phases.
"""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Generator, Sequence

from config import DB_PATH

logger = logging.getLogger(__name__)

# Default workspace identifier for pre-existing local records & legacy unit tests
DEFAULT_WORKSPACE_ID: str = "legacy_local"


def _resolve_ws(workspace_id: str | None) -> str:
    """Normalize an optional workspace_id to a non-empty string."""
    val = str(workspace_id).strip() if workspace_id is not None else ""
    return val if val else DEFAULT_WORKSPACE_ID


def _cleanup_media_paths(paths_map: dict[str, str | None]) -> None:
    """Safely remove audio/video files on disk without ever raising on missing files."""
    from utils.audio_storage import delete_audio_file, delete_video_file

    removed_audio: set[str] = set()
    for audio_key in ("audio_file_path", "extracted_audio_path"):
        p = paths_map.get(audio_key)
        if p and p not in removed_audio:
            delete_audio_file(p)
            removed_audio.add(p)
    if paths_map.get("video_file_path"):
        delete_video_file(paths_map["video_file_path"])


# Expected core tables created during initialization
CORE_TABLES: tuple[str, ...] = (
    "meetings",
    "transcripts",
    "decisions",
    "action_items",
    "meeting_analyses",
    "discussion_points",
    "unresolved_points",
    "risks_dependencies",
)

# SQL schema definitions designed for extension in subsequent phases
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    meeting_date TEXT,
    summary TEXT,
    raw_transcript TEXT,
    status TEXT NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft', 'uploaded', 'analyzed', 'archived')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    source_filename TEXT,
    speaker_name TEXT,
    line_order INTEGER NOT NULL DEFAULT 0,
    timestamp_label TEXT,
    sentence_id TEXT,
    sentence_order INTEGER,
    turn_id INTEGER,
    source_line_number INTEGER,
    end_line_number INTEGER,
    original_text TEXT,
    raw_text TEXT NOT NULL,
    cleaned_text TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    decision_text TEXT NOT NULL,
    decided_by TEXT,
    context_snippet TEXT,
    approval_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (approval_status IN ('pending', 'approved', 'rejected', 'needs_review')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS action_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    task_description TEXT NOT NULL,
    owner_name TEXT,
    deadline TEXT,
    priority TEXT NOT NULL DEFAULT 'medium'
        CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    approval_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (approval_status IN ('pending', 'approved', 'rejected', 'needs_review')),
    completion_status TEXT NOT NULL DEFAULT 'open'
        CHECK (completion_status IN ('open', 'in_progress', 'completed', 'blocked')),
    source_excerpt TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS meeting_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL UNIQUE,
    transcript_snapshot_hash TEXT,
    transcript_sentence_count INTEGER NOT NULL DEFAULT 0,
    provider_name TEXT,
    model_name TEXT,
    analysis_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (analysis_status IN ('pending', 'processing', 'completed', 'failed')),
    meeting_purpose TEXT,
    executive_summary TEXT,
    main_topics_json TEXT,
    key_outcomes_json TEXT,
    error_message TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    raw_response_json TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS discussion_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    analysis_id INTEGER,
    category TEXT NOT NULL DEFAULT 'General',
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    speaker_name TEXT,
    sentence_ids_json TEXT,
    source_lines_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE,
    FOREIGN KEY (analysis_id) REFERENCES meeting_analyses (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS unresolved_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    analysis_id INTEGER,
    issue_type TEXT NOT NULL DEFAULT 'needs_followup'
        CHECK (issue_type IN ('unanswered_question', 'postponed_decision', 'needs_followup')),
    description TEXT NOT NULL,
    reason_unresolved TEXT,
    speaker_name TEXT,
    sentence_ids_json TEXT,
    source_lines_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE,
    FOREIGN KEY (analysis_id) REFERENCES meeting_analyses (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS risks_dependencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL,
    analysis_id INTEGER,
    item_type TEXT NOT NULL DEFAULT 'risk'
        CHECK (item_type IN ('risk', 'dependency', 'blocker')),
    description TEXT NOT NULL,
    impact_level TEXT NOT NULL DEFAULT 'medium'
        CHECK (impact_level IN ('low', 'medium', 'high')),
    related_action_ids_json TEXT,
    speaker_name TEXT,
    sentence_ids_json TEXT,
    source_lines_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (meeting_id) REFERENCES meetings (id) ON DELETE CASCADE,
    FOREIGN KEY (analysis_id) REFERENCES meeting_analyses (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_transcripts_meeting_id
    ON transcripts (meeting_id);

CREATE INDEX IF NOT EXISTS idx_decisions_meeting_id
    ON decisions (meeting_id);

CREATE INDEX IF NOT EXISTS idx_action_items_meeting_id
    ON action_items (meeting_id);

CREATE INDEX IF NOT EXISTS idx_action_items_approval_status
    ON action_items (approval_status);

CREATE INDEX IF NOT EXISTS idx_discussion_points_meeting_id
    ON discussion_points (meeting_id);

CREATE INDEX IF NOT EXISTS idx_unresolved_points_meeting_id
    ON unresolved_points (meeting_id);

CREATE INDEX IF NOT EXISTS idx_risks_dependencies_meeting_id
    ON risks_dependencies (meeting_id);
"""


def _ensure_parent_directory(db_path: Path) -> None:
    """Ensure the parent directory for the SQLite database file exists."""
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("Failed to create database directory: %s", db_path.parent)
        raise RuntimeError(f"Unable to create database directory '{db_path.parent}': {exc}") from exc


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield a configured SQLite connection with automatic cleanup.

    Args:
        db_path: Optional override path for the SQLite database file.
                 Defaults to ``config.DB_PATH``.

    Yields:
        An open ``sqlite3.Connection`` with ``sqlite3.Row`` row factory and
        foreign key enforcement enabled.
    """
    target_path = Path(db_path) if db_path is not None else DB_PATH
    _ensure_parent_directory(target_path)

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(target_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        logger.exception("SQLite error while accessing database at %s", target_path)
        raise RuntimeError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def _apply_schema_migrations(conn: sqlite3.Connection) -> bool:
    """Safely add Phase 3 & Phase 4 tables/columns to existing SQLite databases."""
    conn.executescript(SCHEMA_SQL)

    migrations: tuple[tuple[str, str, str], ...] = (
        # Phase 3 evidence columns
        ("meetings", "raw_transcript", "TEXT"),
        ("transcripts", "sentence_id", "TEXT"),
        ("transcripts", "sentence_order", "INTEGER"),
        ("transcripts", "turn_id", "INTEGER"),
        ("transcripts", "source_line_number", "INTEGER"),
        ("transcripts", "end_line_number", "INTEGER"),
        ("transcripts", "original_text", "TEXT"),
        # Phase 4 decisions traceability columns
        ("decisions", "analysis_id", "INTEGER"),
        ("decisions", "decision_code", "TEXT"),
        ("decisions", "confirmation_status", "TEXT"),
        ("decisions", "sentence_ids_json", "TEXT"),
        ("decisions", "source_lines_json", "TEXT"),
        # Phase 4 action items traceability & edit-preservation columns
        ("action_items", "analysis_id", "INTEGER"),
        ("action_items", "action_code", "TEXT"),
        ("action_items", "discussion_context", "TEXT"),
        ("action_items", "sentence_ids_json", "TEXT"),
        ("action_items", "source_lines_json", "TEXT"),
        ("action_items", "ai_original_task", "TEXT"),
        ("action_items", "ai_original_owner", "TEXT"),
        ("action_items", "ai_original_deadline", "TEXT"),
        ("action_items", "ai_original_priority", "TEXT"),
        ("action_items", "is_user_edited", "INTEGER NOT NULL DEFAULT 0"),
        # Live meeting audio recording & transcription metadata (no duplicate table)
        ("meetings", "input_source", "TEXT NOT NULL DEFAULT 'text'"),
        ("meetings", "audio_file_path", "TEXT"),
        ("meetings", "audio_filename", "TEXT"),
        ("meetings", "audio_mime_type", "TEXT"),
        ("meetings", "audio_size_bytes", "INTEGER"),
        ("meetings", "audio_duration_seconds", "REAL"),
        ("meetings", "audio_sha256", "TEXT"),
        ("meetings", "transcription_provider", "TEXT"),
        ("meetings", "transcription_model", "TEXT"),
        # Phase 5 audio/video upload, metadata & processing state columns
        ("meetings", "participants", "TEXT"),
        ("meetings", "description", "TEXT"),
        ("meetings", "video_file_path", "TEXT"),
        ("meetings", "video_filename", "TEXT"),
        ("meetings", "video_mime_type", "TEXT"),
        ("meetings", "video_size_bytes", "INTEGER"),
        ("meetings", "video_duration_seconds", "REAL"),
        ("meetings", "video_sha256", "TEXT"),
        ("meetings", "extracted_audio_path", "TEXT"),
        ("meetings", "transcription_status", "TEXT NOT NULL DEFAULT 'not_started'"),
        ("meetings", "processing_error", "TEXT"),
        # Phase 7 action-item lifecycle, manual task & deduplicated reminder columns
        ("action_items", "completed_at", "TEXT"),
        ("action_items", "is_manual", "INTEGER NOT NULL DEFAULT 0"),
        ("action_items", "dismissed_reminders_json", "TEXT"),
        # Phase 9 anonymous private workspace isolation (strictly keeps 8 tables)
        ("meetings", "workspace_id", f"TEXT NOT NULL DEFAULT '{DEFAULT_WORKSPACE_ID}'"),
    )

    changed = False
    columns_cache: dict[str, set[str]] = {}
    for table_name, column_name, column_type in migrations:
        if table_name not in columns_cache:
            rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
            columns_cache[table_name] = {str(row["name"]) for row in rows}
        if column_name not in columns_cache[table_name]:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type};")
            logger.info("Applied schema migration: added %s.%s", table_name, column_name)
            changed = True

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_transcripts_meeting_sentence_id
            ON transcripts (meeting_id, sentence_id)
            WHERE sentence_id IS NOT NULL;
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_meetings_workspace_id
            ON meetings (workspace_id);
        """
    )
    return changed


def init_database(db_path: Path | str | None = None) -> Path:
    """Initialize the SQLite database and create/migrate core tables.

    This function is idempotent and safe to call on every app startup.

    Args:
        db_path: Optional override path for the SQLite database file.

    Returns:
        The resolved ``Path`` to the initialized SQLite database file.
    """
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _apply_schema_migrations(conn)
        conn.commit()
    logger.info("Initialized SQLite database at %s", target_path)
    return target_path


def get_database_status(db_path: Path | str | None = None) -> dict[str, object]:
    """Inspect the database file and verify whether core tables exist.

    Args:
        db_path: Optional override path for the SQLite database file.

    Returns:
        Dictionary containing connection status, file path, existing tables,
        and whether all expected Phase 1 core tables are present.
    """
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if not target_path.exists():
        return {
            "initialized": False,
            "db_path": str(target_path),
            "tables": [],
            "missing_tables": list(CORE_TABLES),
            "error": None,
        }

    try:
        with get_connection(target_path) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
            existing_tables = [str(row["name"]) for row in rows]
            missing = [table for table in CORE_TABLES if table not in existing_tables]
            return {
                "initialized": len(missing) == 0,
                "db_path": str(target_path),
                "tables": existing_tables,
                "missing_tables": missing,
                "error": None,
            }
    except RuntimeError as exc:
        return {
            "initialized": False,
            "db_path": str(target_path),
            "tables": [],
            "missing_tables": list(CORE_TABLES),
            "error": str(exc),
        }


def _build_transcript_rows(
    meeting_id: int,
    raw_text: str,
    segments: Sequence[Any] | None = None,
    sentences: Sequence[Any] | None = None,
    source_filename: str | None = None,
) -> list[tuple[Any, ...]]:
    """Build normalized INSERT parameter tuples for the ``transcripts`` table."""
    rows_to_insert: list[tuple[Any, ...]] = []
    if sentences:
        for idx, sent in enumerate(sentences, start=1):
            cleaned_val = str(getattr(sent, "cleaned_text", "")).strip()
            orig_val = str(getattr(sent, "original_text", cleaned_val))
            if not cleaned_val and not orig_val.strip():
                continue
            line_num = int(getattr(sent, "line_number", idx))
            end_line_num = int(getattr(sent, "end_line_number", line_num))
            sent_order = int(getattr(sent, "sentence_order", idx))
            rows_to_insert.append(
                (
                    meeting_id,
                    source_filename,
                    getattr(sent, "speaker", None),
                    sent_order,
                    getattr(sent, "timestamp", None),
                    getattr(sent, "sentence_id", f"S{idx:03d}"),
                    sent_order,
                    getattr(sent, "turn_id", None),
                    line_num,
                    end_line_num,
                    orig_val,
                    orig_val,
                    cleaned_val or orig_val.strip(),
                )
            )
    elif segments:
        for idx, seg in enumerate(segments, start=1):
            seg_text = str(getattr(seg, "text", "")).strip()
            if not seg_text:
                continue
            line_order = int(getattr(seg, "line_order", idx))
            rows_to_insert.append(
                (
                    meeting_id,
                    source_filename,
                    getattr(seg, "speaker", None),
                    line_order,
                    getattr(seg, "timestamp", None),
                    None,
                    None,
                    None,
                    line_order,
                    line_order,
                    seg_text,
                    seg_text,
                    seg_text,
                )
            )

    if not rows_to_insert:
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rows_to_insert.append(
                (
                    meeting_id,
                    source_filename,
                    None,
                    idx,
                    None,
                    f"S{len(rows_to_insert) + 1:03d}",
                    len(rows_to_insert) + 1,
                    None,
                    idx,
                    idx,
                    line.strip(),
                    stripped,
                    stripped,
                )
            )
    return rows_to_insert


def find_meeting_by_media_hash(
    sha256_hex: str,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Look up an existing meeting matching an audio or video SHA-256 inside one workspace."""
    if not sha256_hex:
        return None
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        row = conn.execute(
            """
            SELECT id, title, meeting_date, input_source, status,
                   audio_filename, video_filename, created_at
            FROM meetings
            WHERE workspace_id = ? AND (audio_sha256 = ? OR video_sha256 = ?)
            ORDER BY id DESC
            LIMIT 1;
            """,
            (ws_id, sha256_hex, sha256_hex),
        ).fetchone()
    return dict(row) if row is not None else None


def create_audio_meeting_record(
    title: str,
    meeting_date: str | None,
    audio_metadata: dict[str, Any],
    participants: str | None = None,
    description: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Persist a meeting with its saved audio recording BEFORE transcription starts."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Meeting title cannot be empty.")

    input_source = str(audio_metadata.get("input_source") or "audio_recording")
    if input_source not in {"audio_recording", "audio_upload", "video_upload", "text"}:
        input_source = "audio_recording"

    clean_participants = participants.strip() if participants and participants.strip() else None
    clean_description = description.strip() if description and description.strip() else None
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        cursor = conn.execute(
            """
            INSERT INTO meetings (
                workspace_id, title, meeting_date, participants, description, status, input_source,
                audio_file_path, audio_filename, audio_mime_type,
                audio_size_bytes, audio_duration_seconds, audio_sha256,
                transcription_status
            )
            VALUES (?, ?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?, 'audio_ready');
            """,
            (
                ws_id,
                clean_title,
                meeting_date,
                clean_participants,
                clean_description,
                input_source,
                audio_metadata.get("audio_file_path"),
                audio_metadata.get("audio_filename"),
                audio_metadata.get("audio_mime_type"),
                audio_metadata.get("audio_size_bytes"),
                audio_metadata.get("audio_duration_seconds"),
                audio_metadata.get("audio_sha256"),
            ),
        )
        meeting_id = int(cursor.lastrowid)
        conn.commit()
    logger.info("Created audio meeting record id=%s (%s)", meeting_id, clean_title)
    return meeting_id


def create_video_meeting_record(
    title: str,
    meeting_date: str | None,
    video_metadata: dict[str, Any],
    participants: str | None = None,
    description: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Persist a meeting with its original uploaded video BEFORE audio extraction."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Meeting title cannot be empty.")

    clean_participants = participants.strip() if participants and participants.strip() else None
    clean_description = description.strip() if description and description.strip() else None
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        cursor = conn.execute(
            """
            INSERT INTO meetings (
                workspace_id, title, meeting_date, participants, description, status, input_source,
                video_file_path, video_filename, video_mime_type,
                video_size_bytes, video_duration_seconds, video_sha256,
                transcription_status
            )
            VALUES (?, ?, ?, ?, ?, 'draft', 'video_upload', ?, ?, ?, ?, ?, ?, 'not_started');
            """,
            (
                ws_id,
                clean_title,
                meeting_date,
                clean_participants,
                clean_description,
                video_metadata.get("video_file_path"),
                video_metadata.get("video_filename"),
                video_metadata.get("video_mime_type"),
                video_metadata.get("video_size_bytes"),
                video_metadata.get("video_duration_seconds"),
                video_metadata.get("video_sha256"),
            ),
        )
        meeting_id = int(cursor.lastrowid)
        conn.commit()
    logger.info("Created video meeting record id=%s (%s)", meeting_id, clean_title)
    return meeting_id


def update_meeting_media_status(
    meeting_id: int,
    transcription_status: str,
    processing_error: str | None = None,
    extracted_audio_meta: dict[str, Any] | None = None,
    transcription_provider: str | None = None,
    transcription_model: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update extraction/transcription status scoped strictly to ``workspace_id``."""
    allowed = {"not_started", "extracting", "audio_ready", "transcribing", "completed", "failed"}
    norm_status = transcription_status.strip().lower()
    if norm_status not in allowed:
        raise ValueError(f"Invalid transcription_status '{transcription_status}'.")
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if extracted_audio_meta:
            cursor = conn.execute(
                """
                UPDATE meetings
                SET extracted_audio_path = ?,
                    audio_file_path = COALESCE(audio_file_path, ?),
                    audio_filename = COALESCE(audio_filename, ?),
                    audio_mime_type = COALESCE(audio_mime_type, ?),
                    audio_size_bytes = ?,
                    audio_duration_seconds = COALESCE(?, audio_duration_seconds),
                    audio_sha256 = ?,
                    transcription_status = ?,
                    processing_error = ?,
                    transcription_provider = COALESCE(?, transcription_provider),
                    transcription_model = COALESCE(?, transcription_model),
                    updated_at = datetime('now')
                WHERE id = ? AND workspace_id = ?;
                """,
                (
                    extracted_audio_meta.get("audio_file_path"),
                    extracted_audio_meta.get("audio_file_path"),
                    extracted_audio_meta.get("audio_filename"),
                    extracted_audio_meta.get("audio_mime_type"),
                    extracted_audio_meta.get("audio_size_bytes"),
                    extracted_audio_meta.get("audio_duration_seconds"),
                    extracted_audio_meta.get("audio_sha256"),
                    norm_status,
                    str(processing_error)[:1000] if processing_error else None,
                    transcription_provider,
                    transcription_model,
                    int(meeting_id),
                    ws_id,
                ),
            )
        else:
            cursor = conn.execute(
                """
                UPDATE meetings
                SET transcription_status = ?,
                    processing_error = ?,
                    transcription_provider = COALESCE(?, transcription_provider),
                    transcription_model = COALESCE(?, transcription_model),
                    updated_at = datetime('now')
                WHERE id = ? AND workspace_id = ?;
                """,
                (
                    norm_status,
                    str(processing_error)[:1000] if processing_error else None,
                    transcription_provider,
                    transcription_model,
                    int(meeting_id),
                    ws_id,
                ),
            )
        conn.commit()
        return cursor.rowcount > 0


def attach_transcript_to_meeting(
    meeting_id: int,
    raw_text: str,
    sentences: Sequence[Any] | None = None,
    source_filename: str | None = None,
    transcription_provider: str | None = None,
    transcription_model: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Attach (or replace on retry) a processed transcript inside the owning workspace."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Transcript text cannot be empty.")
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        exists = conn.execute(
            "SELECT id FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if exists is None:
            raise ValueError(f"Meeting #{meeting_id} not found.")

        rows_to_insert = _build_transcript_rows(
            meeting_id=int(meeting_id),
            raw_text=raw_text,
            sentences=sentences,
            source_filename=source_filename,
        )
        conn.execute("DELETE FROM transcripts WHERE meeting_id = ?;", (int(meeting_id),))
        conn.executemany(
            """
            INSERT INTO transcripts (
                meeting_id, source_filename, speaker_name, line_order,
                timestamp_label, sentence_id, sentence_order, turn_id,
                source_line_number, end_line_number, original_text,
                raw_text, cleaned_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows_to_insert,
        )
        conn.execute(
            """
            UPDATE meetings
            SET raw_transcript = ?,
                status = CASE WHEN status = 'draft' THEN 'uploaded' ELSE status END,
                transcription_status = 'completed',
                processing_error = NULL,
                transcription_provider = COALESCE(?, transcription_provider),
                transcription_model = COALESCE(?, transcription_model),
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (raw_text, transcription_provider, transcription_model, int(meeting_id), ws_id),
        )
        conn.commit()
    logger.info("Attached %d transcript rows to meeting id=%s", len(rows_to_insert), meeting_id)
    return len(rows_to_insert)


def save_meeting_with_transcript(
    title: str,
    meeting_date: str | None,
    raw_text: str,
    segments: Sequence[Any] | None = None,
    sentences: Sequence[Any] | None = None,
    source_filename: str | None = None,
    audio_metadata: dict[str, Any] | None = None,
    participants: str | None = None,
    description: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Save a meeting record, verbatim original transcript, and processed rows atomically."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Meeting title cannot be empty.")
    if not raw_text or not raw_text.strip():
        raise ValueError("Meeting transcript cannot be empty.")

    clean_participants = participants.strip() if participants and participants.strip() else None
    clean_description = description.strip() if description and description.strip() else None
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if audio_metadata:
            cursor = conn.execute(
                """
                INSERT INTO meetings (
                    workspace_id, title, meeting_date, participants, description, raw_transcript,
                    status, input_source, audio_file_path, audio_filename,
                    audio_mime_type, audio_size_bytes, audio_duration_seconds,
                    audio_sha256, transcription_provider, transcription_model,
                    transcription_status
                )
                VALUES (?, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed');
                """,
                (
                    ws_id,
                    clean_title,
                    meeting_date,
                    clean_participants,
                    clean_description,
                    raw_text,
                    str(audio_metadata.get("input_source") or "audio_recording"),
                    audio_metadata.get("audio_file_path"),
                    audio_metadata.get("audio_filename"),
                    audio_metadata.get("audio_mime_type"),
                    audio_metadata.get("audio_size_bytes"),
                    audio_metadata.get("audio_duration_seconds"),
                    audio_metadata.get("audio_sha256"),
                    audio_metadata.get("transcription_provider"),
                    audio_metadata.get("transcription_model"),
                ),
            )
        else:
            cursor = conn.execute(
                """
                INSERT INTO meetings (
                    workspace_id, title, meeting_date, participants, description, raw_transcript,
                    status, input_source, transcription_status
                )
                VALUES (?, ?, ?, ?, ?, ?, 'uploaded', 'text', 'completed');
                """,
                (ws_id, clean_title, meeting_date, clean_participants, clean_description, raw_text),
            )
        meeting_id = int(cursor.lastrowid)

        rows_to_insert = _build_transcript_rows(
            meeting_id=meeting_id,
            raw_text=raw_text,
            segments=segments,
            sentences=sentences,
            source_filename=source_filename,
        )
        conn.executemany(
            """
            INSERT INTO transcripts (
                meeting_id, source_filename, speaker_name, line_order,
                timestamp_label, sentence_id, sentence_order, turn_id,
                source_line_number, end_line_number, original_text,
                raw_text, cleaned_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows_to_insert,
        )
        conn.commit()

    logger.info("Saved meeting id=%s (%s) with %d transcript rows", meeting_id, clean_title, len(rows_to_insert))
    return meeting_id


def _query_meetings_with_counts(
    conn: sqlite3.Connection,
    search_query: str = "",
    limit: int | None = None,
    status_filter: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: str = "newest",
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    """Query meetings with aggregated counts scoped strictly to ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    params: list[Any] = [ws_id]
    conditions: list[str] = ["m.workspace_id = ?"]

    cleaned_query = search_query.strip()
    if cleaned_query:
        like_term = f"%{cleaned_query}%"
        conditions.append(
            "("
            "m.title LIKE ? "
            "OR COALESCE(m.meeting_date, '') LIKE ? "
            "OR m.status LIKE ? "
            "OR COALESCE(m.raw_transcript, '') LIKE ? "
            "OR EXISTS ("
            "    SELECT 1 FROM transcripts ts "
            "    WHERE ts.meeting_id = m.id "
            "      AND (COALESCE(ts.raw_text, '') LIKE ? OR COALESCE(ts.cleaned_text, '') LIKE ? OR COALESCE(ts.speaker_name, '') LIKE ?)"
            ")"
            ")"
        )
        params.extend([like_term, like_term, like_term, like_term, like_term, like_term, like_term])

    norm_status = (status_filter or "").strip().lower()
    if norm_status and norm_status != "all":
        if norm_status == "failed":
            conditions.append(
                "(COALESCE(ma.analysis_status, '') = 'failed' OR COALESCE(m.transcription_status, '') = 'failed')"
            )
        elif norm_status == "not_analyzed":
            conditions.append("m.status != 'analyzed'")
        else:
            conditions.append("m.status = ?")
            params.append(norm_status)

    if date_from and str(date_from).strip():
        conditions.append("COALESCE(NULLIF(m.meeting_date, ''), date(m.created_at)) >= ?")
        params.append(str(date_from).strip()[:10])

    if date_to and str(date_to).strip():
        conditions.append("COALESCE(NULLIF(m.meeting_date, ''), date(m.created_at)) <= ?")
        params.append(str(date_to).strip()[:10])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    sort_map = {
        "newest": "COALESCE(NULLIF(m.meeting_date, ''), date(m.created_at)) DESC, m.id DESC",
        "oldest": "COALESCE(NULLIF(m.meeting_date, ''), date(m.created_at)) ASC, m.id ASC",
        "title_asc": "LOWER(m.title) ASC, m.id DESC",
        "title_desc": "LOWER(m.title) DESC, m.id DESC",
    }
    order_clause = sort_map.get(str(sort_by or "newest").strip().lower(), sort_map["newest"])

    limit_clause = ""
    if limit is not None:
        limit_clause = "LIMIT ?"
        params.append(int(limit))

    sql = f"""
        SELECT
            m.id,
            m.title,
            m.meeting_date,
            m.participants,
            m.description,
            m.summary,
            m.status,
            COALESCE(ma.analysis_status, 'not_started') AS analysis_status,
            COALESCE(m.input_source, 'text') AS input_source,
            COALESCE(m.transcription_status, 'not_started') AS transcription_status,
            m.processing_error,
            m.audio_file_path,
            m.audio_filename,
            m.audio_duration_seconds,
            m.video_file_path,
            m.video_filename,
            m.video_duration_seconds,
            m.extracted_audio_path,
            m.created_at,
            m.updated_at,
            (SELECT COUNT(*) FROM transcripts t WHERE t.meeting_id = m.id) AS segment_count,
            (SELECT COUNT(*) FROM decisions d WHERE d.meeting_id = m.id) AS decision_count,
            (SELECT COUNT(*) FROM action_items a WHERE a.meeting_id = m.id) AS action_item_count
        FROM meetings m
        LEFT JOIN meeting_analyses ma ON ma.meeting_id = m.id
        {where_clause}
        ORDER BY {order_clause}
        {limit_clause};
    """
    rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def get_dashboard_snapshot(
    recent_limit: int = 8,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fetch dashboard metrics, meeting activity, and recent meetings strictly for one workspace."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        metrics_row = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM meetings WHERE workspace_id = ?) AS total_meetings,
                (SELECT COUNT(*) FROM decisions d INNER JOIN meetings m ON m.id = d.meeting_id WHERE m.workspace_id = ?) AS total_decisions,
                (SELECT COUNT(*) FROM action_items a INNER JOIN meetings m ON m.id = a.meeting_id WHERE m.workspace_id = ? AND a.completion_status != 'completed') AS pending_action_items,
                (SELECT COUNT(*) FROM action_items a INNER JOIN meetings m ON m.id = a.meeting_id WHERE m.workspace_id = ? AND a.completion_status = 'completed') AS completed_tasks,
                (SELECT COUNT(*) FROM action_items a INNER JOIN meetings m ON m.id = a.meeting_id WHERE m.workspace_id = ?) AS total_action_items;
            """,
            (ws_id, ws_id, ws_id, ws_id, ws_id),
        ).fetchone()

        activity_rows = conn.execute(
            """
            SELECT
                COALESCE(NULLIF(meeting_date, ''), date(created_at)) AS activity_date,
                COUNT(*) AS meeting_count
            FROM meetings
            WHERE workspace_id = ?
            GROUP BY activity_date
            ORDER BY activity_date ASC;
            """,
            (ws_id,),
        ).fetchall()

        recent_meetings = _query_meetings_with_counts(conn, limit=recent_limit, workspace_id=ws_id)

    metrics = {key: int(metrics_row[key] or 0) for key in metrics_row.keys()} if metrics_row else {
        "total_meetings": 0,
        "total_decisions": 0,
        "pending_action_items": 0,
        "completed_tasks": 0,
        "total_action_items": 0,
    }
    return {
        "metrics": metrics,
        "activity": [dict(row) for row in activity_rows],
        "recent_meetings": recent_meetings,
    }


def list_meetings(
    search_query: str = "",
    limit: int | None = None,
    status_filter: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: str = "newest",
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return saved meetings strictly scoped to ``workspace_id``."""
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        return _query_meetings_with_counts(
            conn,
            search_query=search_query,
            limit=limit,
            status_filter=status_filter,
            date_from=date_from,
            date_to=date_to,
            sort_by=sort_by,
            workspace_id=workspace_id,
        )


def get_meeting_details(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return full details for a single meeting if owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        meeting_row = conn.execute(
            """
            SELECT id, workspace_id, title, meeting_date, participants, description, summary, raw_transcript,
                   status, COALESCE(input_source, 'text') AS input_source,
                   COALESCE(transcription_status, 'not_started') AS transcription_status,
                   processing_error,
                   audio_file_path, audio_filename, audio_mime_type,
                   audio_size_bytes, audio_duration_seconds, audio_sha256,
                   video_file_path, video_filename, video_mime_type,
                   video_size_bytes, video_duration_seconds, video_sha256,
                   extracted_audio_path,
                   transcription_provider, transcription_model,
                   created_at, updated_at
            FROM meetings
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        ).fetchone()
        if meeting_row is None:
            return None

        transcript_rows = conn.execute(
            """
            SELECT id, source_filename, speaker_name, line_order, timestamp_label,
                   sentence_id, sentence_order, turn_id, source_line_number,
                   end_line_number, original_text, raw_text, cleaned_text
            FROM transcripts
            WHERE meeting_id = ?
            ORDER BY COALESCE(sentence_order, line_order) ASC, id ASC;
            """,
            (int(meeting_id),),
        ).fetchall()

        decision_rows = conn.execute(
            """
            SELECT id, decision_text, decided_by, context_snippet, approval_status, created_at
            FROM decisions
            WHERE meeting_id = ?
            ORDER BY id ASC;
            """,
            (int(meeting_id),),
        ).fetchall()

        action_rows = conn.execute(
            """
            SELECT id, task_description, owner_name, deadline, priority,
                   approval_status, completion_status, source_excerpt, created_at
            FROM action_items
            WHERE meeting_id = ?
            ORDER BY id ASC;
            """,
            (int(meeting_id),),
        ).fetchall()

    return {
        "meeting": dict(meeting_row),
        "transcripts": [dict(row) for row in transcript_rows],
        "decisions": [dict(row) for row in decision_rows],
        "action_items": [dict(row) for row in action_rows],
    }


def delete_meeting(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a meeting strictly inside ``workspace_id`` and clean up ONLY its media files."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    paths_to_remove: dict[str, str | None] = {
        "audio_file_path": None,
        "extracted_audio_path": None,
        "video_file_path": None,
    }
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        row = conn.execute(
            """
            SELECT audio_file_path, extracted_audio_path, video_file_path
            FROM meetings
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        ).fetchone()
        if row is None:
            return False
        for key in paths_to_remove:
            paths_to_remove[key] = row[key]
        cursor = conn.execute(
            "DELETE FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        )
        conn.commit()
        deleted = cursor.rowcount > 0

    if deleted:
        logger.info("Deleted meeting id=%s", meeting_id)
        _cleanup_media_paths(paths_to_remove)
    return deleted


def delete_meeting_audio(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete stored audio/extracted audio for one meeting owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    paths_to_remove: dict[str, str | None] = {"audio_file_path": None, "extracted_audio_path": None}
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        row = conn.execute(
            """
            SELECT audio_file_path, extracted_audio_path
            FROM meetings
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        ).fetchone()
        if row is None or (not row["audio_file_path"] and not row["extracted_audio_path"]):
            return False
        paths_to_remove["audio_file_path"] = row["audio_file_path"]
        paths_to_remove["extracted_audio_path"] = row["extracted_audio_path"]
        conn.execute(
            """
            UPDATE meetings
            SET audio_file_path = NULL,
                extracted_audio_path = NULL,
                audio_filename = NULL,
                audio_mime_type = NULL,
                audio_size_bytes = NULL,
                audio_duration_seconds = NULL,
                audio_sha256 = NULL,
                transcription_provider = NULL,
                transcription_model = NULL,
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        )
        conn.commit()
    _cleanup_media_paths(paths_to_remove)
    return True


def delete_meeting_video(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete stored original video for one meeting owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    video_path: str | None = None
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        row = conn.execute(
            "SELECT video_file_path FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if row is None or not row["video_file_path"]:
            return False
        video_path = row["video_file_path"]
        conn.execute(
            """
            UPDATE meetings
            SET video_file_path = NULL,
                video_filename = NULL,
                video_mime_type = NULL,
                video_size_bytes = NULL,
                video_duration_seconds = NULL,
                video_sha256 = NULL,
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        )
        conn.commit()
    _cleanup_media_paths({"video_file_path": video_path})
    return True


def delete_meeting_analysis_data(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete AI analysis, discussion points, decisions, actions, unresolved, and risks for one meeting."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        owner_row = conn.execute(
            "SELECT id, raw_transcript FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if owner_row is None:
            return False
        for table in (
            "discussion_points",
            "decisions",
            "action_items",
            "unresolved_points",
            "risks_dependencies",
            "meeting_analyses",
        ):
            conn.execute(f"DELETE FROM {table} WHERE meeting_id = ?;", (int(meeting_id),))
        has_tr = bool((owner_row["raw_transcript"] or "").strip())
        next_status = "uploaded" if has_tr else "draft"
        conn.execute(
            """
            UPDATE meetings
            SET summary = NULL,
                status = ?,
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (next_status, int(meeting_id), ws_id),
        )
        conn.commit()
    return True


def delete_meeting_transcript(
    meeting_id: int,
    workspace_id: str | None = None,
    also_delete_analysis: bool = True,
    db_path: Path | str | None = None,
) -> bool:
    """Delete stored transcript rows and raw text for one meeting owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        owner_row = conn.execute(
            "SELECT id FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if owner_row is None:
            return False
        conn.execute("DELETE FROM transcripts WHERE meeting_id = ?;", (int(meeting_id),))
        if also_delete_analysis:
            for table in (
                "discussion_points",
                "decisions",
                "action_items",
                "unresolved_points",
                "risks_dependencies",
                "meeting_analyses",
            ):
                conn.execute(f"DELETE FROM {table} WHERE meeting_id = ?;", (int(meeting_id),))
        conn.execute(
            """
            UPDATE meetings
            SET raw_transcript = NULL,
                summary = CASE WHEN ? THEN NULL ELSE summary END,
                status = 'draft',
                transcription_status = CASE WHEN audio_file_path IS NOT NULL OR extracted_audio_path IS NOT NULL THEN 'audio_ready' ELSE 'not_started' END,
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (1 if also_delete_analysis else 0, int(meeting_id), ws_id),
        )
        conn.commit()
    return True


def clear_workspace_data(
    workspace_id: str,
    db_path: Path | str | None = None,
) -> dict[str, int]:
    """Delete ALL meetings, child records, and linked media files for ONE workspace only."""
    ws_id = str(workspace_id or "").strip()
    if not ws_id:
        raise ValueError("A valid workspace_id is required to clear workspace data.")

    target_path = Path(db_path) if db_path is not None else DB_PATH
    media_rows: list[dict[str, str | None]] = []
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        rows = conn.execute(
            """
            SELECT audio_file_path, extracted_audio_path, video_file_path
            FROM meetings
            WHERE workspace_id = ?;
            """,
            (ws_id,),
        ).fetchall()
        media_rows = [
            {
                "audio_file_path": r["audio_file_path"],
                "extracted_audio_path": r["extracted_audio_path"],
                "video_file_path": r["video_file_path"],
            }
            for r in rows
        ]
        cursor = conn.execute("DELETE FROM meetings WHERE workspace_id = ?;", (ws_id,))
        deleted_meetings = int(cursor.rowcount)
        conn.commit()

    files_removed = 0
    for paths in media_rows:
        if any(paths.values()):
            _cleanup_media_paths(paths)
            files_removed += sum(1 for v in paths.values() if v)
    logger.info("Cleared workspace (%s): %d meetings deleted", ws_id[-6:], deleted_meetings)
    return {"deleted_meetings": deleted_meetings, "files_cleaned": files_removed}


def _json_loads_list(raw: Any) -> list[Any]:
    """Safely deserialize a JSON array column into a Python list."""
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except ValueError:
        return []


def begin_meeting_analysis(
    meeting_id: int,
    provider_name: str | None,
    model_name: str | None,
    transcript_hash: str,
    sentence_count: int,
    force_retry: bool = False,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> tuple[bool, int | None, str]:
    """Atomically claim a meeting for AI analysis inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        existing_meeting = conn.execute(
            "SELECT id FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if existing_meeting is None:
            return False, None, f"Meeting #{meeting_id} was not found."

        existing = conn.execute(
            "SELECT id, analysis_status, attempt_count FROM meeting_analyses WHERE meeting_id = ?;",
            (int(meeting_id),),
        ).fetchone()

        if existing is not None:
            current_status = str(existing["analysis_status"])
            if current_status == "processing":
                return False, int(existing["id"]), "An analysis run is already in progress for this meeting."
            if current_status == "completed" and not force_retry:
                return (
                    False,
                    int(existing["id"]),
                    "This meeting has already been analyzed. Enable re-run/retry to replace the existing analysis.",
                )

            conn.execute(
                """
                UPDATE meeting_analyses
                SET transcript_snapshot_hash = ?,
                    transcript_sentence_count = ?,
                    provider_name = ?,
                    model_name = ?,
                    analysis_status = 'processing',
                    error_message = NULL,
                    attempt_count = attempt_count + 1,
                    started_at = datetime('now'),
                    updated_at = datetime('now')
                WHERE meeting_id = ?;
                """,
                (transcript_hash, int(sentence_count), provider_name, model_name, int(meeting_id)),
            )
            conn.commit()
            return True, int(existing["id"]), "Analysis retry started."

        cursor = conn.execute(
            """
            INSERT INTO meeting_analyses (
                meeting_id, transcript_snapshot_hash, transcript_sentence_count,
                provider_name, model_name, analysis_status, attempt_count, started_at
            )
            VALUES (?, ?, ?, ?, ?, 'processing', 1, datetime('now'));
            """,
            (int(meeting_id), transcript_hash, int(sentence_count), provider_name, model_name),
        )
        conn.commit()
        return True, int(cursor.lastrowid), "Analysis started."


def save_completed_analysis(
    meeting_id: int,
    analysis_result: Any,
    provider_name: str,
    model_name: str,
    transcript_hash: str,
    sentence_count: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Persist a validated ``MeetingAnalysisResult`` atomically inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        owner = conn.execute(
            "SELECT id FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if owner is None:
            raise ValueError(f"Meeting #{meeting_id} not found.")

        existing = conn.execute(
            "SELECT id FROM meeting_analyses WHERE meeting_id = ?;", (int(meeting_id),)
        ).fetchone()
        if existing is None:
            cursor = conn.execute(
                """
                INSERT INTO meeting_analyses (
                    meeting_id, transcript_snapshot_hash, transcript_sentence_count,
                    provider_name, model_name, analysis_status, attempt_count, started_at
                )
                VALUES (?, ?, ?, ?, ?, 'completed', 1, datetime('now'));
                """,
                (int(meeting_id), transcript_hash, int(sentence_count), provider_name, model_name),
            )
            analysis_id = int(cursor.lastrowid)
        else:
            analysis_id = int(existing["id"])

        conn.execute(
            """
            UPDATE meeting_analyses
            SET transcript_snapshot_hash = ?,
                transcript_sentence_count = ?,
                provider_name = ?,
                model_name = ?,
                analysis_status = 'completed',
                meeting_purpose = ?,
                executive_summary = ?,
                main_topics_json = ?,
                key_outcomes_json = ?,
                error_message = NULL,
                raw_response_json = ?,
                completed_at = datetime('now'),
                updated_at = datetime('now')
            WHERE id = ?;
            """,
            (
                transcript_hash,
                int(sentence_count),
                provider_name,
                model_name,
                getattr(analysis_result, "meeting_purpose", None),
                getattr(analysis_result, "summary", None),
                json.dumps(getattr(analysis_result, "main_topics", [])),
                json.dumps(getattr(analysis_result, "key_outcomes", [])),
                json.dumps(getattr(analysis_result, "raw_response", {})),
                analysis_id,
            ),
        )

        # Replace previous extracted artifacts for this meeting without touching transcripts
        conn.execute("DELETE FROM discussion_points WHERE meeting_id = ?;", (int(meeting_id),))
        conn.execute("DELETE FROM unresolved_points WHERE meeting_id = ?;", (int(meeting_id),))
        conn.execute("DELETE FROM risks_dependencies WHERE meeting_id = ?;", (int(meeting_id),))
        conn.execute("DELETE FROM decisions WHERE meeting_id = ?;", (int(meeting_id),))
        conn.execute("DELETE FROM action_items WHERE meeting_id = ?;", (int(meeting_id),))

        # Discussion points
        discussion_points = getattr(analysis_result, "discussion_points", [])
        if discussion_points:
            conn.executemany(
                """
                INSERT INTO discussion_points (
                    meeting_id, analysis_id, category, topic, summary,
                    speaker_name, sentence_ids_json, source_lines_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(meeting_id),
                        analysis_id,
                        dp.category,
                        dp.topic,
                        dp.summary,
                        dp.speaker_name,
                        json.dumps(dp.sentence_ids),
                        json.dumps(dp.source_lines),
                    )
                    for dp in discussion_points
                ],
            )

        # Decisions
        decisions = getattr(analysis_result, "decisions", [])
        if decisions:
            conn.executemany(
                """
                INSERT INTO decisions (
                    meeting_id, analysis_id, decision_code, decision_text,
                    decided_by, confirmation_status, context_snippet,
                    sentence_ids_json, source_lines_json, approval_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending');
                """,
                [
                    (
                        int(meeting_id),
                        analysis_id,
                        d.decision_code,
                        d.decision_text,
                        d.decided_by,
                        d.confirmation_status,
                        d.context_snippet,
                        json.dumps(d.sentence_ids),
                        json.dumps(d.source_lines),
                    )
                    for d in decisions
                ],
            )

        # Action items (ALWAYS saved as 'open' / Pending; original AI fields preserved separately)
        action_items = getattr(analysis_result, "action_items", [])
        if action_items:
            conn.executemany(
                """
                INSERT INTO action_items (
                    meeting_id, analysis_id, action_code, task_description,
                    owner_name, deadline, priority, approval_status,
                    completion_status, discussion_context, source_excerpt,
                    sentence_ids_json, source_lines_json,
                    ai_original_task, ai_original_owner, ai_original_deadline,
                    ai_original_priority, is_user_edited
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 'open', ?, ?, ?, ?, ?, ?, ?, ?, 0);
                """,
                [
                    (
                        int(meeting_id),
                        analysis_id,
                        a.action_code,
                        a.task_description,
                        a.owner_name,
                        a.deadline,
                        a.priority,
                        a.discussion_context,
                        a.source_excerpt,
                        json.dumps(a.sentence_ids),
                        json.dumps(a.source_lines),
                        a.task_description,
                        a.owner_name,
                        a.deadline,
                        a.priority,
                    )
                    for a in action_items
                ],
            )

        # Unresolved points
        unresolved_points = getattr(analysis_result, "unresolved_points", [])
        if unresolved_points:
            conn.executemany(
                """
                INSERT INTO unresolved_points (
                    meeting_id, analysis_id, issue_type, description,
                    reason_unresolved, speaker_name, sentence_ids_json, source_lines_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(meeting_id),
                        analysis_id,
                        u.issue_type,
                        u.description,
                        u.reason_unresolved,
                        u.speaker_name,
                        json.dumps(u.sentence_ids),
                        json.dumps(u.source_lines),
                    )
                    for u in unresolved_points
                ],
            )

        # Risks & dependencies
        risks = getattr(analysis_result, "risks_and_dependencies", [])
        if risks:
            conn.executemany(
                """
                INSERT INTO risks_dependencies (
                    meeting_id, analysis_id, item_type, description, impact_level,
                    related_action_ids_json, speaker_name, sentence_ids_json, source_lines_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(meeting_id),
                        analysis_id,
                        r.item_type,
                        r.description,
                        r.impact_level,
                        json.dumps(r.related_action_ids),
                        r.speaker_name,
                        json.dumps(r.sentence_ids),
                        json.dumps(r.source_lines),
                    )
                    for r in risks
                ],
            )

        # Update parent meeting summary & analyzed status
        conn.execute(
            """
            UPDATE meetings
            SET summary = ?, status = 'analyzed', updated_at = datetime('now')
            WHERE id = ?;
            """,
            (getattr(analysis_result, "summary", None), int(meeting_id)),
        )
        conn.commit()

    logger.info("Saved completed analysis id=%s for meeting_id=%s", analysis_id, meeting_id)
    return analysis_id


def mark_analysis_failed(
    meeting_id: int,
    error_message: str,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Record a failed analysis state strictly for a meeting owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        conn.execute(
            """
            UPDATE meeting_analyses
            SET analysis_status = 'failed',
                error_message = ?,
                updated_at = datetime('now')
            WHERE meeting_id = ?
              AND EXISTS (SELECT 1 FROM meetings m WHERE m.id = ? AND m.workspace_id = ?);
            """,
            (str(error_message)[:1000], int(meeting_id), int(meeting_id), ws_id),
        )
        conn.commit()


def _hydrate_citation_fields(row_dict: dict[str, Any]) -> dict[str, Any]:
    """Expand JSON citation columns into clean Python lists on a row dict."""
    if "sentence_ids_json" in row_dict:
        row_dict["sentence_ids"] = _json_loads_list(row_dict.get("sentence_ids_json"))
    if "source_lines_json" in row_dict:
        row_dict["source_lines"] = _json_loads_list(row_dict.get("source_lines_json"))
    if "related_action_ids_json" in row_dict:
        row_dict["related_action_ids"] = _json_loads_list(row_dict.get("related_action_ids_json"))
    return row_dict


def get_meeting_analysis(
    meeting_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return the complete analysis bundle for a meeting owned by ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        meeting_row = conn.execute(
            """
            SELECT id, workspace_id, title, meeting_date, participants, description, summary, status,
                   COALESCE(input_source, 'text') AS input_source,
                   COALESCE(transcription_status, 'not_started') AS transcription_status,
                   audio_file_path, extracted_audio_path, video_file_path,
                   transcription_provider, transcription_model,
                   created_at, updated_at
            FROM meetings
            WHERE id = ? AND workspace_id = ?;
            """,
            (int(meeting_id), ws_id),
        ).fetchone()
        if meeting_row is None:
            return None

        analysis_row = conn.execute(
            "SELECT * FROM meeting_analyses WHERE meeting_id = ?;", (int(meeting_id),)
        ).fetchone()
        analysis_dict: dict[str, Any] | None = None
        if analysis_row is not None:
            analysis_dict = dict(analysis_row)
            analysis_dict["main_topics"] = _json_loads_list(analysis_dict.get("main_topics_json"))
            analysis_dict["key_outcomes"] = _json_loads_list(analysis_dict.get("key_outcomes_json"))

        discussion_rows = [
            _hydrate_citation_fields(dict(r))
            for r in conn.execute(
                "SELECT * FROM discussion_points WHERE meeting_id = ? ORDER BY id ASC;",
                (int(meeting_id),),
            ).fetchall()
        ]
        decision_rows = [
            _hydrate_citation_fields(dict(r))
            for r in conn.execute(
                "SELECT * FROM decisions WHERE meeting_id = ? ORDER BY id ASC;",
                (int(meeting_id),),
            ).fetchall()
        ]
        action_rows = [
            _hydrate_citation_fields(dict(r))
            for r in conn.execute(
                "SELECT * FROM action_items WHERE meeting_id = ? ORDER BY id ASC;",
                (int(meeting_id),),
            ).fetchall()
        ]
        unresolved_rows = [
            _hydrate_citation_fields(dict(r))
            for r in conn.execute(
                "SELECT * FROM unresolved_points WHERE meeting_id = ? ORDER BY id ASC;",
                (int(meeting_id),),
            ).fetchall()
        ]
        risk_rows = [
            _hydrate_citation_fields(dict(r))
            for r in conn.execute(
                "SELECT * FROM risks_dependencies WHERE meeting_id = ? ORDER BY id ASC;",
                (int(meeting_id),),
            ).fetchall()
        ]
        sentence_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT sentence_id, speaker_name, timestamp_label, source_line_number,
                       original_text, cleaned_text, raw_text
                FROM transcripts
                WHERE meeting_id = ?
                ORDER BY COALESCE(sentence_order, line_order) ASC, id ASC;
                """,
                (int(meeting_id),),
            ).fetchall()
        ]

    return {
        "meeting": dict(meeting_row),
        "analysis": analysis_dict,
        "discussion_points": discussion_rows,
        "decisions": decision_rows,
        "action_items": action_rows,
        "unresolved_points": unresolved_rows,
        "risks_dependencies": risk_rows,
        "sentences": sentence_rows,
    }


def list_decisions(
    meeting_id: int | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return extracted decisions strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if meeting_id is not None:
            rows = conn.execute(
                """
                SELECT d.*, m.title AS meeting_title, m.meeting_date
                FROM decisions d
                INNER JOIN meetings m ON m.id = d.meeting_id
                WHERE d.meeting_id = ? AND m.workspace_id = ?
                ORDER BY d.id ASC;
                """,
                (int(meeting_id), ws_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT d.*, m.title AS meeting_title, m.meeting_date
                FROM decisions d
                INNER JOIN meetings m ON m.id = d.meeting_id
                WHERE m.workspace_id = ?
                ORDER BY d.id DESC;
                """,
                (ws_id,),
            ).fetchall()
    return [_hydrate_citation_fields(dict(r)) for r in rows]


def list_unresolved_points(
    meeting_id: int | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return unresolved discussion points strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if meeting_id is not None:
            rows = conn.execute(
                """
                SELECT u.*, m.title AS meeting_title, m.meeting_date
                FROM unresolved_points u
                INNER JOIN meetings m ON m.id = u.meeting_id
                WHERE u.meeting_id = ? AND m.workspace_id = ?
                ORDER BY u.id ASC;
                """,
                (int(meeting_id), ws_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT u.*, m.title AS meeting_title, m.meeting_date
                FROM unresolved_points u
                INNER JOIN meetings m ON m.id = u.meeting_id
                WHERE m.workspace_id = ?
                ORDER BY u.id DESC;
                """,
                (ws_id,),
            ).fetchall()
    return [_hydrate_citation_fields(dict(r)) for r in rows]


def list_risks_dependencies(
    meeting_id: int | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return extracted risks and dependencies strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if meeting_id is not None:
            rows = conn.execute(
                """
                SELECT r.*, m.title AS meeting_title, m.meeting_date
                FROM risks_dependencies r
                INNER JOIN meetings m ON m.id = r.meeting_id
                WHERE r.meeting_id = ? AND m.workspace_id = ?
                ORDER BY r.id ASC;
                """,
                (int(meeting_id), ws_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.*, m.title AS meeting_title, m.meeting_date
                FROM risks_dependencies r
                INNER JOIN meetings m ON m.id = r.meeting_id
                WHERE m.workspace_id = ?
                ORDER BY r.id DESC;
                """,
                (ws_id,),
            ).fetchall()
    return [_hydrate_citation_fields(dict(r)) for r in rows]


def update_meeting_metadata(
    meeting_id: int,
    title: str,
    meeting_date: str | None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Safely update a meeting's title and date strictly inside ``workspace_id``."""
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Meeting title cannot be empty.")
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        cursor = conn.execute(
            """
            UPDATE meetings
            SET title = ?,
                meeting_date = ?,
                updated_at = datetime('now')
            WHERE id = ? AND workspace_id = ?;
            """,
            (clean_title, meeting_date, int(meeting_id), ws_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def create_action_item(
    meeting_id: int,
    task_description: str,
    owner_name: str | None = None,
    deadline: str | None = None,
    priority: str = "medium",
    completion_status: str = "open",
    approval_status: str = "approved",
    discussion_context: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Create a manual action item linked to a meeting owned by ``workspace_id``."""
    clean_task = task_description.strip()
    if not clean_task:
        raise ValueError("Task description cannot be empty.")

    norm_priority = priority.strip().lower()
    if norm_priority not in {"low", "medium", "high", "critical"}:
        raise ValueError(f"Invalid priority '{priority}'.")

    norm_status = completion_status.strip().lower()
    if norm_status not in {"open", "in_progress", "completed", "blocked"}:
        raise ValueError(f"Invalid completion status '{completion_status}'.")

    norm_approval = approval_status.strip().lower()
    if norm_approval not in {"pending", "approved", "rejected", "needs_review"}:
        raise ValueError(f"Invalid approval status '{approval_status}'.")

    clean_owner = owner_name.strip() if owner_name and owner_name.strip() else None
    if clean_owner and clean_owner.lower() in {"unassigned", "none", "null", "unknown", "n/a", "tbd"}:
        clean_owner = None
    clean_deadline = deadline.strip() if deadline and deadline.strip() else None
    if clean_deadline and clean_deadline.lower() in {"not specified", "none", "null", "unknown", "n/a", "tbd"}:
        clean_deadline = None
    clean_context = discussion_context.strip() if discussion_context and discussion_context.strip() else None
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        meeting_exists = conn.execute(
            "SELECT id FROM meetings WHERE id = ? AND workspace_id = ?;",
            (int(meeting_id), ws_id),
        ).fetchone()
        if meeting_exists is None:
            raise ValueError(f"Meeting #{meeting_id} not found.")

        existing_count = int(
            conn.execute("SELECT COUNT(*) FROM action_items WHERE meeting_id = ?;", (int(meeting_id),)).fetchone()[0]
        )
        action_code = f"M{int(meeting_id)}-T{existing_count + 1:02d}"
        completed_expr = "datetime('now')" if norm_status == "completed" else "NULL"
        cursor = conn.execute(
            f"""
            INSERT INTO action_items (
                meeting_id, action_code, task_description, owner_name, deadline,
                priority, approval_status, completion_status, discussion_context,
                is_user_edited, is_manual, completed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, {completed_expr});
            """,
            (
                int(meeting_id),
                action_code,
                clean_task,
                clean_owner,
                clean_deadline,
                norm_priority,
                norm_approval,
                norm_status,
                clean_context,
            ),
        )
        new_id = int(cursor.lastrowid)
        conn.commit()
    logger.info("Created manual action item id=%s (%s) for meeting_id=%s", new_id, action_code, meeting_id)
    return new_id


def update_action_item_status(
    action_item_id: int,
    completion_status: str,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update only an action item's status strictly inside ``workspace_id``."""
    norm_status = completion_status.strip().lower()
    if norm_status not in {"open", "in_progress", "completed", "blocked"}:
        raise ValueError(f"Invalid completion status '{completion_status}'.")
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        cursor = conn.execute(
            """
            UPDATE action_items
            SET completion_status = ?,
                completed_at = CASE
                    WHEN ? = 'completed' THEN COALESCE(completed_at, datetime('now'))
                    ELSE NULL
                END,
                is_user_edited = CASE WHEN is_manual = 1 THEN is_user_edited ELSE 1 END,
                updated_at = datetime('now')
            WHERE id = ?
              AND EXISTS (SELECT 1 FROM meetings m WHERE m.id = action_items.meeting_id AND m.workspace_id = ?);
            """,
            (norm_status, norm_status, int(action_item_id), ws_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_action_item(
    action_item_id: int,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete an action item strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        cursor = conn.execute(
            """
            DELETE FROM action_items
            WHERE id = ?
              AND EXISTS (SELECT 1 FROM meetings m WHERE m.id = action_items.meeting_id AND m.workspace_id = ?);
            """,
            (int(action_item_id), ws_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def list_acknowledged_reminder_keys(
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> set[tuple[int, str, str]]:
    """Return persisted reminder dismissals strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        rows = conn.execute(
            """
            SELECT a.id, a.dismissed_reminders_json
            FROM action_items a
            INNER JOIN meetings m ON m.id = a.meeting_id
            WHERE m.workspace_id = ? AND a.dismissed_reminders_json IS NOT NULL;
            """,
            (ws_id,),
        ).fetchall()
    result: set[tuple[int, str, str]] = set()
    for row in rows:
        item_id = int(row["id"])
        entries = _json_loads_list(row["dismissed_reminders_json"])
        for entry in entries:
            if isinstance(entry, dict) and entry.get("reminder_type") and entry.get("due_key") is not None:
                result.add((item_id, str(entry["reminder_type"]), str(entry["due_key"])))
    return result


def acknowledge_reminder(
    action_item_id: int,
    reminder_type: str,
    due_key: str,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Persist a reminder acknowledgement strictly inside ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        row = conn.execute(
            """
            SELECT a.dismissed_reminders_json
            FROM action_items a
            INNER JOIN meetings m ON m.id = a.meeting_id
            WHERE a.id = ? AND m.workspace_id = ?;
            """,
            (int(action_item_id), ws_id),
        ).fetchone()
        if row is None:
            return False
        entries = _json_loads_list(row["dismissed_reminders_json"])
        rem_t = str(reminder_type)
        d_key = str(due_key)
        for entry in entries:
            if isinstance(entry, dict) and entry.get("reminder_type") == rem_t and entry.get("due_key") == d_key:
                return False
        entries.append({"reminder_type": rem_t, "due_key": d_key})
        conn.execute(
            "UPDATE action_items SET dismissed_reminders_json = ? WHERE id = ?;",
            (json.dumps(entries), int(action_item_id)),
        )
        conn.commit()
        return True


def list_all_meeting_analyses(
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return complete hydrated analysis bundles strictly for ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        ids = [
            int(r["id"])
            for r in conn.execute(
                """
                SELECT id FROM meetings
                WHERE workspace_id = ?
                ORDER BY COALESCE(NULLIF(meeting_date, ''), date(created_at)) DESC, id DESC;
                """,
                (ws_id,),
            ).fetchall()
        ]
    bundles: list[dict[str, Any]] = []
    for mid in ids:
        bundle = get_meeting_analysis(mid, workspace_id=ws_id, db_path=target_path)
        if bundle is not None:
            bundles.append(bundle)
    return bundles


def update_action_item(
    action_item_id: int,
    task_description: str,
    owner_name: str | None,
    deadline: str | None,
    priority: str,
    completion_status: str,
    approval_status: str | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update user-editable action item fields strictly inside ``workspace_id``."""
    clean_task = task_description.strip()
    if not clean_task:
        raise ValueError("Task description cannot be empty.")

    norm_priority = priority.strip().lower()
    if norm_priority not in {"low", "medium", "high", "critical"}:
        raise ValueError(f"Invalid priority '{priority}'.")

    norm_status = completion_status.strip().lower()
    if norm_status not in {"open", "in_progress", "completed", "blocked"}:
        raise ValueError(f"Invalid completion status '{completion_status}'.")

    norm_approval: str | None = None
    if approval_status is not None:
        norm_approval = approval_status.strip().lower()
        if norm_approval not in {"pending", "approved", "rejected", "needs_review"}:
            raise ValueError(f"Invalid approval status '{approval_status}'.")

    clean_owner = owner_name.strip() if owner_name and owner_name.strip() else None
    if clean_owner and clean_owner.lower() in {"unassigned", "none", "null", "unknown", "n/a", "tbd"}:
        clean_owner = None
    clean_deadline = deadline.strip() if deadline and deadline.strip() else None
    if clean_deadline and clean_deadline.lower() in {"not specified", "none", "null", "unknown", "n/a", "tbd"}:
        clean_deadline = None
    ws_id = _resolve_ws(workspace_id)

    target_path = Path(db_path) if db_path is not None else DB_PATH
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        if norm_approval is not None:
            cursor = conn.execute(
                """
                UPDATE action_items
                SET task_description = ?,
                    owner_name = ?,
                    deadline = ?,
                    priority = ?,
                    completion_status = ?,
                    approval_status = ?,
                    completed_at = CASE
                        WHEN ? = 'completed' THEN COALESCE(completed_at, datetime('now'))
                        ELSE NULL
                    END,
                    is_user_edited = CASE WHEN is_manual = 1 THEN is_user_edited ELSE 1 END,
                    updated_at = datetime('now')
                WHERE id = ?
                  AND EXISTS (SELECT 1 FROM meetings m WHERE m.id = action_items.meeting_id AND m.workspace_id = ?);
                """,
                (
                    clean_task,
                    clean_owner,
                    clean_deadline,
                    norm_priority,
                    norm_status,
                    norm_approval,
                    norm_status,
                    int(action_item_id),
                    ws_id,
                ),
            )
        else:
            cursor = conn.execute(
                """
                UPDATE action_items
                SET task_description = ?,
                    owner_name = ?,
                    deadline = ?,
                    priority = ?,
                    completion_status = ?,
                    completed_at = CASE
                        WHEN ? = 'completed' THEN COALESCE(completed_at, datetime('now'))
                        ELSE NULL
                    END,
                    is_user_edited = CASE WHEN is_manual = 1 THEN is_user_edited ELSE 1 END,
                    updated_at = datetime('now')
                WHERE id = ?
                  AND EXISTS (SELECT 1 FROM meetings m WHERE m.id = action_items.meeting_id AND m.workspace_id = ?);
                """,
                (clean_task, clean_owner, clean_deadline, norm_priority, norm_status, norm_status, int(action_item_id), ws_id),
            )
        conn.commit()
        return cursor.rowcount > 0


def list_action_items(
    meeting_id: int | None = None,
    workspace_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return action items strictly scoped to ``workspace_id``."""
    ws_id = _resolve_ws(workspace_id)
    target_path = Path(db_path) if db_path is not None else DB_PATH
    if meeting_id is not None:
        where_sql = "WHERE m.workspace_id = ? AND a.meeting_id = ?"
        params: tuple[Any, ...] = (ws_id, int(meeting_id))
    else:
        where_sql = "WHERE m.workspace_id = ?"
        params = (ws_id,)
    with get_connection(target_path) as conn:
        _apply_schema_migrations(conn)
        rows = conn.execute(
            f"""
            SELECT
                a.id,
                a.meeting_id,
                a.action_code,
                m.title AS meeting_title,
                m.meeting_date,
                a.task_description,
                a.owner_name,
                a.deadline,
                a.priority,
                a.completion_status,
                a.approval_status,
                a.discussion_context,
                a.source_excerpt,
                a.sentence_ids_json,
                a.source_lines_json,
                a.ai_original_task,
                a.ai_original_owner,
                a.ai_original_deadline,
                a.ai_original_priority,
                a.is_user_edited,
                COALESCE(a.is_manual, 0) AS is_manual,
                a.completed_at,
                a.created_at,
                a.updated_at
            FROM action_items a
            INNER JOIN meetings m ON m.id = a.meeting_id
            {where_sql}
            ORDER BY
                CASE WHEN a.deadline IS NULL OR a.deadline = '' THEN 1 ELSE 0 END,
                a.deadline ASC,
                a.id DESC;
            """,
            params,
        ).fetchall()
    return [_hydrate_citation_fields(dict(row)) for row in rows]
