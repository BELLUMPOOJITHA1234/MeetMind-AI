"""Transaction-safe SQLite backup, validation, and recovery utilities (Phase 8).

Uses Python's built-in ``sqlite3.Connection.backup()`` API so backups and restores
are atomic and safe even when SQLite is open.
- Never overwrites the live database without explicit validation and confirmation.
- Automatically creates a timestamped ``pre_restore`` safety backup before restoring.
- Rejects path-traversal attempts outside the configured backups directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any

import config
from database.db_manager import CORE_TABLES

logger = logging.getLogger(__name__)

_SQLITE_MAGIC = b"SQLite format 3\x00"
_SAFE_LABEL_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True)
class BackupValidationResult:
    """Detailed validation report produced before restoring a backup file."""

    valid: bool
    error: str | None = None
    tables: tuple[str, ...] = ()
    missing_tables: tuple[str, ...] = ()
    meeting_count: int = 0
    analysis_count: int = 0
    action_item_count: int = 0
    decision_count: int = 0
    integrity_ok: bool = False
    fk_violations: int = 0


def _resolve_backup_dir(backup_dir: Path | str | None = None) -> Path:
    """Return and ensure the target backup directory exists."""
    target = Path(backup_dir) if backup_dir is not None else config.BACKUPS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def resolve_safe_backup_path(filename: str, backup_dir: Path | str | None = None) -> Path | None:
    """Resolve a backup filename safely inside ``BACKUPS_DIR``, blocking traversal."""
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        logger.warning("Blocked unsafe backup path request: %s", filename)
        return None
    root = _resolve_backup_dir(backup_dir)
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        logger.warning("Blocked backup path outside directory: %s", candidate)
        return None
    if candidate.suffix.lower() != ".db":
        return None
    return candidate


def validate_backup_file(backup_path: Path | str) -> BackupValidationResult:
    """Validate SQLite header, integrity check, core tables, and foreign keys."""
    path = Path(backup_path)
    if not path.is_file():
        return BackupValidationResult(valid=False, error=f"Backup file not found: {path.name}")

    try:
        size = path.stat().st_size
        if size < 100:
            return BackupValidationResult(valid=False, error="File is too small to be a valid SQLite database.")
        with path.open("rb") as fh:
            header = fh.read(16)
        if header != _SQLITE_MAGIC:
            return BackupValidationResult(valid=False, error="File does not have a valid SQLite 3 header.")
    except OSError as exc:
        return BackupValidationResult(valid=False, error=f"Could not read backup file: {exc}")

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(path), timeout=10.0)
        conn.execute("PRAGMA foreign_keys = ON;")

        integrity_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(integrity_row and str(integrity_row[0]).lower() == "ok")
        if not integrity_ok:
            return BackupValidationResult(
                valid=False,
                error=f"SQLite integrity check failed: {integrity_row[0] if integrity_row else 'unknown'}",
            )

        tables = tuple(
            sorted(
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            )
        )
        missing = tuple(t for t in CORE_TABLES if t not in tables)
        if missing:
            return BackupValidationResult(
                valid=False,
                error=f"Backup is missing required MeetMind tables: {', '.join(missing)}",
                tables=tables,
                missing_tables=missing,
                integrity_ok=True,
            )

        fk_violations = len(conn.execute("PRAGMA foreign_key_check;").fetchall())
        meeting_count = int(conn.execute("SELECT COUNT(*) FROM meetings;").fetchone()[0])
        analysis_count = int(conn.execute("SELECT COUNT(*) FROM meeting_analyses;").fetchone()[0])
        action_item_count = int(conn.execute("SELECT COUNT(*) FROM action_items;").fetchone()[0])
        decision_count = int(conn.execute("SELECT COUNT(*) FROM decisions;").fetchone()[0])

        if fk_violations > 0:
            return BackupValidationResult(
                valid=False,
                error=f"Backup contains {fk_violations} foreign-key violation(s).",
                tables=tables,
                meeting_count=meeting_count,
                analysis_count=analysis_count,
                action_item_count=action_item_count,
                decision_count=decision_count,
                integrity_ok=True,
                fk_violations=fk_violations,
            )

        return BackupValidationResult(
            valid=True,
            tables=tables,
            meeting_count=meeting_count,
            analysis_count=analysis_count,
            action_item_count=action_item_count,
            decision_count=decision_count,
            integrity_ok=True,
            fk_violations=0,
        )
    except sqlite3.Error as exc:
        return BackupValidationResult(valid=False, error=f"Invalid SQLite backup: {exc}")
    finally:
        if conn is not None:
            conn.close()


def validate_backup_bytes(raw_bytes: bytes) -> BackupValidationResult:
    """Validate uploaded SQLite backup bytes safely via a temporary file."""
    if not raw_bytes or len(raw_bytes) < 100:
        return BackupValidationResult(valid=False, error="Uploaded file is empty or too small to be a SQLite backup.")
    if raw_bytes[:16] != _SQLITE_MAGIC:
        return BackupValidationResult(valid=False, error="Uploaded file is not a valid SQLite 3 database.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        return validate_backup_file(tmp_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def create_backup(
    db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Create a timestamped, transaction-safe SQLite backup using ``Connection.backup()``."""
    source_path = Path(db_path) if db_path is not None else config.DB_PATH
    if not source_path.is_file():
        raise FileNotFoundError(f"Source database not found: {source_path}")

    dest_dir = _resolve_backup_dir(backup_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    suffix = ""
    if label:
        safe_label = _SAFE_LABEL_RE.sub("_", str(label).strip()).strip("_")[:32]
        if safe_label:
            suffix = f"_{safe_label}"
    backup_path = dest_dir / f"meetmind_backup_{timestamp}{suffix}.db"

    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        src_conn = sqlite3.connect(str(source_path), timeout=15.0)
        dst_conn = sqlite3.connect(str(backup_path), timeout=15.0)
        src_conn.backup(dst_conn)
        dst_conn.commit()
    except sqlite3.Error as exc:
        if backup_path.exists():
            try:
                backup_path.unlink()
            except OSError:
                pass
        raise RuntimeError(f"Failed to create SQLite backup: {exc}") from exc
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()

    validation = validate_backup_file(backup_path)
    if not validation.valid:
        raise RuntimeError(f"Created backup failed validation: {validation.error}")

    logger.info("Created verified SQLite backup: %s (%d bytes)", backup_path.name, backup_path.stat().st_size)
    return {
        "filename": backup_path.name,
        "path": str(backup_path),
        "size_bytes": backup_path.stat().st_size,
        "created_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "meeting_count": validation.meeting_count,
        "analysis_count": validation.analysis_count,
        "action_item_count": validation.action_item_count,
        "decision_count": validation.decision_count,
    }


def list_backups(backup_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """List saved backup files newest-first with size and verified row counts."""
    dest_dir = _resolve_backup_dir(backup_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(dest_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        stat = path.stat()
        val = validate_backup_file(path)
        rows.append(
            {
                "filename": path.name,
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                "valid": val.valid,
                "error": val.error,
                "meeting_count": val.meeting_count,
                "analysis_count": val.analysis_count,
                "action_item_count": val.action_item_count,
                "decision_count": val.decision_count,
            }
        )
    return rows


def restore_backup(
    backup_path: Path | str,
    target_db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
    create_safety_backup: bool = True,
) -> dict[str, Any]:
    """Safely restore a validated backup into the target SQLite database.

    Always validates the backup first and creates a ``pre_restore`` safety backup
    before modifying an existing target database.
    """
    src_path = Path(backup_path)
    validation = validate_backup_file(src_path)
    if not validation.valid:
        raise ValueError(f"Backup validation failed: {validation.error}")

    dst_path = Path(target_db_path) if target_db_path is not None else config.DB_PATH
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    safety_backup: dict[str, Any] | None = None
    if create_safety_backup and dst_path.is_file():
        safety_backup = create_backup(db_path=dst_path, backup_dir=backup_dir, label="pre_restore")

    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        src_conn = sqlite3.connect(str(src_path), timeout=15.0)
        dst_conn = sqlite3.connect(str(dst_path), timeout=15.0)
        src_conn.backup(dst_conn)
        dst_conn.commit()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Database restore failed: {exc}") from exc
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()

    post_check = validate_backup_file(dst_path)
    if not post_check.valid:
        raise RuntimeError(f"Post-restore verification failed: {post_check.error}")

    logger.info("Restored database %s from backup %s", dst_path, src_path.name)
    return {
        "restored_from": src_path.name,
        "safety_backup": safety_backup["filename"] if safety_backup else None,
        "meeting_count": post_check.meeting_count,
        "analysis_count": post_check.analysis_count,
        "action_item_count": post_check.action_item_count,
        "decision_count": post_check.decision_count,
    }


def restore_backup_bytes(
    raw_bytes: bytes,
    target_db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
    create_safety_backup: bool = True,
) -> dict[str, Any]:
    """Validate uploaded SQLite bytes and restore them with an automatic safety backup."""
    validation = validate_backup_bytes(raw_bytes)
    if not validation.valid:
        raise ValueError(f"Uploaded backup validation failed: {validation.error}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        return restore_backup(
            backup_path=tmp_path,
            target_db_path=target_db_path,
            backup_dir=backup_dir,
            create_safety_backup=create_safety_backup,
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
