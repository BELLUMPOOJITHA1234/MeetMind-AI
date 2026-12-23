# MeetMind AI — Database Backup & Recovery Guide

MeetMind AI stores all structured data in SQLite (`data/meetmind.db`) across **8** core tables:
`meetings`, `transcripts`, `decisions`, `action_items`, `meeting_analyses`, `discussion_points`, `unresolved_points`, and `risks_dependencies`.

> **Note:** Both `data/meetmind.db` and `data/backups/` are excluded from Git via `.gitignore` to protect private meeting content.

---

## 1. Creating a Backup (In-App — Recommended)

1. Open **Backup & Recovery** from the sidebar.
2. Optionally enter a short label (e.g., `before_upgrade`).
3. Click **Create Backup Now**.
4. MeetMind AI uses Python's transaction-safe **`sqlite3.Connection.backup()`** API to snapshot the database cleanly even while the app is running.
5. Every backup is automatically validated for:
   - Valid SQLite 3 file header
   - `PRAGMA integrity_check` = `ok`
   - Presence of all 8 core tables
   - `PRAGMA foreign_key_check` = `0` violations
6. Click **Download Backup (.db)** to keep an offline copy outside your machine.

---

## 2. Restoring a Backup (In-App)

1. Open **Backup & Recovery**.
2. Choose either a saved local backup from `data/backups/` or upload an external `.db` file.
3. Review the automated validation summary (integrity, FK errors, meeting/analysis/task counts).
4. Check the explicit confirmation checkbox and click **Confirm Restore**.
5. MeetMind AI **automatically creates a `pre_restore` safety backup** of your current live database before copying any data.
6. After restore, the app runs a second post-restore integrity check to verify success.

---

## 3. Command-Line Backup & Recovery

Create a backup without starting Streamlit:
```powershell
.\.venv\Scripts\python.exe -c "from utils.db_backup import create_backup; print(create_backup(label='cli'))"
```

Validate an existing backup file:
```powershell
.\.venv\Scripts\python.exe -c "from utils.db_backup import validate_backup_file; print(validate_backup_file('data/backups/<filename>.db'))"
```

Restore safely from CLI (creates automatic `pre_restore` safety backup):
```powershell
.\.venv\Scripts\python.exe -c "from utils.db_backup import restore_backup; print(restore_backup('data/backups/<filename>.db', create_safety_backup=True))"
```

---

## 4. Media Files Reminder

Audio recordings (`data/recordings/`) and uploaded videos (`data/videos/`) are stored on disk separately from SQLite. For a complete machine migration or full disaster recovery, copy all three folders together:
- `data/meetmind.db` (or latest verified backup)
- `data/recordings/`
- `data/videos/`
