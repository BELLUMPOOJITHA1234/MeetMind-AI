# MeetMind AI

**Intelligent Meeting Conversation Analyzer & Action-Item Extraction**  
Version `1.0.0-phase8` • Built for **IGNITE 2026 – Advanced Problem Statement 7**

MeetMind AI is a full-stack Python & Streamlit platform that captures or ingests meeting conversations (text transcripts, audio files, video files, and live browser microphone recordings), transcribes speech offline or via cloud AI, extracts grounded summaries/decisions/action items/risks with source sentence traceability (`S001`, `S002`, ...), tracks deadlines with duplicate-free reminders, evaluates extraction quality, and protects data with transaction-safe SQLite backups.

---

## Core Modules

1. **Dashboard** — Real SQLite KPIs, meeting activity chart, recent meetings table, and quick navigation.
2. **Live Meeting** — Custom `st.components.v2` `AudioWorklet` + `MediaRecorder` microphone capture with device selector, live signal metering, strict silent-audio blocking, and direct STT/analysis flow.
3. **Upload Meeting** — Supports `.txt`/`.md`/`.csv` transcripts, `.wav`/`.mp3`/`.m4a`/`.ogg`/`.webm` audio, and `.mp4`/`.mov`/`.mkv`/`.webm` video (with FFmpeg audio extraction when installed and SHA-256 duplicate protection).
4. **Meeting Analysis** — Gemini (`gemini-3.5-flash-lite`) or OpenAI-compatible structured analysis extracting Executive Summary, Discussion Points, Decisions, Action Items, Unresolved Issues, Risks & Dependencies, and Speaker Insights, plus PDF and CSV exports.
5. **Meeting History & Details** — Full-text search across titles, speakers, and transcript content; date & status filtering; sorting; pagination; audio/video playback; and complete single-meeting detail inspection.
6. **Action Items & Reminders** — Manual + AI action item CRUD (`Low`, `Medium`, `High`, `Critical`), preserved AI original values, 8 KPI cards, 4 Plotly progress charts, and local-timezone deduplicated reminders (no external emails sent).
7. **Meeting Evaluation** — Real-data quality evaluation across 8 dimensions (discussion, decisions, actions, owner ID, deadline ID, unresolved issues, risks, transcript coverage) plus interactive Gold-Standard Precision/Recall/F1 calculator.
8. **Backup & Recovery** — Atomic timestamped SQLite backups (`sqlite3.Connection.backup()`), integrity & foreign-key validation, offline `.db` downloads, and confirmed restores with automatic `pre_restore` safety backups.

---

## Quick Start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEY
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Documentation

- [DEPLOYMENT.md](DEPLOYMENT.md) — Environment setup, FFmpeg, Whisper caching, Streamlit Cloud & production checklist.
- [TESTING.md](TESTING.md) — Automated test suite commands and manual end-to-end verification checklist (including physical microphone recording).
- [BACKUP_AND_RECOVERY.md](BACKUP_AND_RECOVERY.md) — SQLite backup, validation, recovery procedures, and disaster-recovery guidance.

---

## Security Highlights

- API keys are loaded strictly from environment variables (`.env` is gitignored) and redacted from error messages/logs.
- Parameterized SQLite queries prevent SQL injection.
- File uploads validate extensions, MIME types, sizes, empty payloads, and audio signal content.
- Path traversal is blocked on audio, video, and backup file paths.
- Destructive operations (deleting meetings/tasks, restoring backups) require explicit two-step confirmation.
- No fake transcripts, fake owners, fake deadlines, or synthetic evaluation scores are ever generated.
