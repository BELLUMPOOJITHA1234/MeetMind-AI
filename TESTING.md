# MeetMind AI — Testing Guide

## 1. Automated Verification Commands

Run syntax compilation and the complete automated test suite from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m compileall -q app.py config.py database modules services utils ui tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Automated Test Modules

| File | Coverage |
|---|---|
| `tests/test_transcript_processor.py` | Transcript cleaning, speaker attribution, sentence IDs (`S001`...), line numbers, edge cases |
| `tests/test_phase4_analysis.py` | AI provider mocking, JSON validation, retries, DB persistence, action editing, PDF/CSV exports |
| `tests/test_audio_recording.py` | Audio validation, secure storage, migration safety (8-table invariant), STT status, delete cleanup |
| `tests/test_phase5_media_upload.py` | Audio/video upload validation, duplicate hash guard, PyAV 19+ decoding, FFmpeg handling |
| `tests/test_phase6_live_meeting.py` | `st.components.v2` ShadowRoot-safe JS checks, multi-channel capture, signal analysis, silence blocking |
| `tests/test_phase7_workspace.py` | Deadline parsing & buckets, deduplicated reminders, transcript search/filter/sort, manual action CRUD, evaluation engine |
| `tests/test_phase8_integration.py` | End-to-end Workflows A–E, Gemini HTTP 400–500 & secret redaction, SQLi/path-traversal checks, backup/restore, all 8 pages `AppTest` |

---

## 2. Manual End-to-End Checklist (Real Hardware & Live APIs)

Automated tests mock external API calls and never simulate physical microphones. Perform these manual checks before release:

### Workflow A — Audio Meeting
- [ ] Upload a real `.wav`/`.mp3` meeting recording in **Upload Meeting**.
- [ ] Confirm audio playback is audible and signal metrics show non-zero peak.
- [ ] Transcribe using **Faster-Whisper** (and optionally **Gemini**).
- [ ] Review/edit transcript, run **Analyze Meeting**, and verify decisions, action items, unresolved issues, risks, PDF/CSV exports.

### Workflow B — Video Meeting
- [ ] Confirm `ffmpeg -version` succeeds on this machine.
- [ ] Upload a real `.mp4`/`.mov` meeting video.
- [ ] Click **Extract Audio**, verify extracted audio playback, transcribe, and analyze.
- [ ] Open **Meeting History → Open Details** and verify video + extracted audio + analysis are all visible.

### Workflow C — Live Meeting Recording (Physical Microphone Required)
- [ ] Open **Live Meeting** in Microsoft Edge or Google Chrome on `http://localhost:8501`.
- [ ] Grant microphone permission and speak normally for 10–15 seconds.
- [ ] Stop recording and verify **non-zero Peak Signal** and audible playback.
- [ ] Save, transcribe, analyze with Gemini, and verify persistence in **Meeting History**.

### Workflow D — Action Item Management & Restart Persistence
- [ ] Open **Action Items**, create a manual `Critical` task, edit owner/deadline, mark **Completed**.
- [ ] Verify dashboard KPI cards and charts update immediately.
- [ ] Stop and restart `streamlit run app.py`, then confirm changes persisted in SQLite.

### Workflow E — Evaluation & Backup
- [ ] Open **Evaluation** and confirm real metrics, warnings, and `TP/FP/FN` calculator work cleanly.
- [ ] Open **Backup & Recovery**, create a timestamped backup, download the `.db` file, and confirm integrity reports `OK` with `0 FK errors`.
