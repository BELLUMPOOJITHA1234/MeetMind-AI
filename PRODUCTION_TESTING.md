# MeetMind AI v1.2.0 — Production Testing & Verification Checklist

## 1. Automated Verification (Run Locally Before Every Release)

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m compileall -q app.py config.py database modules services utils ui tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Automated Test Suites
| Suite | Verifies |
|---|---|
| `tests/test_transcript_processor.py` | Speaker parsing, sentence IDs, line numbers, edge cases |
| `tests/test_phase4_analysis.py` | AI JSON validation, retries, DB persistence, exports |
| `tests/test_audio_recording.py` | Audio validation, storage containment, 8-table migration |
| `tests/test_phase5_media_upload.py` | Audio/video validation, FFmpeg handling, PyAV 19+ decoder |
| `tests/test_phase6_live_meeting.py` | Live mic component JS, signal checks, silence blocking |
| `tests/test_phase7_workspace.py` | Deadlines, reminders, search/filter/sort, manual CRUD, evaluation |
| `tests/test_phase8_integration.py` | E2E Workflows A–E, HTTP 400–500 redaction, SQLi, backup/restore |
| `tests/test_workspace_isolation.py` | Token HMAC, cross-workspace isolation & deletes, rate limiter, DB copy migration |
| `tests/test_production_readiness.py` | v1.2.0 version, `legacy_local` block, Docker/Render config audit, dual `AppTest` sessions, restart persistence |

---

## 2. Live Production HTTPS Verification Checklist

Run these checks manually on the deployed Render URL using **synthetic test data only** (never real private meetings):

### A. Public Access & Dual-Browser Workspace Isolation
- [ ] Open `https://<your-app>.onrender.com` in **Normal Browser Window (Person A)** — loads directly with **no login or password prompt**.
- [ ] Open the same URL in **Incognito / Private Window (Person B)** — loads directly with a **different** workspace code in the sidebar.
- [ ] Person A uploads a test meeting (`Alpha Test`).
- [ ] Person B refreshes — confirms **0 meetings** visible (cannot see `Alpha Test` in Dashboard, History, Search, Action Items, or Evaluation).
- [ ] Person B uploads `Beta Test` — Person A refreshes and confirms only `Alpha Test` is visible.

### B. Audio Upload, Video Extraction & Live Recording
- [ ] Upload a short test `.wav`/`.mp3` audio file → verify playback → transcribe via **Gemini** → analyze → save.
- [ ] Upload a short test `.mp4` video file → click **Extract Audio** (tests FFmpeg in Docker!) → transcribe → analyze.
- [ ] Open **Live Meeting** over **HTTPS** → grant microphone permission → record 10s speech → confirm non-zero Peak Signal and audible playback → transcribe & analyze.

### C. Action Items, Evaluation & Granular Deletes
- [ ] Create a manual task, edit owner/deadline, mark **Completed**, reopen, and verify KPIs & charts update.
- [ ] Open **Evaluation** and confirm real metrics and missing owner/deadline warnings reflect only the active workspace.
- [ ] Delete audio file only, video file only, analysis only, individual action item, and one meeting (verify two-step confirmations show the meeting title).
- [ ] Click **Clear My Workspace** in Person A → confirm Person A is empty while Person B's `Beta Test` remains **100% intact**.

### D. Persistence & Restart Check
- [ ] Trigger a manual restart/redeploy in Render Dashboard.
- [ ] Refresh Person B's browser — confirm `Beta Test`, transcript, recording, and analysis **survived the restart** with the same workspace cookie.
- [ ] Verify `/_stcore/health` returns `ok` and **Backup & Recovery** is NOT visible in the public sidebar.
