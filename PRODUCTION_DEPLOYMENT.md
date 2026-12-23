# MeetMind AI v1.2.0 — Production Deployment Guide

This guide covers deploying **MeetMind AI v1.2.0** to **Render** using Docker and a Persistent Disk mounted at `/app/data`.

> **Important:** Deploying publicly on Render Starter + Persistent Disk incurs recurring hosting charges (see Resource & Cost Estimates below). Do not commit `.env`, `data/`, recordings, videos, or SQLite files to Git.

---

## 1. Production Architecture Overview

- **Public Access (No Login):** Visitors open the HTTPS URL directly — zero registration, username, password, or access-code gate.
- **Private Anonymous Workspaces:** Every visitor automatically gets an isolated workspace identified server-side via HMAC-SHA256 signed cookies (`mm_ws_token`).
- **Storage Layout on Persistent Disk (`/app/data`):**
  - `/app/data/meetmind.db` — SQLite database (8 core tables, foreign keys enabled).
  - `/app/data/recordings/` — Saved audio recordings & extracted WAV tracks.
  - `/app/data/videos/` — Uploaded original video files.
  - `/app/data/backups/` — Timestamped atomic backups (admin-only).
  - `/app/data/.workspace_secret` — Fallback HMAC signing secret if `MEETMIND_WORKSPACE_SECRET` env var is unset.
- **Default STT Engine:** `STT_PROVIDER=gemini` (keeps RAM usage low for Render Starter 512 MB).
- **Video Audio Extraction:** System `ffmpeg` is installed directly inside the Docker image.
- **Health Check:** `GET /_stcore/health`

---

## 2. Resource & Cost Assessment (Estimates Subject to Change)

| Option | RAM / CPU | STT Engine | Disk | Approx. Monthly Cost | Recommended For |
|---|---|---|---|---|---|
| **Render Starter** *(default in `render.yaml`)* | 512 MB RAM / 0.5 CPU | `gemini` (cloud) | 2 GB SSD | ~\$7.00 + ~\$0.50 = **~\$7.50/mo** | Initial public release, light–moderate concurrent visitors |
| **Render Standard** *(with `INSTALL_WHISPER=1`)* | 2 GB RAM / 1 CPU | `faster_whisper` or `gemini` | 5 GB SSD | ~\$25.00 + ~\$1.25 = **~\$26.25/mo** | Offline server-side Whisper transcription & heavier concurrency |

> **Why `faster-whisper` is NOT enabled by default in `Dockerfile`:** The `base` Whisper model + PyAV + pandas + Streamlit requires ~1.2–1.8 GB RAM and risks Out-Of-Memory crashes on a 512 MB Starter instance. Switch to `INSTALL_WHISPER=1` + `STT_PROVIDER=faster_whisper` only on a 2 GB+ RAM plan.

### Scaling & Concurrency Notes
- **SQLite concurrency:** Ideal for low-to-moderate concurrent anonymous traffic (single container instance). Keep **1 instance** while using SQLite + persistent disk.
- **Rate limiting:** In-memory sliding window (`utils/rate_limiter.py`) is per-process and resets on restart; adequate for a single container. Move to Redis if scaling to multiple replicas.
- **Persistent disk:** Render attaches a persistent disk to a single instance only; plan scheduled offline backups before upgrading plans or resizing disks.

---

## 3. Step-by-Step Deployment Procedure

1. **Create a private Git repository** (never commit `.env` or `data/`).
2. **Verify pre-deployment checks locally:**
   ```powershell
   .\.venv\Scripts\python.exe -m compileall -q app.py config.py database modules services utils ui tests
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
3. **Follow [RENDER_SETUP.md](RENDER_SETUP.md)** to deploy via `render.yaml` Blueprint.
4. **Configure `GEMINI_API_KEY`** securely inside Render Dashboard (**Environment** tab).
5. **Confirm `MEETMIND_WORKSPACE_SECRET`** is persisted in Render Dashboard (auto-generated via `generateValue: true` — **never rotate unintentionally**, or existing visitors lose access to their cookies/workspaces).
6. **Verify health check** (`https://<your-service>.onrender.com/_stcore/health` returns `ok`).
7. **Run [PRODUCTION_TESTING.md](PRODUCTION_TESTING.md)** dual-browser checklist over the live HTTPS URL.

---

## 4. Monitoring, Backups & Recovery

- **Logs:** Monitor Render **Logs** tab for HTTP `429`/`5xx`, FFmpeg extraction failures, or workspace provisioning anomalies. Secrets are automatically redacted.
- **Automated / Manual Backups:** Use Render Shell to run an atomic backup:
  ```bash
  python -c "from utils.db_backup import create_backup; print(create_backup(label='prod_manual'))"
  ```
- **Restore Safety:** Restore operations require `MEETMIND_ENABLE_ADMIN_BACKUP=true` temporarily (or CLI via Render Shell) and automatically create a `pre_restore` safety backup before replacing `meetmind.db`. Always disable `MEETMIND_ENABLE_ADMIN_BACKUP=false` immediately afterward.

---

## 5. Rollback Procedure

1. In Render Dashboard → **Events / Deploys**, select the last known healthy deployment and click **Rollback**.
2. Because `MEETMIND_WORKSPACE_SECRET` and `/app/data` live outside the container image, all visitor workspaces, cookies, meetings, recordings, and videos remain intact.
3. If a schema migration caused an issue, restore the `pre_restore` or latest verified `.db` backup on `/app/data/meetmind.db` via Render Shell before restarting.
