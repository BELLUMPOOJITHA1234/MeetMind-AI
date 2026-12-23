# MeetMind AI v1.2.0 — Render Setup Guide

This project ships with a ready-to-use `Dockerfile`, `.dockerignore`, `requirements-prod.txt`, and `render.yaml` Blueprint for **Render**.

> **Approval Note:** Do NOT connect or deploy to Render until you are ready to approve hosting costs (Render Starter ~\$7/mo + 2 GB Persistent Disk ~\$0.50/mo ≈ **~\$7.50/mo**, subject to Render pricing).

---

## 1. Prepare a Private Git Repository

Verify no secrets or local private data will be committed before initializing/pushing:

```powershell
# Confirm .gitignore excludes .env, data/, *.db, .venv/
git init
git add .
git status
# Inspect the file list carefully — verify NO .env, NO data/, NO *.db files appear!
```

Push to a **private** GitHub repository once verified.

---

## 2. Deploy via Render Blueprint (`render.yaml`)

1. Log in to [Render](https://dashboard.render.com).
2. Click **New → Blueprint**.
3. Select your private `MeetMind-AI` repository.
4. Render automatically detects `render.yaml` and configures:
   - Service: `meetmind-ai` (Docker, `starter` plan)
   - Persistent Disk: `meetmind-data` (**2 GB**, mounted at `/app/data`)
   - Health Check: `/_stcore/health`
   - Auto-generated persistent secret: `MEETMIND_WORKSPACE_SECRET`
   - Safe public defaults: `MEETMIND_ENABLE_ADMIN_BACKUP=false`, `MEETMIND_USE_LEGACY_LOCAL=false`, `STT_PROVIDER=gemini`
5. When prompted for **`GEMINI_API_KEY`** (`sync: false`), paste your real key directly into Render's Environment UI.
6. Click **Apply** and wait for the Docker build (builds lean image with `ffmpeg` installed; takes ~2–4 minutes).

---

## 3. Optional: Enabling Server-Side `faster-whisper`

Only if you upgrade to a **Render Standard (2 GB RAM, ~\$25/mo)** plan or higher:
1. Pass Docker build argument `INSTALL_WHISPER=1` in Render **Settings → Build & Deploy → Docker Build Args**.
2. Set `STT_PROVIDER=faster_whisper` in **Environment**.
3. Redeploy and monitor RAM usage in Render **Metrics**.

---

## 4. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Health check failed` | Wrong port binding | Verify Docker `CMD` uses `--server.port=${PORT:-8501} --server.address=0.0.0.0` |
| Live mic blocked in browser | HTTP instead of HTTPS | Always open Render's `https://` URL |
| Visitors reset to new workspace after redeploy | `MEETMIND_WORKSPACE_SECRET` changed | Confirm it is pinned as an Environment Variable in Render |
| Out-of-memory (OOM) crash | `faster-whisper` enabled on 512 MB RAM | Switch `STT_PROVIDER=gemini` or upgrade plan to 2 GB RAM |
| Video extraction returns `ffmpeg_missing` | Built without `Dockerfile` | Ensure Render runtime is **Docker** using the repo's `Dockerfile` |
| Gemini `429` or `503` errors | Quota or transient demand | Built-in exponential retry handles temporary errors; verify quota in Google AI Studio |
