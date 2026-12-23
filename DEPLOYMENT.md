# MeetMind AI — Deployment Guide

## 1. System Requirements

- **Python:** 3.11+ (tested on Python 3.14.3)
- **OS:** Windows 10/11, macOS, or Linux
- **RAM:** Minimum 4 GB (8 GB+ recommended for local `faster-whisper` `base`/`small` models)
- **Browser (Live Meeting):** Microsoft Edge, Google Chrome, or Firefox with microphone permission over `localhost` or `HTTPS`
- **Optional:** `ffmpeg` and `ffprobe` on `PATH` (required only for video-to-audio extraction)

---

## 2. Local Deployment (Windows PowerShell)

```powershell
cd MeetMind-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and configure:
- `GEMINI_API_KEY` — Required for Gemini meeting analysis and optional Gemini multimodal transcription.
- `AI_MODEL` — Defaults to `gemini-3.5-flash-lite`.
- `STT_PROVIDER` — `faster_whisper` (offline local) or `gemini` (cloud multimodal).

Run the server:
```powershell
streamlit run app.py
```

### Installing FFmpeg (for Video Audio Extraction)
- **Windows (winget):** `winget install Gyan.FFmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt-get update && sudo apt-get install -y ffmpeg`

Restart your terminal after installation and verify with:
```powershell
ffmpeg -version
```

---

## 3. Environment Variables Reference

See [.env.example](.env.example) for all options:

| Variable | Default | Purpose |
|---|---|---|
| `AI_PROVIDER` | `gemini` | `gemini`, `openai`, or `openai_compatible` |
| `AI_MODEL` | `gemini-3.5-flash-lite` | Override model identifier |
| `GEMINI_API_KEY` | *(required for Gemini)* | Secret API key (never commit!) |
| `AI_REQUEST_TIMEOUT_SECONDS` | `60` | Request timeout |
| `AI_MAX_RETRIES` | `2` | Bounded retry count on HTTP 429/5xx |
| `STT_PROVIDER` | `faster_whisper` | `faster_whisper` or `gemini` |
| `WHISPER_MODEL_SIZE` | `base` | `tiny`, `base`, `small`, `medium`, etc. |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | Quantization type |
| `MAX_AUDIO_BYTES` | `52428800` (50 MB) | Audio upload limit |
| `MAX_VIDEO_BYTES` | `209715200` (200 MB) | Video upload limit |
| `MEETMIND_DB_PATH` | `data/meetmind.db` | SQLite database file path |
| `MEETMIND_BACKUPS_DIR` | `data/backups` | Timestamped backup directory |

---

## 4. Streamlit Community Cloud / Remote Hosting Notes

1. Store secrets in **App Settings → Secrets** (never in Git).
2. Add `ffmpeg` to `packages.txt` if video upload extraction is required.
3. Because Streamlit Cloud filesystems are ephemeral, use **Backup & Recovery → Download Backup (.db)** regularly or mount persistent storage for `data/`.
4. Browser microphone recording (`navigator.mediaDevices.getUserMedia`) requires **HTTPS** in production (automatically provided on Streamlit Cloud and exempted on `http://localhost`).
5. On low-RAM containers, set `STT_PROVIDER=gemini` (to avoid loading local Whisper weights into memory).

---

## 5. Pre-Deployment Checklist

- [ ] `.env` is absent from Git (`git status` does not list `.env`, `data/`, or `*.db`).
- [ ] `.\.venv\Scripts\python.exe -m compileall -q app.py config.py database modules services utils ui tests` passes with 0 errors.
- [ ] `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` passes completely.
- [ ] Fresh timestamped backup created on **Backup & Recovery** page before upgrading.
- [ ] `GEMINI_API_KEY` verified with a real meeting analysis request.
