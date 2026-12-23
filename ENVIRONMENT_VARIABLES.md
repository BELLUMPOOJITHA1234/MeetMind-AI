# MeetMind AI v1.2.0 — Environment Variables Reference

All secrets MUST be provided via environment variables (Render Environment UI or local `.env`). **Never commit `.env` or print secret values in logs.**

## Required & Core Variables

| Variable | Production Default (`render.yaml`) | Local Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | *(secret — `sync: false`)* | *(from `.env`)* | Google Gemini API key for meeting analysis & cloud transcription |
| `AI_PROVIDER` | `gemini` | `gemini` | `gemini`, `openai`, or `openai_compatible` |
| `AI_MODEL` | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` | Override LLM model identifier |
| `STT_PROVIDER` | `gemini` | `faster_whisper` | `gemini` (low RAM cloud) or `faster_whisper` (2 GB+ RAM offline) |
| `MEETMIND_WORKSPACE_SECRET` | *(auto-generated, persistent)* | auto file `data/.workspace_secret` | HMAC-SHA256 signing secret for anonymous workspace cookies. **Must stay persistent across redeploys!** |
| `MEETMIND_DB_PATH` | `/app/data/meetmind.db` | `data/meetmind.db` | SQLite database file path |
| `MEETMIND_RECORDINGS_DIR` | `/app/data/recordings` | `data/recordings` | Audio & extracted WAV storage directory |
| `MEETMIND_VIDEOS_DIR` | `/app/data/videos` | `data/videos` | Uploaded original video storage directory |
| `MEETMIND_BACKUPS_DIR` | `/app/data/backups` | `data/backups` | Timestamped SQLite backup directory |
| `MEETMIND_WORKSPACE_SECRET_PATH` | `/app/data/.workspace_secret` | `data/.workspace_secret` | File fallback when `MEETMIND_WORKSPACE_SECRET` is unset |
| `MEETMIND_ENABLE_ADMIN_BACKUP` | `false` | `false` | Enables global Backup & Recovery UI. Keep **`false`** publicly |
| `MEETMIND_USE_LEGACY_LOCAL` | `false` | `false` | Set `true` ONLY locally on your private PC to view pre-workspace records |

## Limits, Reliability & Logging

| Variable | Default | Description |
|---|---|---|
| `MAX_TRANSCRIPT_BYTES` | `5242880` (5 MB) | Max uploaded transcript size |
| `MAX_AUDIO_BYTES` | `52428800` (50 MB) | Max uploaded audio file size |
| `MAX_VIDEO_BYTES` | `209715200` (200 MB) | Max uploaded video file size |
| `MAX_AUDIO_DURATION_SECONDS` | `1800` (30 min) | Max WAV duration allowed |
| `AI_REQUEST_TIMEOUT_SECONDS` | `60` | AI HTTP timeout |
| `AI_MAX_RETRIES` | `2` | Bounded retries for HTTP 429/5xx |
| `AI_RETRY_BACKOFF_SECONDS` | `1.5` | Base exponential backoff delay |
| `AI_MAX_CALLS_PER_HOUR` | `15` | Per-workspace hourly AI limit |
| `AI_MAX_CALLS_PER_DAY` | `50` | Per-workspace daily AI limit |
| `AI_GLOBAL_MAX_PER_HOUR` | `120` | Global hourly AI limit |
| `STT_MAX_CALLS_PER_HOUR` | `15` | Per-workspace hourly STT limit |
| `STT_GLOBAL_MAX_PER_HOUR` | `120` | Global hourly STT limit |
| `UPLOAD_MAX_PER_HOUR` | `30` | Per-workspace hourly upload limit |
| `UPLOAD_GLOBAL_MAX_PER_HOUR` | `200` | Global hourly upload limit |
| `WHISPER_MODEL_SIZE` | `base` | Whisper model (`tiny`/`base`/`small`) when `INSTALL_WHISPER=1` |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | Quantization type |
| `WHISPER_LANGUAGE` | *(blank = auto)* | Optional language hint |
| `FFMPEG_PATH` / `FFPROBE_PATH` | *(auto-detect)* | Optional custom FFmpeg binary paths |
| `FFMPEG_TIMEOUT_SECONDS` | `300` | Max seconds for video audio extraction |
| `MEETMIND_LOG_LEVEL` | `INFO` | Logging verbosity (`INFO`, `WARNING`, `ERROR`) |

## Generating a Strong Workspace Secret Manually

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```
