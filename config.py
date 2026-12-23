"""Application-wide configuration for MeetMind AI.

Defines filesystem paths, application metadata, SQLite settings,
and allowed workflow statuses used across modules.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

# Base project directory (always resolves to MeetMind-AI root)
BASE_DIR: Path = Path(__file__).resolve().parent

# Load environment variables from .env if present (never overrides explicit shell env vars)
load_dotenv(BASE_DIR / ".env", override=False)

# Project directories
DATABASE_DIR: Path = BASE_DIR / "database"
DATA_DIR: Path = BASE_DIR / "data"
RECORDINGS_DIR: Path = Path(os.getenv("MEETMIND_RECORDINGS_DIR", str(DATA_DIR / "recordings")))
VIDEOS_DIR: Path = Path(os.getenv("MEETMIND_VIDEOS_DIR", str(DATA_DIR / "videos")))
BACKUPS_DIR: Path = Path(os.getenv("MEETMIND_BACKUPS_DIR", str(DATA_DIR / "backups")))
SAMPLE_DATA_DIR: Path = BASE_DIR / "sample_data"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Key file paths
DB_PATH: Path = Path(os.getenv("MEETMIND_DB_PATH", str(DATA_DIR / "meetmind.db")))
SAMPLE_TRANSCRIPT_PATH: Path = SAMPLE_DATA_DIR / "sample_meeting.txt"
CSS_PATH: Path = ASSETS_DIR / "style.css"

# Application metadata
APP_NAME: str = "MeetMind AI"
APP_SUBTITLE: str = "Intelligent Meeting Conversation Analyzer & Action-Item Extraction"
APP_VERSION: str = "1.2.0"
PROBLEM_STATEMENT: str = "IGNITE 2026 - Advanced Problem Statement 7"

# Supported input file formats & safety limits for transcript, audio & video uploads
SUPPORTED_TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".csv")
MAX_TRANSCRIPT_BYTES: int = int(os.getenv("MAX_TRANSCRIPT_BYTES", str(5 * 1024 * 1024)))
SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".m4a", ".webm", ".ogg")
SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm")
MAX_AUDIO_BYTES: int = int(os.getenv("MAX_AUDIO_BYTES", str(50 * 1024 * 1024)))
MAX_VIDEO_BYTES: int = int(os.getenv("MAX_VIDEO_BYTES", str(200 * 1024 * 1024)))
MAX_AUDIO_DURATION_SECONDS: float = float(os.getenv("MAX_AUDIO_DURATION_SECONDS", "1800"))
GEMINI_INLINE_AUDIO_MAX_BYTES: int = 18 * 1024 * 1024

# Anonymous workspace & security settings (NO login, NO password gate for visitors)
WORKSPACE_SECRET_PATH: Path = Path(
    os.getenv("MEETMIND_WORKSPACE_SECRET_PATH", str(DATA_DIR / ".workspace_secret"))
)
USE_LEGACY_LOCAL_WORKSPACE: bool = os.getenv("MEETMIND_USE_LEGACY_LOCAL", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
# Global backup/restore is restricted to trusted administrators (off by default on public hosts)
ENABLE_ADMIN_BACKUP: bool = os.getenv("MEETMIND_ENABLE_ADMIN_BACKUP", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Per-workspace and global resource protection limits
AI_MAX_CALLS_PER_HOUR: int = int(os.getenv("AI_MAX_CALLS_PER_HOUR", "15"))
AI_MAX_CALLS_PER_DAY: int = int(os.getenv("AI_MAX_CALLS_PER_DAY", "50"))
AI_GLOBAL_MAX_PER_HOUR: int = int(os.getenv("AI_GLOBAL_MAX_PER_HOUR", "120"))
STT_MAX_CALLS_PER_HOUR: int = int(os.getenv("STT_MAX_CALLS_PER_HOUR", "15"))
STT_GLOBAL_MAX_PER_HOUR: int = int(os.getenv("STT_GLOBAL_MAX_PER_HOUR", "120"))
UPLOAD_MAX_PER_HOUR: int = int(os.getenv("UPLOAD_MAX_PER_HOUR", "30"))
UPLOAD_GLOBAL_MAX_PER_HOUR: int = int(os.getenv("UPLOAD_GLOBAL_MAX_PER_HOUR", "200"))

# FFmpeg binaries (auto-detected from PATH if unset)
FFMPEG_PATH: str = os.getenv("FFMPEG_PATH", "").strip()
FFPROBE_PATH: str = os.getenv("FFPROBE_PATH", "").strip()
FFMPEG_TIMEOUT_SECONDS: int = int(os.getenv("FFMPEG_TIMEOUT_SECONDS", "300"))

# Speech-to-Text (STT) configuration (supports both local faster-whisper and Gemini multimodal)
DEFAULT_STT_PROVIDER: str = os.getenv("STT_PROVIDER", "faster_whisper").strip().lower()
WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "base").strip()
WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu").strip()
WHISPER_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()
WHISPER_LANGUAGE: str = os.getenv("WHISPER_LANGUAGE", "").strip()

# Status enumerations shared with the database schema
APPROVAL_STATUSES: tuple[str, ...] = ("pending", "approved", "rejected", "needs_review")
MEETING_STATUSES: tuple[str, ...] = ("draft", "uploaded", "analyzed", "archived")
ANALYSIS_STATUSES: tuple[str, ...] = ("pending", "processing", "completed", "failed")
TASK_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "critical")
TASK_COMPLETION_STATUSES: tuple[str, ...] = ("open", "in_progress", "completed", "blocked")

# AI Provider configuration (secrets MUST come from environment variables only)
DEFAULT_AI_PROVIDER: str = os.getenv("AI_PROVIDER", "").strip().lower()
AI_MODEL_OVERRIDE: str = os.getenv("AI_MODEL", "").strip()
GEMINI_DEFAULT_MODEL: str = "gemini-3.5-flash-lite"
OPENAI_DEFAULT_MODEL: str = "gpt-4o-mini"
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
AI_REQUEST_TIMEOUT_SECONDS: int = int(os.getenv("AI_REQUEST_TIMEOUT_SECONDS", "60"))
AI_MAX_RETRIES: int = int(os.getenv("AI_MAX_RETRIES", "2"))
AI_RETRY_BACKOFF_SECONDS: float = float(os.getenv("AI_RETRY_BACKOFF_SECONDS", "1.5"))

# Logging configuration
LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_LEVEL: str = os.getenv("MEETMIND_LOG_LEVEL", "INFO")
