# MeetMind AI v1.2.0 — Production Docker Image (Render + Persistent Disk at /app/data)
FROM python:3.12-slim

ARG INSTALL_WHISPER=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501 \
    STT_PROVIDER=gemini \
    MEETMIND_DB_PATH=/app/data/meetmind.db \
    MEETMIND_RECORDINGS_DIR=/app/data/recordings \
    MEETMIND_VIDEOS_DIR=/app/data/videos \
    MEETMIND_BACKUPS_DIR=/app/data/backups \
    MEETMIND_WORKSPACE_SECRET_PATH=/app/data/.workspace_secret \
    MEETMIND_ENABLE_ADMIN_BACKUP=false \
    MEETMIND_USE_LEGACY_LOCAL=false

# Install FFmpeg (video audio extraction) and curl (container health check)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user
RUN groupadd --system meetmind \
    && useradd --system --gid meetmind --create-home --home-dir /home/meetmind meetmind

WORKDIR /app

# Install lean production dependencies first for optimal Docker layer caching
COPY requirements-prod.txt requirements.txt ./
RUN python -m pip install --upgrade pip \
    && pip install -r requirements-prod.txt \
    && if [ "$INSTALL_WHISPER" = "1" ]; then pip install "faster-whisper>=1.0.3"; fi

# Copy application source (secrets, .env, local data/, and .venv/ are excluded via .dockerignore)
COPY . .

# Prepare persistent mount subdirectories owned by non-root user
RUN mkdir -p /app/data/recordings /app/data/videos /app/data/backups \
    && chown -R meetmind:meetmind /app

USER meetmind

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl --fail "http://127.0.0.1:${PORT:-8501}/_stcore/health" || exit 1

CMD ["sh", "-c", "exec streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.enableXsrfProtection=true --browser.gatherUsageStats=false"]
