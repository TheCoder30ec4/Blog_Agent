# MarketMe agent + dashboard. Runs as uid 1000; state lives in the /data volume.
# Multi-arch (amd64 and arm64): every base image below is multi-arch.

FROM python:3.12.11-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Deps first so source edits do not reinstall everything.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.12.11-slim-bookworm
# git: PocketFlow clones repos. libmagic1: neonize (WhatsApp) loads it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libmagic1 \
 && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    BLOG_AGENT_RUNS_DIR=/data \
    LOG_DIR=/data/logs \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8080

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY . .
# PocketFlow writes llm_cache.json into its own folder (cwd), so that folder must be writable by uid 1000.
# /data is created here so the named volume copies the uid 1000 owner on first mount.
RUN chown 1000:1000 /app/PocketFlow-Tutorial-Codebase-Knowledge \
 && mkdir -p /data && chown 1000:1000 /data

USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['DASHBOARD_PORT'] + '/healthz', timeout=4)" || exit 1
CMD ["python", "-u", "main.py", "serve"]
