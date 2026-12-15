# MiroFish-Offline backend only (Flask :5001). AGPL-3.0 upstream: run as a separate service, never imported.
# Source is fetched at a pinned commit, so the build needs no host files (works as a Coolify application).
ARG MIROFISH_COMMIT=313fe642853ff9fff05e3ecae2e439886c2d29f4

FROM alpine:3.22.2 AS src
ARG MIROFISH_COMMIT
RUN apk add --no-cache git
WORKDIR /src
RUN git init -q . \
 && git fetch -q --depth 1 https://github.com/nikmcfly/MiroFish-Offline "$MIROFISH_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && [ "$(git rev-parse HEAD)" = "$MIROFISH_COMMIT" ] || { echo "commit mismatch" >&2; exit 1; }

# gcc: some pins (psutil 5.9.8) have no arm64 wheel
FROM python:3.11.18-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends gcc python3-dev \
 && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app/backend
COPY --from=src /src/backend/pyproject.toml /src/backend/uv.lock ./
# Upstream's uv.lock is stale (--frozen fails), so re-resolve; uv keeps the locked pins where it can.
RUN uv sync --no-dev --no-install-project

FROM python:3.11.18-slim
ENV PATH="/app/backend/.venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app/backend
COPY --from=builder /app/backend/.venv ./.venv
COPY --from=src /src/backend/ ./
# Patch 1: OASIS's hard-coded semaphore=30 becomes MIROFISH_LLM_CONCURRENCY (max(1, ...): 0 would hang).
# The greps fail the build if a source update moves the line or drops `import os`.
RUN sed -i 's/semaphore=30,/semaphore=max(1, int(os.environ.get("MIROFISH_LLM_CONCURRENCY") or "30")),/' \
      scripts/run_twitter_simulation.py scripts/run_reddit_simulation.py \
 && for f in scripts/run_twitter_simulation.py scripts/run_reddit_simulation.py; do \
      grep -qF 'semaphore=max(1, int(os.environ.get("MIROFISH_LLM_CONCURRENCY") or "30")),' "$f" || { echo "patch failed: concurrency line not in $f" >&2; exit 1; }; \
      grep -q '^import os' "$f" || { echo "patch failed: no 'import os' in $f" >&2; exit 1; }; \
    done
# Patch 2: the runner never passes --no-wait, so a run would wait for interviews and never complete.
RUN sed -i 's/"--config", config_path,  # Use full config file path/&\n                "--no-wait",/' \
      app/services/simulation_runner.py \
 && grep -qF '"--no-wait",' app/services/simulation_runner.py || { echo "patch failed: --no-wait not added" >&2; exit 1; }
# Patch 3: the simulated clock starts at hour 0 but agents are active about 18-23, so nobody acts in a short run.
# MIROFISH_ALL_AWAKE=1 wakes everyone; MIROFISH_MAX_AWAKE caps how many act per round (cost).
RUN sed -i 's/^        ) if candidates else \[\]$/&\n        if os.environ.get("MIROFISH_ALL_AWAKE") == "1":\n            selected_ids = [c.get("agent_id", 0) for c in agent_configs]\n        selected_ids = selected_ids[:max(1, int(os.environ.get("MIROFISH_MAX_AWAKE") or "10"))]/' \
      scripts/run_twitter_simulation.py scripts/run_reddit_simulation.py \
 && for f in scripts/run_twitter_simulation.py scripts/run_reddit_simulation.py; do \
      grep -qF 'MIROFISH_ALL_AWAKE' "$f" && grep -qF 'MIROFISH_MAX_AWAKE' "$f" || { echo "patch failed: awake patch not applied in $f" >&2; exit 1; }; \
    done
# Patch 4: camel sends "required" for tools without parameters (do_nothing) and Groq rejects every such call.
RUN python - <<'PY'
from pathlib import Path
f = Path("/app/backend/.venv/lib/python3.11/site-packages/camel/toolkits/function_tool.py")
s = f.read_text()
old = "    openai_tool_schema = sanitize_and_enforce_required(openai_tool_schema)\n"
assert s.count(old) == 1, "patch failed: camel function_tool.py changed"
f.write_text(s.replace(old, old + '''    if not parameters_dict.get("properties"):
        openai_tool_schema["function"]["parameters"].pop("required", None)
'''))
PY
RUN useradd --create-home --uid 1000 mirofish \
 && mkdir -p uploads logs && chown mirofish:mirofish uploads logs
# OASIS makedirs its default db dir inside the root-owned venv.
RUN mkdir -p /app/backend/.venv/lib/python3.11/site-packages/oasis/data \
 && chown -R 1000:1000 /app/backend/.venv/lib/python3.11/site-packages/oasis/data
USER mirofish
EXPOSE 5001
CMD ["python", "run.py"]
