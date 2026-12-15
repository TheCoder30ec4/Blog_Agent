"""Shared node helpers: injected deps from config, status messages, LLM failure guard."""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Any

import openai

from agents.fact_check import Sources, build_sources
from agents.tools.whatsapp_tool import NullChannel
from agents.utils.call_llm import LLMUnavailable
from agents.utils.settings import REPO_ROOT, get_settings
from contracts import BlogState

log = logging.getLogger(__name__)

LLM_DOWN_MSG = "LLM unavailable: primary and fallback models both failed (check LLM_PROVIDER and its API key)"
MAX_CRITIC_ROUNDS = 3
MAX_REFLECTION_ROUNDS = 3
MAX_READ_MINUTES = 3


class FlowState(BlogState, total=False):
    """Graph-only flags (BlogState lives in contracts/ and is not ours to change)."""

    redo_media: bool  # rebuild media of a published post; publish = update in place
    media_retried: bool  # seo sent the run back to media once
    engagement: Any  # EngagementReport from the last reflect round
    approvals: dict  # network -> version the owner approved
    skipped: list  # networks the owner skipped
    social_redo: dict  # network -> the owner's feedback for a rewrite
    shown: dict  # network -> version already sent for review
    sim_done: dict  # network -> version already simulated

END_STATUSES = frozenset({"failed", "stopped", "dry_run", "published"})


def engagement_line(e) -> str:
    return f"Engagement {e.overall}/10, {e.reading_minutes:.1f} min read, {len(e.ai_tells)} AI-isms"


def cfg(config) -> dict[str, Any]:
    return (config or {}).get("configurable", {})


def channel(config):
    c = cfg(config)
    if "channel" not in c:  # one shared NullChannel per config
        c["channel"] = NullChannel()
    return c["channel"]


def fact_sources(state, config) -> Sources:
    """Everything a draft may be checked against: cloned files or fetched pages, owner notes, chapters."""
    return build_sources(
        state.get("pocketflow"), state.get("web_research"), runs_dir(config) / sid(state) / "src", state.get("owner_notes")
    )


def real_sources(state, config) -> Sources | None:
    """The cloned repo files of this run (None for links and topics, or when the clone is gone)."""
    if state.get("web_research"):
        return None
    src = build_sources(None, None, runs_dir(config) / sid(state) / "src", state.get("owner_notes"))
    return src if src.primary else None


def say(config, text: str) -> None:
    try:
        channel(config).send_text(text)
    except (OSError, RuntimeError, ValueError, TimeoutError):  # status lines must never kill a run
        log.warning("status message failed to send")


def website(config):
    c = cfg(config)
    if c.get("website") is None:
        from agents.tools.website_mcp import WebsiteClient

        s = get_settings()
        c["website"] = WebsiteClient(s.website_mcp_url, s.website_mcp_api_token)
    return c["website"]


def runs_dir(config) -> Path:
    c = cfg(config)
    if c.get("runs_dir"):
        return Path(c["runs_dir"])
    return Path(os.environ.get("BLOG_AGENT_RUNS_DIR") or REPO_ROOT / "runs")


def sid(state) -> str:
    return state.get("thread_id") or "default"


def fail(state, config, msg: str, *, exc: Exception | None = None, stage: str = "Run", notify: str | None = None) -> dict:
    """Record error (full text -> errors/log), tell the owner only the class (no raw exception text)."""
    log.error(msg)
    say(config, notify or f"❌ {stage} failed{f' ({type(exc).__name__})' if exc else ''}. Details are in the run logs.")
    return {"errors": [*state.get("errors", []), msg], "status": "failed"}


def llm_guard(fn):
    """Turn LLM outages into a clean, notified end of run."""

    @functools.wraps(fn)
    def wrapper(state, config=None):
        try:
            return fn(state, config)
        except LLMUnavailable as e:
            return fail(state, config, f"{fn.__name__}: LLMUnavailable: {e}", notify=f"❌ {LLM_DOWN_MSG}")
        except openai.APIStatusError as e:
            return fail(state, config, f"{fn.__name__}: LLM HTTP {e.status_code}", notify=f"❌ {LLM_DOWN_MSG}")

    return wrapper
