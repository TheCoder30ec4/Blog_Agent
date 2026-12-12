"""Classify the run input: GitHub repo URL -> repo path, other URL/text -> topic path, nothing -> ranking."""

from __future__ import annotations

import re

from contracts import BlogState, Source

from ._common import say

_REPO = re.compile(r"https?://(?:www\.)?github\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*?(?:\.git)?/?", re.I)
_URL = re.compile(r"https?://\S+")


def classify(text: str | None) -> Source | None:
    t = (text or "").strip()
    if not t:
        return None
    if _REPO.fullmatch(t):
        return Source(kind="repo", url=t)
    if _URL.fullmatch(t):
        return Source(kind="topic", url=t)
    return Source(kind="topic", text=t)


def intake_node(state: BlogState, config) -> dict:
    src = state.get("source")
    if src is None and state.get("repo_hint"):
        src = Source(kind="repo", url=state["repo_hint"])
    if src is None:
        return {"status": "intake"}
    out: dict = {"source": src, "status": "intake"}
    if src.kind == "repo" and not state.get("repo_hint"):
        out["repo_hint"] = src.url
    if src.kind == "topic":
        say(config, f"🧭 Topic mode: {src.url or src.text}")
    return out


def after_intake(state: BlogState) -> str:
    src = state.get("source")
    return "web_research" if src and src.kind == "topic" else "select_repo"
