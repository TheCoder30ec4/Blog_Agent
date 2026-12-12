"""Pick the repo to write about: hint, or top-3 ranking + owner choice via interrupt."""

from __future__ import annotations

import os
import re

import httpx
from langgraph.types import interrupt

from agents.tools.github_tool import rank_repos
from agents.tools.whatsapp_tool import parse_reply
from agents.utils.settings import get_settings
from contracts import BlogState, RepoCandidate

from ._common import cfg, fail, say, website

_URL = re.compile(r"https://github\.com/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_][A-Za-z0-9_.-]*?)(?:\.git)?/?")
DEFAULT_TIMEOUT_S = 30 * 60


def repo_timeout_s(config) -> float:
    return float(cfg(config).get("repo_timeout_s") or os.environ.get("BLOG_AGENT_REPO_TIMEOUT_S") or DEFAULT_TIMEOUT_S)


def candidate_from_url(url: str) -> RepoCandidate:
    m = _URL.fullmatch(url.strip())
    if not m:
        raise ValueError(f"not a public GitHub repo URL: {url!r}")
    owner, name = m.groups()
    return RepoCandidate(name=name, full_name=f"{owner}/{name}", url=f"https://github.com/{owner}/{name}")


def _github_owner(config) -> str:
    # ponycave: no GITHUB_OWNER in Settings; configurable -> env -> token's own login
    if o := cfg(config).get("github_owner") or os.environ.get("GITHUB_OWNER"):
        return o
    token = get_settings().github_token
    r = httpx.get("https://api.github.com/user", headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r.raise_for_status()
    return r.json()["login"]


def select_repo_node(state: BlogState, config) -> dict:
    if hint := state.get("repo_hint"):
        try:
            repo = candidate_from_url(hint)
        except ValueError as e:
            return fail(state, config, str(e), exc=e, stage="Repo selection", notify="❌ Not a valid public GitHub repo URL.")
        say(config, f"📦 Using {repo.full_name}")
        return {"repo": repo, "status": "repo_selected"}
    say(config, "🔎 Ranking your repos…")
    try:
        existing = set()
        for b in website(config).list_blogs():
            existing |= {str(b.get("slug", "")), str(b.get("title", ""))}
        cands = rank_repos(_github_owner(config), get_settings().github_token or None, existing - {""}, 3)
    except (httpx.HTTPError, ValueError, KeyError, RuntimeError) as e:
        return fail(state, config, f"repo ranking failed: {type(e).__name__}: {e}", exc=e, stage="Repo ranking")
    if not cands:
        return fail(state, config, "no eligible repos found")
    lines = [f"{i}) {c.full_name} (★{c.stars}) - {'; '.join(c.reasons[:3])}" for i, c in enumerate(cands, 1)]
    mins = int(repo_timeout_s(config) // 60)
    say(config, "Which repo should I write about?\n" + "\n".join(lines) + f"\nReply 1/2/3 (default 1 in {mins} min).")
    return {"candidates": cands, "status": "awaiting_repo"}


def choose_repo_node(state: BlogState, config) -> dict:
    cands = state["candidates"]
    payload = {"kind": "repo", "timeout_s": repo_timeout_s(config)}
    while True:  # re-ask on junk; the runner resumes "1" after the timeout
        r = parse_reply(str(interrupt(payload)))
        if r.action == "choose" and r.choice and r.choice <= len(cands):
            break
        say(config, f"Please reply {', '.join(map(str, range(1, len(cands) + 1)))} to pick a repo.")
    repo = cands[r.choice - 1]
    say(config, f"📦 Picked {repo.full_name}")
    return {"repo": repo, "status": "repo_selected"}
