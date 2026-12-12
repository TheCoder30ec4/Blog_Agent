"""Run PocketFlow on the chosen repo (resumable: reuses existing output)."""

from __future__ import annotations

import os

from agents.tools.pocketflow_tool import load_pocketflow_output, run_pocketflow
from contracts import BlogState

from ._common import fail, runs_dir, say, sid


def pocketflow_node(state: BlogState, config) -> dict:
    repo = state["repo"]
    out = runs_dir(config) / sid(state) / "pocketflow"
    existing = out / repo.name
    if (existing / "index.md").is_file():
        say(config, "📚 Reusing existing PocketFlow tutorial")
        return {"pocketflow": load_pocketflow_output(existing), "status": "pocketflow"}
    say(config, f"📚 Analysing {repo.full_name} with PocketFlow (can take a while)…")
    prev = os.environ.get("BLOG_AGENT_SESSION_ID")
    os.environ["BLOG_AGENT_SESSION_ID"] = sid(state)
    try:
        pf = run_pocketflow(repo.url, out)
    except (RuntimeError, ValueError, OSError) as e:
        return fail(state, config, f"pocketflow failed: {e}", exc=e, stage="PocketFlow")
    finally:
        if prev is None:
            os.environ.pop("BLOG_AGENT_SESSION_ID", None)
        else:
            os.environ["BLOG_AGENT_SESSION_ID"] = prev
    return {"pocketflow": pf, "status": "pocketflow"}
