from __future__ import annotations

from agents.planning_agent import run_planning
from contracts import BlogState

from ._common import llm_guard, say, sid


@llm_guard
def planning_node(state: BlogState, config) -> dict:
    say(config, "🗺️ Planning the outline…")
    outline = run_planning(state["research"], state["pocketflow"], session_id=sid(state))
    return {"outline": outline, "status": "planning"}
