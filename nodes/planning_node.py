from __future__ import annotations

from agents.planning_agent import run_planning
from contracts import BlogState

from ._common import llm_guard, real_sources, say, sid


@llm_guard
def planning_node(state: BlogState, config) -> dict:
    say(config, "🗺️ Planning the outline…")
    outline = run_planning(state["research"], state["pocketflow"], sources=real_sources(state, config), session_id=sid(state))
    return {"outline": outline, "status": "planning"}
