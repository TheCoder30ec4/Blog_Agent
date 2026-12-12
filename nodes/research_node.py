from __future__ import annotations

from agents.research_agent import run_research
from contracts import BlogState

from ._common import llm_guard, say, sid


@llm_guard
def research_node(state: BlogState, config) -> dict:
    say(config, "🔎 Researching…")
    brief = run_research(state["pocketflow"], state["repo"], session_id=sid(state))
    say(config, f"💡 Topic: {brief.chosen.title}")
    return {"research": brief, "status": "research"}
