from __future__ import annotations

from agents.research_agent import run_research
from agents.tools.web_research_tool import repo_talk
from contracts import BlogState

from ._common import llm_guard, say, sid


@llm_guard
def research_node(state: BlogState, config) -> dict:
    say(config, "🔎 Researching…")
    repo = state["repo"]
    talk = repo_talk(f"{repo.name} {repo.description}"[:100], sid(state))
    if talk:
        say(config, "🌐 Browser research on what people are discussing worked.")
    brief = run_research(state["pocketflow"], repo, session_id=sid(state), **({"talk": talk} if talk else {}))
    say(config, f"💡 Topic: {brief.chosen.title}")
    return {"research": brief, "status": "research"}
