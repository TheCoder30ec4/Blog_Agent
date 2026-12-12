"""After the critic: reflect on the critique and route back (research/planning/writing) or accept. Cap 3 rounds."""

from __future__ import annotations

from agents.critic_agent import reflect
from contracts import BlogState

from ._common import MAX_REFLECTION_ROUNDS, llm_guard, say, sid


def reflect_sources(state: BlogState) -> list[str]:
    web = state.get("web_research")
    if web:
        return [p.url for p in web.pages]
    repo = state.get("repo")
    return [repo.url] if repo else []


@llm_guard
def reflect_node(state: BlogState, config) -> dict:
    n = state.get("reflection_rounds", 0) + 1
    r = reflect(state["draft"], state["critique"], reflect_sources(state), session_id=sid(state))
    say(config, f"🪞 Reflection {n}/{MAX_REFLECTION_ROUNDS}: {r.route}")
    return {"reflection": r, "reflection_rounds": n, "status": "reflect"}


def after_reflect(state: BlogState) -> str:
    r = state.get("reflection")
    if r is None or r.route == "accept" or state.get("reflection_rounds", 0) >= MAX_REFLECTION_ROUNDS:
        return "media"
    if r.route == "research":
        return "web_research" if state.get("web_research") else "research"
    return r.route
