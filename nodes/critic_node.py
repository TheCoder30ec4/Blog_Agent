from __future__ import annotations

from agents.critic_agent import run_critic
from contracts import BlogState

from ._common import MAX_CRITIC_ROUNDS, llm_guard, say, sid


@llm_guard
def critic_node(state: BlogState, config) -> dict:
    n = state.get("critic_rounds", 0) + 1
    c = run_critic(state["draft"], state["outline"], session_id=sid(state))
    say(config, f"🧐 Critic round {n}: {c.score}/10 {'approved' if c.approved else 'needs work'}")
    if not c.approved and n >= MAX_CRITIC_ROUNDS:
        say(config, "Critic cap reached, moving on.")
    return {"critique": c, "critic_rounds": n, "status": "critic"}


def after_critic(state: BlogState) -> str:
    c = state.get("critique")
    return "writing" if c and not c.approved and state.get("critic_rounds", 0) < MAX_CRITIC_ROUNDS else "media"
