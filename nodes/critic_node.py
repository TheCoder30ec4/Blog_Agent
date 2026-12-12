from __future__ import annotations

from agents.critic_agent import run_critic
from contracts import BlogState

from ._common import llm_guard, say, sid


@llm_guard
def critic_node(state: BlogState, config) -> dict:
    n = state.get("critic_rounds", 0) + 1
    c = run_critic(state["draft"], state["outline"], session_id=sid(state))
    say(config, f"🧐 Critic round {n}: {c.score}/10 {'approved' if c.approved else 'needs work'}")
    return {"critique": c, "critic_rounds": n, "status": "critic"}
