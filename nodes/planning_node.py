from __future__ import annotations

from agents.planning_agent import run_planning
from agents.utils.store import get_store
from agents.variety import pick_style
from contracts import BlogState

from ._common import llm_guard, real_sources, say, sid


def _style(state: BlogState):
    """Format, opening and cover style of this run: chosen once, then kept."""
    if state.get("style"):
        return state["style"]
    try:
        return pick_style(get_store(), sid(state))
    except Exception:  # noqa: BLE001 - variety is a nicety; a broken history must not stop the post
        return None


@llm_guard
def planning_node(state: BlogState, config) -> dict:
    say(config, "🗺️ Planning the outline…")
    route, rv = state.get("feedback_route"), state.get("review")
    direction = (route.topic or (rv.feedback if rv else "")) if route and route.target == "topic" else ""
    style = _style(state)
    outline = run_planning(
        state["research"], state["pocketflow"], sources=real_sources(state, config), session_id=sid(state),
        style=style, direction=direction,
    )
    return {"outline": outline, "style": style, "status": "planning"}
