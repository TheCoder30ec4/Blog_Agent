"""Write (or revise) the draft. Feedback: owner review changes + unresolved critic notes."""

from __future__ import annotations

from agents.writing_agent import run_writing
from contracts import BlogState

from ._common import llm_guard, say, sid


def _feedback(state: BlogState) -> str | None:
    parts = []
    rv = state.get("review")
    if rv and rv.action == "changes" and rv.feedback:
        parts.append(f"Owner requested changes: {rv.feedback}")
    cr = state.get("critique")
    if cr and not cr.approved:
        parts.append("Critic notes: " + "; ".join([*cr.issues, *cr.suggestions]))
    return "\n".join(parts) or None


@llm_guard
def writing_node(state: BlogState, config) -> dict:
    prev = state.get("draft")
    draft = run_writing(
        state["outline"], state["pocketflow"], feedback=_feedback(state), previous=prev, session_id=sid(state)
    )
    draft = draft.model_copy(update={"version": prev.version + 1 if prev else 1})
    say(config, f"✍️ Draft v{draft.version} ready ({len(draft.markdown.split())} words)")
    out = {"draft": draft, "status": "writing", "critique": None, "review": None}
    if state.get("review"):  # new owner round: critic gets a fresh budget
        out["critic_rounds"] = 0
    return out
