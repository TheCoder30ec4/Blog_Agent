"""Write (or revise) the draft. Feedback: owner review changes + unresolved critic notes."""

from __future__ import annotations

from agents.writing_agent import run_writing
from contracts import BlogState

from ._common import llm_guard, real_sources, say, sid


def _feedback(state: BlogState) -> str | None:
    parts = []
    rv = state.get("review")
    if rv and rv.action == "changes" and rv.feedback:
        parts.append(f"Owner requested changes: {rv.feedback}")
    cr, rf = state.get("critique"), state.get("reflection")
    if rf and rf.route != "accept":  # the reflected view of the critique wins
        notes = [*rf.kept_issues, *rf.new_issues]
        if notes:
            parts.append("Critic notes (after reflection): " + "; ".join(notes))
    elif cr and not cr.approved:
        parts.append("Critic notes: " + "; ".join([*cr.issues, *cr.suggestions]))
    return "\n".join(parts) or None


@llm_guard
def writing_node(state: BlogState, config) -> dict:
    prev = state.get("draft")
    draft = run_writing(
        state["outline"], state["pocketflow"], feedback=_feedback(state), previous=prev, session_id=sid(state),
        sources=real_sources(state, config), repo_url=repo.url if (repo := state.get("repo")) else "",
    )
    draft = draft.model_copy(update={"version": prev.version + 1 if prev else 1})
    say(config, f"✍️ Draft v{draft.version} written ({len(draft.markdown.split())} words), critic reviewing next")
    out = {"draft": draft, "status": "writing", "critique": None, "review": None, "reflection": None}
    if state.get("review"):  # new owner round: critic and reflection get a fresh budget
        out["critic_rounds"] = 0
        if state["review"].action == "changes" and state["review"].feedback:
            out["owner_notes"] = [*state.get("owner_notes", []), state["review"].feedback]
        out["reflection_rounds"] = 0
    return out
