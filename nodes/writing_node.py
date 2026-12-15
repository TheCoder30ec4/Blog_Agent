"""Write (or revise) the draft. Feedback: owner review changes + unresolved critic notes."""

from __future__ import annotations

from agents.writing_agent import revise, run_writing
from contracts import BlogState

from ._common import llm_guard, real_sources, say, sid


def _notes(state: BlogState) -> list[str]:
    """Reflected problems, each with the critic's fix where there is one."""
    cr, rf = state.get("critique"), state.get("reflection")
    fixes = dict(zip(cr.issues, cr.suggestions, strict=False)) if cr else {}
    return [f"{i} Fix: {fixes[i]}" if i in fixes else i for i in rf.kept_issues] + rf.new_issues


def _feedback(state: BlogState) -> str | None:
    parts = []
    rv = state.get("review")
    if rv and rv.action == "changes" and rv.feedback:
        parts.append(f"Owner requested changes: {rv.feedback}")
    cr, rf = state.get("critique"), state.get("reflection")
    if rf and rf.route != "accept":  # the reflected view of the critique wins
        if notes := _notes(state):
            parts.append("Critic notes (after reflection): " + "; ".join(notes))
    elif cr and not cr.approved:
        parts.append("Critic notes: " + "; ".join([*cr.issues, *cr.suggestions]))
    return "\n".join(parts) or None


@llm_guard
def writing_node(state: BlogState, config) -> dict:
    prev, rf = state.get("draft"), state.get("reflection")
    route = state.get("feedback_route")
    new_topic = bool(route and route.target == "topic")
    edit = prev and rf and rf.route == "writing" and not state.get("review") and (notes := _notes(state))
    if edit:  # same plan, same facts: fix the problems, keep the rest
        draft = revise(prev, notes, sources=real_sources(state, config), session_id=sid(state))
    else:
        draft = run_writing(
            state["outline"], state["pocketflow"], feedback=_feedback(state), previous=None if new_topic else prev, session_id=sid(state), style=state.get("style"),
            sources=real_sources(state, config), repo_url=repo.url if (repo := state.get("repo")) else "",
        )
    draft = draft.model_copy(update={"version": prev.version + 1 if prev else 1})
    say(config, f"✍️ Draft v{draft.version} {'edited' if edit else 'written'} ({len(draft.markdown.split())} words), critic reviewing next")
    out = {"draft": draft, "status": "writing", "critique": None, "review": None, "reflection": None, "feedback_route": None}
    if route and route.target in ("topic", "text_and_media"):  # new subject or pictures asked for: search again, other pictures
        out |= {"media": None, "media_attempt": state.get("media_attempt", 0) + 1}
    if state.get("review"):  # new owner round: critic and reflection get a fresh budget
        out["critic_rounds"] = 0
        if state["review"].action == "changes" and state["review"].feedback:
            out["owner_notes"] = [*state.get("owner_notes", []), state["review"].feedback]
        out |= {"reflection_rounds": 0, "best": None, "fact_check": None}
    return out
