"""After the critic: reflect on the critique and route back (research/planning/writing) or accept. Cap 3 rounds."""

from __future__ import annotations

import logging

from agents.critic_agent import reflect
from agents.engagement_agent import score
from agents.tools.readability import reading_minutes
from agents.writing_agent import shorten_to
from contracts import BestDraft, BlogState

from ._common import MAX_READ_MINUTES, MAX_REFLECTION_ROUNDS, engagement_line, llm_guard, say, sid


log = logging.getLogger(__name__)
TRIM_WORDS = 560  # MAX_READ_MINUTES * 200 wpm minus a margin


def trim_if_long(state: BlogState, config, e) -> dict | None:
    """Last stop before media: shorten an over-length draft. Never raises."""
    d = state["draft"]
    if e.reading_minutes <= MAX_READ_MINUTES:
        return None
    try:
        md = shorten_to(d.markdown, TRIM_WORDS, sid(state))
    except Exception as ex:  # noqa: BLE001 — a failed trim must not fail the run
        log.warning("shorten_to failed: %s", type(ex).__name__)
        return None
    if md == d.markdown:
        return None
    say(config, f"✂️ Trimmed to {reading_minutes(md):.1f} min")
    return d.model_copy(update={"markdown": md, "version": d.version + 1})


def reflect_sources(state: BlogState) -> list[str]:
    web = state.get("web_research")
    if web:
        return [p.url for p in web.pages]
    repo = state.get("repo")
    return [repo.url] if repo else []


@llm_guard
def reflect_node(state: BlogState, config) -> dict:
    n = state.get("reflection_rounds", 0) + 1
    e = score(state["draft"], session_id=sid(state))
    r = reflect(state["draft"], state["critique"], reflect_sources(state), session_id=sid(state), engagement=e)
    if e.reading_minutes > MAX_READ_MINUTES and r.route == "accept":  # length gate: counts toward the cap
        r = r.model_copy(update={"route": "writing", "new_issues": [*r.new_issues, *e.fixes,
                         f"Too long ({e.reading_minutes:.1f} min read): cut to {MAX_READ_MINUTES} minutes or less"]})
    say(config, f"📊 {engagement_line(e)}" + (" — rewriting" if r.route != "accept" else ""))
    say(config, f"🪞 Reflection {n}/{MAX_REFLECTION_ROUNDS}: {r.route}")
    now = BestDraft(draft=state["draft"], critique=state["critique"], engagement=e)
    best = state.get("best")
    if best is None or now.points >= best.points:
        best = now
    out = {"reflection": r, "engagement": e, "reflection_rounds": n, "best": best, "status": "reflect"}
    if r.route == "accept" or n >= MAX_REFLECTION_ROUNDS:  # heading to fact check and media
        if r.route != "accept" and best is not now:  # a rewrite can make things worse: go on with the best one
            say(config, f"🏅 Draft v{best.draft.version} scored best (critic {best.critique.score}/10), using that one")
            d = best.draft.model_copy(update={"version": state["draft"].version + 1})  # versions never repeat
            out |= {"draft": d, "critique": best.critique, "engagement": best.engagement}
        if trimmed := trim_if_long({**state, **out}, config, out["engagement"]):
            out["draft"] = trimmed
    return out


def after_reflect(state: BlogState) -> str:
    r = state.get("reflection")
    if r is None or r.route == "accept" or state.get("reflection_rounds", 0) >= MAX_REFLECTION_ROUNDS:
        return "fact_check"
    if r.route == "research":
        return "web_research" if state.get("web_research") else "research"
    return r.route
