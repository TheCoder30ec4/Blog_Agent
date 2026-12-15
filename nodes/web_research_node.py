"""Topic path: fetch pages (once), synthesise a research brief, build a PocketFlow-shaped stand-in for the agents."""

from __future__ import annotations

import httpx

from agents.research_agent import research_topic as synthesize
from agents.tools.web_research_tool import research_topic as fetch_web
from agents.tools.web_research_tool import take_extras
from contracts import BlogState, Chapter, PocketFlowResult, WebResearch

from ._common import fail, llm_guard, say, sid


def pseudo_pocketflow(web: WebResearch) -> PocketFlowResult:
    """Planning/writing agents read chapters; each fetched page becomes one."""
    chapters = [Chapter(index=i, title=p.title or p.url, path=p.url, content=p.text) for i, p in enumerate(web.pages, 1)]
    index = f"{web.query}\n" + "\n".join(f"{c.index}. {c.title} {c.path}" for c in chapters)
    return PocketFlowResult(project=web.query[:60], output_dir="", index_md=index, chapters=chapters)


@llm_guard
def web_research_node(state: BlogState, config) -> dict:
    web = state.get("web_research")
    if web is None:  # reflect loops reuse the fetched pages
        say(config, "🌐 Searching the web…")
        try:
            web = fetch_web(state["source"])
        except (httpx.HTTPError, RuntimeError, ValueError, OSError) as e:
            return fail(state, config, f"web research failed: {type(e).__name__}: {e}", exc=e, stage="Web research")
        if not web.pages:
            return fail(state, config, "web research found no pages", notify="❌ Web research found nothing usable. Try another link or topic.")
    notes, talk = take_extras(web.query)
    for n in notes:
        say(config, f"🌐 {n}")
    brief = synthesize(web, session_id=sid(state), **({"talk": talk} if talk else {}))
    say(config, f"💡 Topic: {brief.chosen.title} ({len(web.pages)} sources)")
    return {"web_research": web, "research": brief, "pocketflow": pseudo_pocketflow(web), "status": "research"}
