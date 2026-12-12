"""Research agent: reads the repo summary, proposes >=5 topic ideas, chooses one."""

from __future__ import annotations

import re

from agents import BUDGET, load_prompt, persona, run_deep, trim
from agents.tools.read_tool import make_read_tools
from agents.utils import call_llm
from agents.utils.guards import safe_deep_agent
from contracts import PocketFlowResult, RepoCandidate, ResearchBrief, WebResearch


def build_research_agent(pf: PocketFlowResult, *, session_id: str | None = None):
    model = call_llm.get_model("research", session_id=session_id)
    return safe_deep_agent(
        model=model,
        tools=make_read_tools(pf),
        system_prompt=persona("researcher")
        + "\n\n"
        + load_prompt("research_prompt", folder_path="the chapter tools (list_chapters, read_chapter)"),
        name="research",
    )


def run_research(pf: PocketFlowResult, repo: RepoCandidate, *, session_id: str) -> ResearchBrief:
    chapters = "\n".join(f"{c.index}: {c.title} - {c.content[:150].strip()!r}" for c in pf.chapters)
    notes = run_deep(
        build_research_agent(pf, session_id=session_id),
        "List the chapters, read the 2 most interesting ones, and reply with 5 short bullet notes.",
    )
    prompt = persona("researcher") + "\n\n" + load_prompt(
        "research",
        repo=f"{repo.full_name} - {repo.description}",
        chapters=trim(pf.index_md[:1500] + "\n" + chapters, BUDGET),
        notes=trim(notes, 1500) or "(none)",
    )
    brief = call_llm.invoke_json(prompt, ResearchBrief, session_id=session_id)
    if brief.chosen not in brief.ideas:
        brief.ideas.insert(0, brief.chosen)
    return brief


def _clean(s: str) -> str:
    """Neutralise delimiter tags inside untrusted web text."""
    return re.sub(r"(?i)</?\s*(page|fetched_pages)\b[^>]*>", "", s).replace('"', "'")


def research_topic(web: WebResearch, session_id: str | None = None) -> ResearchBrief:
    """Topic ideas grounded only in the fetched pages; references are filtered to fetched URLs."""
    pages = web.pages[:6]
    allowed = {p.url for p in pages}
    text = "\n".join(
        f'<page url="{_clean(p.url)}">\nTitle: {_clean(p.title)}\n{_clean(trim(p.text, 1500))}\n</page>' for p in pages
    )
    text = f"<fetched_pages>\n{text or '(no pages fetched)'}\n</fetched_pages>"
    prompt = persona("researcher") + "\n\n" + load_prompt("research_topic", query=web.query, pages=trim(text, BUDGET))
    brief = call_llm.invoke_json(prompt, ResearchBrief, session_id=session_id)
    for idea in [*brief.ideas, brief.chosen]:
        idea.references = [u for u in dict.fromkeys(idea.references) if u in allowed]  # drop invented URLs
    if brief.chosen not in brief.ideas:
        brief.ideas.insert(0, brief.chosen)
    return brief
