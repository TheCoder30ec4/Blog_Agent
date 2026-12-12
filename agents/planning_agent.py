"""Planning agent: turns the chosen topic into an Outline (solution-architect subagent for architecture)."""

from __future__ import annotations

import re

from agents import BUDGET, load_prompt, run_deep, trim
from agents.subagents import build_subagents
from agents.tools.read_tool import make_read_tools
from agents.utils import call_llm
from agents.utils.guards import safe_deep_agent
from contracts import Outline, PocketFlowResult, ResearchBrief


def build_planning_agent(pf: PocketFlowResult, *, session_id: str | None = None):
    model = call_llm.get_model("planning", session_id=session_id)
    tools = make_read_tools(pf)
    return safe_deep_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "You plan technical blog posts from repository chapter summaries. Read at most 2 chapters, "
            "delegate the architecture overview to the solution-architect subagent once, and reply with "
            "short notes (under 150 words)."
        ),
        subagents=build_subagents(["solution_architect"], tools, model),
        name="planning",
    )


def _slug(s: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", s.lower())).strip("-")[:60].strip("-")


def run_planning(brief: ResearchBrief, pf: PocketFlowResult, *, session_id: str) -> Outline:
    c = brief.chosen
    notes = run_deep(
        build_planning_agent(pf, session_id=session_id),
        f"Topic: {c.title}. {c.concept}\nGive architecture notes for this post.",
    )
    prompt = load_prompt(
        "planning",
        title=c.title,
        concept=c.concept,
        angle=c.angle or "-",
        facts="\n".join(f"- {f}" for f in brief.key_facts[:8]) or "-",
        chapters=trim("\n".join(f"{ch.index}: {ch.title}" for ch in pf.chapters), BUDGET // 2),
        notes=trim(notes, 1500) or "(none)",
    )
    o = call_llm.invoke_json(prompt, Outline, session_id=session_id)
    o.keyword = o.keyword.strip() or " ".join(c.title.split()[:3])
    o.slug = _slug(o.slug or o.keyword) or _slug(o.keyword)
    return o
