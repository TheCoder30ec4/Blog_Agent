"""Critic agent: scores a Draft (Critique) and applies SEO fixes for failed checks only.

The vendored SEO skill (agents/skills/seo, MIT) is loaded through the deepagents `skills`
parameter: the StateBackend has no disk, so SKILL.md is seeded into the agent's virtual files.
"""

from __future__ import annotations

import re
from pathlib import Path

import openai
from deepagents.backends.utils import create_file_data
from pydantic import BaseModel

from agents import BUDGET, load_prompt, persona, review_text, run_deep, trim
from agents.subagents import SUBAGENTS, build_subagents
from agents.utils import call_llm
from agents.utils.guards import safe_deep_agent
from contracts import Critique, Draft, EngagementReport, Outline, Reflection, SeoReport

SKILL_DIR = Path(__file__).parent / "skills" / "seo"
SKILL_PATH = "/skills/seo-audit/SKILL.md"  # directory name must equal the skill's `name`
_DEGRADE = (call_llm.LLMUnavailable, openai.APIStatusError)


class _SeoFix(BaseModel):
    title: str = ""
    meta_description: str = ""
    headings: list[dict[str, str]] = []
    intro_sentence: str = ""


def seed_files() -> dict:
    return {SKILL_PATH: create_file_data((SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))}


def build_critic_agent(*, session_id: str | None = None):
    model = call_llm.get_model("critic", session_id=session_id)
    return safe_deep_agent(
        model=model,
        tools=[],
        system_prompt=persona("critic")
        + "\n\n"
        + _cards()
        + "\n\n"
        + (
            "You are a strict blog editor. Skim the draft you are given, name the 3 biggest problems in "
            "short bullets. Do not rewrite it. Use the seo-audit skill only if SEO is the problem."
        ),
        subagents=build_subagents(["seo_optimizer"], [], model),
        skills=["/skills/"],
        name="critic",
    )


def _cards() -> str:
    return load_prompt("human_voice") + "\n" + load_prompt("copy_edit")


def run_critic(draft: Draft, outline: Outline, *, session_id: str) -> Critique:
    text = review_text(draft.markdown, BUDGET)
    notes = run_deep(
        build_critic_agent(session_id=session_id),
        f"Title: {draft.title}\n\n{text}",
        files=seed_files(),
    )
    prompt = persona("critic") + "\n\n" + _cards() + "\n\n" + load_prompt(
        "critic",
        keyword=outline.keyword,
        sections=", ".join(s.heading for s in outline.sections),
        notes=trim(notes, 1200) or "(none)",
        draft=f"# {draft.title}\n\n{text}",
    )
    c = call_llm.invoke_json(prompt, Critique, session_id=session_id)
    c.approved = c.score >= 7
    if c.score < 4:
        call_llm.report_feedback(
            f"Critic scored draft {c.score}/10: {'; '.join(c.issues[:3])}",
            kind="bad_answer",
            session_id=session_id,
        )
    return c


def _cut(s: str, hi: int) -> str:
    """Hard-limit `s` to <= hi chars on a word boundary (deterministic last resort)."""
    if len(s) <= hi:
        return s
    out = s[:hi].rsplit(" ", 1)[0].rstrip(" ,;:-") if " " in s[:hi] else s[:hi]
    return re.sub(r"(?i)(?:\s+(?:a|an|the|and|or|for|of|to|in|on|with|by|from|via))+$", "", out).rstrip(" ,;:-")


def run_seo_optimize(draft: Draft, report: SeoReport, outline: Outline, *, session_id: str) -> Draft:
    failed = [c for c in report.checks if not c.passed]
    if not failed:
        return draft
    names = " | ".join(c.name for c in failed)
    h2 = re.findall(r"(?m)^## (.+?)\s*$", draft.markdown)
    prompt = load_prompt(
        "seo_optimize",
        keyword=outline.keyword,
        failed="\n".join(f"- {c.name}: {c.detail}" for c in failed),
        title=draft.title,
        meta=draft.meta_description or "(empty)",
        headings="\n".join(f"- {h}" for h in h2) or "(none)",
        intro=trim(draft.markdown, 600),
    )
    system = SUBAGENTS["seo_optimizer"]["system_prompt"]
    try:
        fix = call_llm.invoke_json(
            f"{system}\n\n{prompt}",
            _SeoFix,
            session_id=session_id,
        )
    except _DEGRADE:
        fix = _SeoFix()
    title, meta, md = draft.title, draft.meta_description, draft.markdown
    if "title" in names and fix.title.strip():
        title = _cut(fix.title.strip(), 60)
    if "meta" in names and fix.meta_description.strip():
        meta = _cut(fix.meta_description.strip(), 160)
    if "H2" in names or "heading" in names:
        for h in fix.headings:
            old, new = h.get("old", "").strip(), h.get("new", "").strip()
            if old in h2 and new and old != "Links & Resources":  # the footer is found again by this heading
                md = md.replace(f"## {old}", f"## {new}", 1)
    if "first 100" in names and fix.intro_sentence.strip():
        md = fix.intro_sentence.strip() + ("\n\n" if md.lstrip().startswith(("#", "!", "```")) else " ") + md
    if "alt" in names:  # deterministic: empty alt -> nearest heading text
        md = re.sub(r"!\[\s*\]\(", f"![{outline.keyword}](", md)
    return draft.model_copy(update={"title": title, "meta_description": meta, "markdown": md})


def reflect(
    draft: Draft,
    critique: Critique,
    sources: list[str],
    session_id: str | None = None,
    engagement: EngagementReport | None = None,
) -> Reflection:
    """The critic re-reads its own critique against draft + sources and picks where to loop back."""
    prompt = persona("critic") + "\n\n" + load_prompt(
        "reflect",
        score=str(critique.score),
        approved=str(critique.approved).lower(),
        issues="\n".join(f"- {i}" for i in critique.issues) or "(none)",
        sources="<sources>\n" + trim("\n".join(f"- {re.sub(r'(?i)</?sources>', '', s)}" for s in sources) or "(none)", 2000) + "\n</sources>",
        draft=review_text(f"# {draft.title}\n\n{draft.markdown}", 3500),
    )
    r = call_llm.invoke_json(prompt, Reflection, session_id=session_id)
    if critique.approved and not (r.kept_issues or r.new_issues):
        r.route = "accept"  # nothing left to fix
    if engagement is not None and not engagement.engaging:  # boring/long/robotic draft never ships
        r.new_issues = [*r.new_issues, *(engagement.fixes or ["Make it more engaging, shorter and less robotic."])]
        if r.route == "accept":
            r.route = "writing"
    return r
