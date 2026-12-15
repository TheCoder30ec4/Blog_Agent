"""Engagement agent: the impatient reader scores how engaging a Draft is."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agents import load_prompt, persona, review_text
from agents.tools.readability import ai_tells, reading_minutes
from agents.utils import call_llm
from contracts import Draft, EngagementReport

MAX_MINUTES, MAX_TELLS, MIN_OVERALL = 3.0, 2, 7


class _Scores(BaseModel):
    hook: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    skimmability: int = Field(ge=0, le=10)
    voice: int = Field(ge=0, le=10)
    overall: int = Field(ge=0, le=10)
    fixes: list[str] = []


def score(draft: Draft, session_id: str | None = None) -> EngagementReport:
    md = f"# {draft.title}\n\n{draft.markdown}"
    tells, mins = ai_tells(md), reading_minutes(md)
    prompt = persona("engagement") + "\n\n" + load_prompt(
        "engagement", tells=", ".join(tells) or "none", draft=review_text(md, 4500)
    )
    s = call_llm.invoke_json(prompt, _Scores, session_id=session_id)  # invoke_json does the repair retry
    fixes = list(s.fixes[:4])
    if mins > MAX_MINUTES:
        fixes.append(f"Cut it down: it is a {mins:.1f} minute read, aim for 2-3.")
    if tells:
        fixes.append("Remove robotic phrases: " + ", ".join(tells))
    return EngagementReport(
        **s.model_dump(exclude={"fixes"}),
        reading_minutes=mins,  # deterministic values override anything the model says
        ai_tells=tells,
        fixes=fixes,
        engaging=s.overall >= MIN_OVERALL and mins <= MAX_MINUTES and len(tells) <= MAX_TELLS,
    )
