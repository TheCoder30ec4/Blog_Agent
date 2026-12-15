"""Last gate before media: claims that the sources do not support are rewritten, edited by the writer, or cut."""

from __future__ import annotations

from agents.fact_check import check_and_fix
from agents.writing_agent import revise
from contracts import BlogState, FactReport

from ._common import fact_sources, llm_guard, say, sid

SHOWN = 5  # fixes listed in the review message


def fact_line(r: FactReport | None, *, details: bool = False) -> str:
    """One or more lines for WhatsApp; `details` lists the main fixes."""
    if r is None:
        return ""
    if not r.checked:
        return "⚠️ Fact check could not finish: please verify numbers, commands and code yourself."
    n = len(r.found)
    line = f"🔍 Fact check: {n} unsupported claim{'s' * (n != 1)} fixed or removed" if n else "🔍 Fact check: nothing unsupported found"
    if details:
        line += "".join(f"\n  • {' '.join(f.replace('```', ' ').split())[:140]}" for f in r.found[:SHOWN])
        if n > SHOWN:
            line += f"\n  • and {n - SHOWN} more"
    if not r.has_sources:
        line += "\n⚠️ The original source files were not available, so this check was weaker than usual."
    for u in r.unresolved[:3]:
        line += f"\n⚠️ Please verify: {u}"
    return line


@llm_guard
def fact_check_node(state: BlogState, config) -> dict:
    d, src, s = state["draft"], fact_sources(state, config), sid(state)
    say(config, "🔍 Checking facts against the sources…")

    def writer(draft, notes, only):
        return revise(draft, notes, sources=src, only=only, session_id=s)

    new, report = check_and_fix(d, src, session_id=s, revise=writer)
    if new != d:
        new = new.model_copy(update={"version": d.version + 1})
    say(config, fact_line(report))
    return {"draft": new, "fact_check": report, "status": "fact_check"}
