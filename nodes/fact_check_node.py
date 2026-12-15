"""Last gate before media: claims that the sources do not support are rewritten or cut."""

from __future__ import annotations

from agents.fact_check import build_sources, check_and_fix
from contracts import BlogState, FactReport

from ._common import runs_dir, say, sid


def fact_line(r: FactReport | None) -> str:
    """One or more lines for the review message."""
    if r is None:
        return ""
    if not r.checked:
        return "⚠️ Fact check could not finish: please verify numbers, commands and code yourself."
    n = len(r.found)
    line = f"🔍 Fact check: {n} unsupported claim{'s' * (n != 1)} fixed or removed" if n else "🔍 Fact check: nothing unsupported found"
    if not r.has_sources:
        line += "\n⚠️ The original source files were not available, so this check was weaker than usual."
    for u in r.unresolved[:3]:
        line += f"\n⚠️ Please verify: {u}"
    return line


def fact_check_node(state: BlogState, config) -> dict:
    d = state["draft"]
    say(config, "🔍 Checking facts against the sources…")
    src = build_sources(
        state.get("pocketflow"), state.get("web_research"), runs_dir(config) / sid(state) / "src", state.get("owner_notes")
    )
    new, report = check_and_fix(d, src, session_id=sid(state))
    if new != d:
        new = new.model_copy(update={"version": d.version + 1})
    say(config, fact_line(report))
    return {"draft": new, "fact_check": report, "status": "fact_check"}
