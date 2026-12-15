"""Shared helpers for the four deep agents (small-model friendly: short prompts, trimmed context)."""

from __future__ import annotations

import re
from pathlib import Path

from contracts import PocketFlowResult

PROMPTS = Path(__file__).parent / "prompts"
BUDGET = 6000  # max chars of repo context per LLM call


def load_prompt(name: str, **fmt: str) -> str:
    """Read agents/prompts/<name>.md; replace `{key}` so literal braces ({{media:N}}) survive."""
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    for k, v in fmt.items():
        text = text.replace("{" + k + "}", v)
    return text


def persona(role: str) -> str:
    """Shared voice rules + the `role` persona from prompts/personas.md (KeyError if unknown)."""
    parts = dict(re.findall(r"(?ms)^## (\w+)\n(.*?)(?=^## |\Z)", (PROMPTS / "personas.md").read_text(encoding="utf-8")))
    return (parts["shared"] + "\n" + parts[role]).strip()


def trim(text: str, n: int = BUDGET) -> str:
    return text if len(text) <= n else text[: n - 15].rstrip() + "\n...[trimmed]"


def review_text(md: str, local_budget: int) -> str:
    """A draft as reviewers should read it: whole (the small local models need `local_budget`), and without
    diagrams and images, because those are filled in later and are not the writer's mistake."""
    from agents.utils.settings import get_settings

    md = re.sub(r"```mermaid\n.*?```", "", md, flags=re.S)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"\n{3,}", "\n\n", re.sub(r"(?i)</?draft\b[^>]*>", "", md))
    n = 40_000 if get_settings().llm_provider == "GROQ" else local_budget
    return md if len(md) <= n else trim(md, n) + "\n(The rest is cut from this copy only. The post itself is complete.)"


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def pick_excerpt(pf: PocketFlowResult, query: str, budget: int = BUDGET) -> str:
    """Chapters ranked by word overlap with `query`, concatenated up to `budget` chars."""
    q = words(query)
    ranked = sorted(pf.chapters, key=lambda c: -len(q & words(c.title + " " + c.content[:3000])))
    out, left = [], budget
    for c in ranked:
        if left < 200:
            break
        chunk = trim(f"### Chapter {c.index}: {c.title}\n{c.content}", left)
        out.append(chunk)
        left -= len(chunk)
    return "\n\n".join(out)


def run_deep(agent, prompt: str, *, files: dict | None = None, limit: int = 15) -> str:
    """Run a deep agent once; return its final text, or "" on any failure (caller falls back)."""
    try:
        state: dict = {"messages": [{"role": "user", "content": prompt}]}
        if files:
            state["files"] = files
        out = agent.invoke(state, config={"recursion_limit": limit})
        content = out["messages"][-1].content
        return content if isinstance(content, str) else ""
    except Exception:  # noqa: BLE001 - node must never crash; direct invoke_json pipeline takes over
        return ""
