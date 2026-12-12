"""Deterministic readability helpers: reading time and AI-tell detection (no LLM)."""

from __future__ import annotations

import re
from functools import lru_cache

from agents import PROMPTS

WPM = 200
_FENCE = re.compile(r"(?s)```.*?```")
_IMAGE = re.compile(r"(?m)^\s*!\[[^\]]*\]\([^)]*\)\s*$")
# structural tells a word list can't catch
_PATTERNS = {
    "it's not just X, it's Y": r"\bnot just\b[^.!?\n]{1,60}[,;] (?:but |it['’]s |it is )",
    "not only ... but also": r"\bnot only\b[^.!?\n]{1,80}\bbut also\b",
    "em-dash chain": r"—[^—\n]{0,80}—",
}


@lru_cache(maxsize=1)
def _banned() -> tuple[str, ...]:
    """Phrases from the 'Banned words and phrases' line of prompts/human_voice.md."""
    text = (PROMPTS / "human_voice.md").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("Banned"))
    return tuple(p.strip() for p in line.split(":", 1)[1].split("|") if p.strip())


def _prose(md: str) -> str:
    return _IMAGE.sub("", _FENCE.sub("", md))


def reading_minutes(md: str) -> float:
    """Minutes at 200 wpm, code blocks and image lines excluded."""
    return round(len(re.findall(r"\b[\w'’-]+\b", _prose(md))) / WPM, 2)


def ai_tells(md: str) -> list[str]:
    """Banned phrases and AI-ish patterns found in the prose (code excluded), de-duplicated."""
    text = _prose(md).replace("’", "'")
    found = [
        p for p in _banned() if re.search(r"(?<!\w)" + re.escape(p.replace("’", "'")) + r"(?!\w)", text, re.I)
    ]
    found += [name for name, rx in _PATTERNS.items() if re.search(rx, text, re.I)]
    return found
