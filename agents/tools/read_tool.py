"""Read tools for the deep agents: in-memory over a PocketFlowResult. No real filesystem access."""

from __future__ import annotations

from langchain.tools import tool

from contracts import PocketFlowResult

MAX_CHARS = 6000


def make_read_tools(pf: PocketFlowResult) -> list:
    chapters = {c.index: c for c in pf.chapters}

    @tool
    def list_chapters() -> str:
        """List chapter numbers and titles of the repository summary."""
        return "\n".join(f"{c.index}: {c.title}" for c in pf.chapters) or "no chapters"

    @tool
    def read_chapter(index: int) -> str:
        """Read one chapter (trimmed to 6000 chars) by its number."""
        c = chapters.get(index)
        return f"Error: no chapter {index}" if c is None else c.content[:MAX_CHARS]

    @tool
    def read_chapter_lines(index: int, start_line: int, end_line: int) -> str:
        """Read an inclusive 1-indexed line range of one chapter."""
        c = chapters.get(index)
        if c is None or start_line < 1 or end_line < start_line:
            return "Error: bad chapter or line range"
        lines = c.content.splitlines()[start_line - 1 : end_line]
        return "\n".join(f"{n}: {t}" for n, t in enumerate(lines, start_line))[:MAX_CHARS]

    return [list_chapters, read_chapter, read_chapter_lines]
