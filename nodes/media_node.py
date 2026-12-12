"""Find media and fill {{diagram:N}} / {{media:N}} placeholders in the draft."""

from __future__ import annotations

import re

import httpx

from agents.tools.media_tool import find_media
from agents.tools.pocketflow_tool import mermaid_to_url
from contracts import BlogState, MediaItem

from ._common import say

_DIAGRAM = re.compile(r"!\[([^\]]*)\]\(\{\{diagram:\d+\}\}\)[ \t]*(?:\n+```mermaid\n(.*?)```)?", re.S)
_MEDIA = re.compile(r"!\[([^\]]*)\]\(\{\{media:(\d+)\}\}\)")


def _credit(m: MediaItem) -> str:
    bits = [b for b in (m.credit, m.license, m.source) if b]
    return f"\n\n*{' / '.join(bits)}*" if bits else ""


def fill_placeholders(md: str, media: list[MediaItem]) -> str:
    def diagram(m: re.Match) -> str:
        src = (m.group(2) or "").strip()
        return f"![{m.group(1)}]({mermaid_to_url(src)})" if src else ""  # no source -> drop

    def photo(m: re.Match) -> str:
        i = int(m.group(2))
        if i >= len(media):
            return ""
        it = media[i]
        return f"![{it.alt or m.group(1)}]({it.url}){_credit(it)}"

    out = _MEDIA.sub(photo, _DIAGRAM.sub(diagram, md))
    return re.sub(r"\n{3,}", "\n\n", out)


def media_node(state: BlogState, config) -> dict:
    items = state.get("media")
    if items is None:
        say(config, "🖼️ Finding media…")
        try:
            items = find_media(state["outline"].media_queries) if state["outline"].media_queries else []
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            items = []
            say(config, f"Media search failed ({type(e).__name__}); continuing without.")
    items = [m for m in items if m.kind != "diagram"]
    d = state["draft"]
    return {
        "media": items,
        "draft": d.model_copy(update={"markdown": fill_placeholders(d.markdown, items)}),
        "status": "media",
    }
