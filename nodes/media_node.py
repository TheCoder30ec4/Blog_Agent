"""Find media and fill {{diagram:N}} / {{media:N}} placeholders in the draft."""

from __future__ import annotations

import re

import httpx

from agents.tools import cover_tool
from agents.tools.media_tool import _allowed, find_media, keywords
from agents.tools.pocketflow_tool import mermaid_to_url
from contracts import BlogState, MediaItem

from ._common import say

_DIAGRAM = re.compile(r"!\[([^\]]*)\]\(\{\{diagram:\d+\}\}\)[ \t]*(?:\n+```mermaid\n(.*?)```)?", re.S)
_ANY_PLACEHOLDER = re.compile(r"!\[[^\]]*\]\(\{\{[^}]*\}\}\)")
_IMG_LINE = re.compile(r"!\[[^\]]*\]\((\S+?)\)(?:[ \t]*\n+\*[^\n]*\*)?")  # image + optional credit line
_H2 = re.compile(r"^## (?!Links & Resources).*$", re.M)
_FENCE = re.compile(r"```.*?```", re.S)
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
    out = _ANY_PLACEHOLDER.sub("", out)  # never ship an unresolved {{...}}
    return re.sub(r"\n{3,}", "\n\n", out)


def strip_disallowed_images(md: str) -> str:
    """Drop image lines (and their credit line) whose host the site CSP blocks."""
    out = _IMG_LINE.sub(lambda m: m.group(0) if m.group(1).startswith("{{") or _allowed(m.group(1)) else "", md)
    return re.sub(r"\n{3,}", "\n\n", out)


def dedupe_images(md: str, hero: str = "") -> str:
    """Keep the first use of each image URL; drop repeats (and the hero URL) with their credit line."""
    seen = {hero} if hero else set()

    def keep(m: re.Match) -> str:
        u = m.group(1)
        if u in seen:
            return ""
        seen.add(u)
        return m.group(0)

    return re.sub(r"\n{3,}", "\n\n", _IMG_LINE.sub(keep, md))


def _queries(outline) -> list[str]:
    base = outline.media_queries or [outline.keyword or outline.title]
    out: list[str] = []
    for q in base:
        for x in (q, *keywords(q)):
            if x and x not in out:
                out.append(x)
    return out[:4]


def pick_one_each(items: list[MediaItem]) -> list[MediaItem]:
    """1 photo, 1 gif, 1 meme (when available), in that order."""
    return [nxt for k in ("photo", "gif", "meme") if (nxt := next((m for m in items if m.kind == k), None))]


def insert_placeholders(md: str, n: int) -> str:
    """Put {{media:i}} under spread-out H2s (1st, middle, last-but-one). Fenced code is ignored."""
    masked = _FENCE.sub(lambda m: "\0" * len(m.group(0)), md)
    heads = list(_H2.finditer(masked))
    if not heads or n == 0:
        return md
    k = len(heads)
    slots = list(dict.fromkeys([0, k // 2, max(k - 2, 0)]))[:n]
    for i, pos in sorted(enumerate(slots), key=lambda t: -t[1]):  # back to front keeps offsets valid
        end = heads[pos].end()
        md = f"{md[:end]}\n\n![]({{{{media:{i}}}}})\n{md[end:]}"
    return md


def pick_hero(state: BlogState, media: list[MediaItem]) -> tuple[str, str]:
    """Cover (url, credit): cover_tool first, else first photo, else first gif, else "" (never a diagram)."""
    d, o = state.get("draft"), state.get("outline")
    if d and o:
        try:
            url, credit = cover_tool.pick_cover(d.title, [*o.media_queries, o.keyword] if o.keyword else o.media_queries)
        except (httpx.HTTPError, RuntimeError, ValueError):
            url, credit = "", ""
        if url:
            return url, credit
    for kind in ("photo", "gif"):
        if m := next((x for x in media if x.kind == kind), None):
            return m.url, ""
    return "", ""


def add_cover_credit(md: str, credit: str) -> str:
    """Italic credit line under the first paragraph (once)."""
    line = f"*{credit}*"
    if not credit or line in md:
        return md
    blocks = md.split("\n\n")
    i = next((k for k, b in enumerate(blocks) if b.strip() and not b.lstrip().startswith(("#", "!", "```"))), None)
    if i is None:
        return md
    blocks.insert(i + 1, line)
    return "\n\n".join(blocks)


def media_node(state: BlogState, config) -> dict:
    items = state.get("media")
    rv = state.get("review")
    if state.get("redo_media") and rv and rv.action == "changes":
        items = None  # owner asked for other media: search again
    outline, d = state["outline"], state["draft"]
    if items is None:
        say(config, "🖼️ Finding media…")
        try:
            items = find_media(_queries(outline))
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            items = []
            say(config, f"Media search failed ({type(e).__name__}); continuing without.")
    items = [m for m in items if m.kind != "diagram"]
    md = d.markdown
    has_ph = bool(_MEDIA.search(md))
    has_img = any(_allowed(u) and "mermaid.ink" not in u for u in re.findall(r"!\[[^\]]*\]\((\S+?)\)", md))
    if not has_ph and not has_img:  # writer left none: place one of each kind ourselves
        items = pick_one_each(items)
        md = insert_placeholders(md, len(items))
    md = fill_placeholders(md, items)
    upd: dict = {"markdown": md}
    hero, credit = pick_hero(state, items)
    upd["hero_image"] = hero or d.hero_image
    upd["markdown"] = dedupe_images(md, upd["hero_image"] or "")
    if hero:
        upd["markdown"] = add_cover_credit(upd["markdown"], credit)
    if state.get("redo_media"):
        upd["version"] = d.version + 1
    return {"media": items, "draft": d.model_copy(update=upd), "status": "media"}
