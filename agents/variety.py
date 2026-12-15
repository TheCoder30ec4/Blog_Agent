"""Variety between posts: format, opening and cover style rotate; memes, GIFs and pictures do not repeat in a window."""

from __future__ import annotations

import logging
import random
import re

from contracts import StyleChoice

log = logging.getLogger(__name__)

MEDIA_WINDOW = 10  # posts: no meme template, GIF or picture repeats inside this many posts
STYLE_WINDOW = 5  # posts: no format, opening or cover style repeats inside this many posts

FORMATS = {
    "teardown": "Take the project apart piece by piece: what each part does and how the parts connect. Sections follow the parts.",
    "how-to": "A practical walk-through: the goal first, then ordered steps the reader can follow, then what to check.",
    "myth-busting": "Name two or three common beliefs about the topic, then test each one against what the sources show.",
    "comparison": "Set the topic against the usual alternative: where each one fits, where it hurts, and a rule for choosing.",
    "lessons-list": "Numbered lessons the design teaches, each one a heading with a short concrete example.",
    "q-and-a": "Headings are the questions a newcomer really asks; each section answers its question directly.",
    "build-log": "Follow the code in the order it runs, as a guided read of the source: entry point, middle, result. Describe what the code does, never what you ran.",
    "decision-guide": "Help the reader decide whether to use it: who it is for, who should skip it, and the questions to ask first.",
}
OPENINGS = {
    "imagined-scene": "Open on a short imagined scene (clearly imagined, written in the second person).",
    "number": "Open with one figure copied from the provided text. If the text has no figure, open with a direct problem instead.",
    "contrarian": "Open by stating what most people believe, then break it in one sentence.",
    "open-question": "Open with a question the post will answer by the end.",
    "direct-problem": "Open by naming the pain the reader has right now.",
    "analogy": "Open with an everyday comparison that explains the core idea, then name the real thing.",
    "mini-dialogue": "Open with a two-line imagined exchange between a newcomer and a colleague.",
    "code-first": "Open with one to three real lines copied from the source files, then say what they do. If no code is given, open with a direct problem instead.",
}
COVER_STYLES = {
    "flat-sunset": "warm sunset palette, clean flat vector style",
    "blueprint": "white line drawing on a deep blue blueprint grid, technical drawing look",
    "paper-cut": "layered paper cut-out collage, soft shadows, pastel colors",
    "isometric-neon": "isometric 3d scene, glowing cyan and magenta on a dark background",
    "watercolor": "loose watercolor wash, muted greens and ochre, visible paper texture",
    "pixel-art": "retro 16-bit pixel art scene, small limited palette",
    "woodcut": "black ink woodcut print, high contrast, one red accent",
    "low-poly": "low-poly geometric 3d render, cool teal to violet gradient",
    "risograph": "two-color risograph print, grainy halftone dots, pink and teal",
    "mid-century": "mid-century modern poster, bold geometric shapes, mustard and teal",
}
_NO_TEXT = ", no text, no letters, no logos"


def _fresh(names, used: set[str], rng: random.Random) -> str:
    return rng.choice([n for n in names if n not in used] or list(names))


def pick_style(store, run_id: str, *, rng: random.Random | None = None) -> StyleChoice:
    """A format, opening and cover style that none of the last STYLE_WINDOW posts used. Recorded in the store."""
    rng = rng or random.Random()
    recent = store.recent_styles(STYLE_WINDOW, exclude_run=run_id)
    style = StyleChoice(
        format=_fresh(FORMATS, {s.format for s in recent}, rng),
        opening=_fresh(OPENINGS, {s.opening for s in recent}, rng),
        cover_style=_fresh(COVER_STYLES, {s.cover_style for s in recent}, rng),
    )
    store.use_style(run_id, style)
    return style


def reroll_cover(store, run_id: str, style: StyleChoice, *, rng: random.Random | None = None) -> StyleChoice:
    """Another cover style (not the current one, not a recent one). Format and opening stay."""
    used = {s.cover_style for s in store.recent_styles(STYLE_WINDOW, exclude_run=run_id)} | {style.cover_style}
    new = style.model_copy(update={"cover_style": _fresh(COVER_STYLES, used, rng or random.Random())})
    store.use_style(run_id, new)
    return new


def style_prompt(style: StyleChoice | None) -> str:
    """Prompt text for planner and writer. Empty without a style."""
    if not style:
        return ""
    return (
        f"Shape of this post (it replaces any default story arc):\n"
        f"- Format ({style.format}): {FORMATS.get(style.format, style.format)}\n"
        f"- Opening ({style.opening}): {OPENINGS.get(style.opening, style.opening)}\n"
        "Honesty rules still apply: never claim to have run, timed, debugged or deployed anything."
    )


def cover_art(style: StyleChoice | None) -> str:
    """Art direction for the cover illustration, "" when there is no style."""
    return COVER_STYLES[style.cover_style] + _NO_TEXT if style and style.cover_style in COVER_STYLES else ""


def backfill(store, checkpointer, *, limit: int = 40) -> int:
    """Fill an empty history from the pictures of already published posts. Returns posts added. Never raises."""
    try:
        if store.recent_media(1) or store.recent_styles(1):
            return 0
        latest: dict[str, tuple[str, dict]] = {}
        for t in checkpointer.list(None):
            cfg = t.config["configurable"]
            vals = (t.checkpoint or {}).get("channel_values") or {}
            ts = str(t.checkpoint.get("ts", ""))
            tid = cfg.get("thread_id", "")
            if tid and (tid not in latest or ts > latest[tid][0]) and vals.get("publish") and vals.get("draft"):
                latest[tid] = (ts, vals)
        n = 0
        for tid, (_, vals) in sorted(latest.items(), key=lambda kv: kv[1][0])[-limit:]:
            d, kinds = vals["draft"], {m.url: m for m in vals.get("media") or []}
            for url in dict.fromkeys(re.findall(r"!\[[^\]]*\]\((https://\S+?)\)", d.markdown)):
                if "mermaid.ink" in url:
                    continue
                m = kinds.get(url)
                store.use_media(tid, url, m.kind if m else "photo", m.template if m else "")
            if d.hero_image:
                store.use_media(tid, d.hero_image, "cover")
            if style := vals.get("style"):
                store.use_style(tid, style)
            n += 1
        return n
    except Exception as e:  # noqa: BLE001 - history is a nicety; it must never fail the start
        log.warning("variety backfill skipped: %s", type(e).__name__)
        return 0
