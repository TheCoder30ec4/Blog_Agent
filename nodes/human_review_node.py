"""Save the draft on the site, send a preview, wait for the owner's decision.

Three nodes so interrupt() re-runs on resume don't repeat side effects, and the site draft id is
checkpointed as soon as the draft exists (no orphan drafts after a crash).

The decision is bound to the draft version the owner saw: an approve records "approved draft vN" in
ReviewDecision.feedback and publish_node refuses unless N == state.draft.version.
"""

from __future__ import annotations

import logging
import re
import sqlite3

import httpx
from langgraph.types import interrupt

from agents.feedback import route_feedback
from agents.tools.preview_tool import create_preview
from agents.tools.website_mcp import ToolNotAllowed
from agents.tools.whatsapp_tool import parse_reply
from agents.utils.settings import get_settings
from agents.utils.store import get_store
from contracts import BlogState, FeedbackRoute, ReviewDecision, Source

from ._common import engagement_line, fail, say, sid, website
from .fact_check_node import fact_line
from .media_node import image_urls

log = logging.getLogger(__name__)

_SITE_ERRORS = (RuntimeError, ValueError, ToolNotAllowed, httpx.HTTPError)
_APPROVED = re.compile(r"approved draft v(\d+)")


def approved_version(rv: ReviewDecision | None) -> int | None:
    m = _APPROVED.fullmatch(rv.feedback) if rv and rv.action == "approve" else None
    return int(m.group(1)) if m else None


def _topic_path(state: BlogState) -> bool:
    return bool((src := state.get("source")) and src.kind == "topic")


def review_save_node(state: BlogState, config) -> dict:
    d, seo = state["draft"], state["seo"]
    if state.get("redo_media"):  # live post: nothing is written to the site before approve
        return {"status": "draft_saved"}
    try:
        site = website(config)
        bid = state.get("site_draft_id")
        if not bid:  # reuse an existing draft with this slug instead of creating a duplicate
            bid = next((str(b.get("id") or b["slug"]) for b in site.list_blogs() if b.get("slug") == d.slug), None)
        if bid:
            site.update_blog_draft(bid, d, seo)
        else:
            bid = site.create_blog_draft(d, seo)
    except _SITE_ERRORS as e:
        return fail(state, config, f"saving site draft failed: {type(e).__name__}: {e}", exc=e, stage="Saving the site draft")
    return {"site_draft_id": bid, "status": "draft_saved"}


def record_variety(state: BlogState) -> None:
    """Remember the pictures and style of the draft the owner is about to see. Never fails the run."""
    d, rid = state["draft"], sid(state)
    kinds = {m.url: m for m in state.get("media", [])}
    try:
        store = get_store()
        for url in image_urls(d.markdown):
            m = kinds.get(url)
            store.use_media(rid, url, m.kind if m else "photo", m.template if m else "")
        if d.hero_image:
            store.use_media(rid, d.hero_image, "cover")
        if style := state.get("style"):
            store.use_style(rid, style)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as e:
        log.warning("variety history not saved: %s", type(e).__name__)


def review_prepare_node(state: BlogState, config) -> dict:
    d, seo = state["draft"], state["seo"]
    record_variety(state)
    preview = create_preview(d, seo, state.get("media", []), sid(state), token=get_settings().github_token or None)
    crit, eng = state.get("critique"), state.get("engagement")
    say(
        config,
        f"📝 Draft v{d.version} ready for review: {d.title}\n{preview}\n"
        f"SEO {seo.score}/100 | Critic {f'{crit.score}/10' if crit else 'n/a'}\n"
        + (f"{engagement_line(eng)}\n" if eng else "")
        + (f"{facts}\n" if (facts := fact_line(state.get("fact_check"), details=True)) and not state.get("redo_media") else "")
        + f"Reply to Draft v{d.version}: approve / changes: <what to change> / stop",
    )
    return {"preview_url": preview, "status": "awaiting_review"}


def human_review_node(state: BlogState, config) -> dict:
    ver = state["draft"].version
    payload = {"kind": "review", "draft_version": ver, "site_draft_id": state.get("site_draft_id", ""),
               "preview_url": state.get("preview_url", "")}
    while True:
        v = interrupt(payload)
        text, seen = (str(v.get("text", "")), v.get("draft_version")) if isinstance(v, dict) else (str(v), None)
        if seen is not None and seen != ver:  # reply was meant for another draft
            say(config, f"Ignored a reply for Draft v{seen}; please reply to Draft v{ver}.")
            continue
        r = parse_reply(text)
        if r.action in ("approve", "changes", "stop"):
            break
        say(config, f"Reply to Draft v{ver}: approve / changes: <what to change> / stop")
    if r.action == "stop":
        say(config, "🛑 Stopped. The live post is unchanged." if state.get("redo_media")
            else "🛑 Stopped. Nothing published (draft stays on the site as unpublished).")
        return {"review": ReviewDecision(action="stop"), "status": "stopped"}
    if r.action == "approve":
        say(config, f"✅ Draft v{ver} approved, publishing…")
        return {"review": ReviewDecision(action="approve", feedback=f"approved draft v{ver}"), "status": "reviewed"}
    # redo-media: the post is live, so any feedback can only be about the pictures
    route = FeedbackRoute(target="media", media_request=r.text[:300]) if state.get("redo_media") else route_feedback(r.text, session_id=sid(state))
    say(config, {"media": "🔁 Changing only the pictures…", "topic": "🔁 New direction, planning again…"}.get(route.target, "🔁 Revising with your feedback…"))
    out: dict = {"review": ReviewDecision(action="changes", feedback=r.text), "feedback_route": route, "status": "reviewed"}
    if route.target == "topic" and _topic_path(state):  # topic path: the old pages do not fit the new subject
        out |= {"source": Source(kind="topic", text=route.topic or r.text[:300]), "web_research": None}
    return out


def after_review(state: BlogState) -> str:
    if state["review"].action != "changes":
        return {"approve": "publish"}.get(state["review"].action, "end")
    route = state.get("feedback_route")
    if state.get("redo_media") or (route and route.target == "media"):
        return "media"
    if route and route.target == "topic":
        return "web_research" if _topic_path(state) else "planning"
    return "writing"
