"""Push draft to the site as a draft, send a preview, wait for the owner's decision.

Split in two nodes so the interrupt() re-run on resume doesn't repeat the side effects.
"""

from __future__ import annotations

import httpx
from langgraph.types import interrupt

from agents.tools.preview_tool import create_preview
from agents.tools.website_mcp import ToolNotAllowed
from agents.tools.whatsapp_tool import parse_reply
from agents.utils.settings import get_settings
from contracts import BlogState, ReviewDecision

from ._common import fail, say, sid, website

_SITE_ERRORS = (RuntimeError, ValueError, ToolNotAllowed, httpx.HTTPError)


def review_prepare_node(state: BlogState, config) -> dict:
    d, seo = state["draft"], state["seo"]
    try:
        site = website(config)
        if bid := state.get("site_draft_id"):
            site.update_blog_draft(bid, d, seo)
        else:
            bid = site.create_blog_draft(d, seo)
    except _SITE_ERRORS as e:
        return fail(state, config, f"saving site draft failed: {type(e).__name__}: {e}")
    preview = create_preview(d, seo, state.get("media", []), sid(state), token=get_settings().github_token or None)
    crit = state.get("critique")
    say(
        config,
        f"📝 Draft v{d.version} ready for review: {d.title}\n{preview}\n"
        f"SEO {seo.score}/100 | Critic {f'{crit.score}/10' if crit else 'n/a'}\n"
        "Reply: approve / changes: <what to change> / stop",
    )
    return {"site_draft_id": bid, "preview_url": preview, "status": "awaiting_review"}


def human_review_node(state: BlogState, config) -> dict:
    payload = {"kind": "review", "preview_url": state.get("preview_url", "")}
    while True:
        r = parse_reply(str(interrupt(payload)))
        if r.action in ("approve", "changes", "stop"):
            break
        say(config, "Reply: approve / changes: <what to change> / stop")
    decision = ReviewDecision(action=r.action, feedback=r.text if r.action == "changes" else "")
    if r.action == "stop":
        say(config, "🛑 Stopped. Nothing published (draft stays on the site as unpublished).")
        return {"review": decision, "status": "stopped"}
    say(config, "✅ Approved, publishing…" if r.action == "approve" else "🔁 Revising with your feedback…")
    return {"review": decision, "status": "reviewed"}


def after_review(state: BlogState) -> str:
    return {"approve": "publish", "changes": "writing"}.get(state["review"].action, "end")
