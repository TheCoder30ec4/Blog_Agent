"""Publish: only reachable after an approve decision (checked again here and in WebsiteClient)."""

from __future__ import annotations

import httpx

from agents.tools.crosspost_tool import post_devto, post_hashnode
from agents.tools.website_mcp import ToolNotAllowed
from agents.utils.settings import get_settings
from contracts import BlogState, PublishResult

from ._common import cfg, fail, say, website
from .human_review_node import approved_version
from .seo_node import add_footer, has_footer

_CROSS_ERRORS = (RuntimeError, ValueError, httpx.HTTPError)


def publish_node(state: BlogState, config) -> dict:
    rv = state.get("review")
    if not rv or rv.action != "approve":  # belt and braces; graph already gates this
        return fail(state, config, "publish refused: no approve decision")
    d = state["draft"]
    if approved_version(rv) != d.version:  # approval was for a different draft: back to review
        say(config, f"⚠️ Approval does not match Draft v{d.version}; not publishing. Please reply to Draft v{d.version}.")
        return {"review": None, "status": "awaiting_review"}
    base, cands = get_settings().site_base_url, state.get("candidates") or []
    if not has_footer(d, state["repo"], cands, base):  # footer must be last at publish time
        d = add_footer(d, state["repo"], cands, base)
    if cfg(config).get("dry_run"):
        say(config, "🧪 Dry run: approved, but nothing published.")
        return {"status": "dry_run"}
    s, errors = get_settings(), list(state.get("errors", []))
    site, bid = website(config), state["site_draft_id"]
    try:
        url = site.publish_approved(bid, rv) or f"{s.site_base_url.rstrip('/')}/blog/{d.slug}"
    except (*_CROSS_ERRORS, ToolNotAllowed) as e:
        return fail(state, config, f"site publish failed: {type(e).__name__}: {e}", exc=e, stage="Site publish")
    res = PublishResult(site_id=bid, site_url=url)
    try:
        site.refresh_sitemap()
        res.sitemap_refreshed = True
    except (*_CROSS_ERRORS, ToolNotAllowed) as e:
        errors.append(f"sitemap refresh failed: {type(e).__name__}: {e}")
    try:
        res.devto_url = post_devto(d, url, api_key=s.devto_api_key or None, published=True)
    except _CROSS_ERRORS as e:
        errors.append(f"devto failed: {type(e).__name__}: {e}")
    try:
        res.hashnode_url = post_hashnode(
            d, url, token=s.hashnode_token or None, publication_id=s.hashnode_publication_id or None
        )
    except _CROSS_ERRORS as e:
        errors.append(f"hashnode failed: {type(e).__name__}: {e}")
    lines = [f"🎉 Published: {url}", f"Dev.to: {res.devto_url or 'skipped'}", f"Hashnode: {res.hashnode_url or 'skipped'}"]
    lines.append("Sitemap refreshed" if res.sitemap_refreshed else "Sitemap refresh failed")
    lines += [f"⚠️ {e.split(':')[0]} ({e.split(': ')[1] if ': ' in e else 'error'})" for e in errors[len(state.get("errors", [])):]]
    say(config, "\n".join(lines))
    return {"publish": res, "errors": errors, "status": "published"}
