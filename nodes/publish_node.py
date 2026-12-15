"""Publish: only reachable after an approve decision (checked again here and in WebsiteClient)."""

from __future__ import annotations

import httpx

from agents.tools.crosspost_tool import post_devto, post_hashnode, update_devto
from agents.tools.website_mcp import ToolNotAllowed
from agents.utils.settings import get_settings
from agents.tools.social_tool import publish_social
from agents.utils.store import get_store
from contracts import BlogState, PublishResult, SocialResult

from ._common import cfg, fail, say, sid, website
from .human_review_node import approved_version
from .social_node import LABEL
from .seo_node import add_footer, has_footer, topic_sources

_CROSS_ERRORS = (RuntimeError, ValueError, httpx.HTTPError)


def publish_node(state: BlogState, config) -> dict:
    if not state.get("networks") or state.get("redo_media"):
        return publish_blog(state, config)
    return publish_package(state, config)


def publish_package(state: BlogState, config) -> dict:
    """Blog first (the posts link to it), then each approved network. A failed network never undoes the others."""
    nets_, sk, ap = state.get("networks") or [], state.get("skipped") or [], state.get("approvals") or {}
    out: dict = {}
    lines: list[str] = []
    blog_ok, live_url = True, ""
    if "blog" in nets_ and "blog" not in sk:
        if ap.get("blog") != state["draft"].version:  # only the exact approved draft goes out
            say(config, "⚠️ The blog approval does not match the current draft; nothing published.")
            return {"status": "awaiting_review", "review": None}
        if state.get("publish"):  # resumed after the blog went out
            out["publish"] = state["publish"]
        else:
            out = publish_blog(state, config)
            if out.get("status") == "dry_run":
                return out
        res = out.get("publish")
        blog_ok = bool(res)
        live_url = res.site_url.rstrip("/") if res else ""
        lines.append(f"Blog: {res.site_url}" if res else "Blog: failed, see the message above")
        expected = f"{get_settings().site_base_url.rstrip('/')}/blog/{state['draft'].slug}"
        if res and res.site_url.rstrip("/") != expected:
            blog_ok = False
            lines.append("The blog URL differs from the link written into the posts, so they were not posted. Ask me to rewrite them.")
    elif cfg(config).get("dry_run"):
        say(config, "🧪 Dry run: approved, but nothing published.")
        return {"status": "dry_run"}
    if "blog" in nets_ and "blog" in sk:
        blog_ok = False
        lines.append("Blog: skipped, so the posts that link to it were not posted. Reply 'changes linkedin: ...' or 'changes x: ...' "
                     "to bring a post back, or approve the blog first.")
    results = list(state.get("social_results") or [])
    done = {r.network for r in results if r.status in ("posted", "unconfirmed")}
    store = get_store()
    for p in state.get("social") or []:
        if p.network in sk or p.network in done or p.network not in nets_:
            continue
        if "blog" in nets_ and (not blog_ok or p.link.rstrip("/") != live_url):
            why = "the blog is not live" if not blog_ok else "its link is not the published blog URL"
            results.append(SocialResult(network=p.network, status="failed", note=f"{why}, no dead link posted; ask me to rewrite it"))
        else:
            say(config, f"📤 Posting to {LABEL[p.network]}…")
            results.append(publish_social(p, approved_version=ap.get(p.network), run_id=sid(state), store=store))
    for r in results:
        what = {"posted": f"posted {r.url}".strip(), "unconfirmed": f"NOT CONFIRMED, please look at your profile. Only if it is not there: 'retry {r.network} anyway'",
                "failed": f"not posted ({r.note})"}.get(r.status, r.status)
        lines.append(f"{LABEL[r.network]}: {what}")
    say(config, "🎉 Done.\n" + "\n".join(lines) + ("\nSay 'retry x' or 'retry linkedin' to try a failed one again." if any(r.status == "failed" for r in results) else ""))
    status = "failed" if not blog_ok else "published"
    return {**out, "social_results": results, "status": status}


def publish_blog(state: BlogState, config) -> dict:
    rv = state.get("review")
    if not rv or rv.action != "approve":  # belt and braces; graph already gates this
        return fail(state, config, "publish refused: no approve decision")
    d = state["draft"]
    if approved_version(rv) != d.version:  # approval was for a different draft: back to review
        say(config, f"⚠️ Approval does not match Draft v{d.version}; not publishing. Please reply to Draft v{d.version}.")
        return {"review": None, "status": "awaiting_review"}
    base, cands = get_settings().site_base_url, state.get("candidates") or []
    repo, src = state.get("repo"), topic_sources(state)
    if not has_footer(d, repo, cands, base, src):  # footer must be last at publish time
        d = add_footer(d, repo, cands, base, sources=src)
    if cfg(config).get("dry_run"):
        say(config, "🧪 Dry run: approved, but nothing published.")
        return {"status": "dry_run"}
    s, errors = get_settings(), list(state.get("errors", []))
    site, bid = website(config), state["site_draft_id"]
    if state.get("redo_media"):
        return _redo_update(state, config, d, site, bid, s, errors)
    try:
        if site.get_blog(bid).get("published") is not False:  # unknown counts as live; e.g. resumed after a crash: never publish or cross-post twice
            return fail(state, config, "This blog is already live; nothing was changed or posted again.", stage="Site publish")
        site.update_blog_draft(bid, d, state["seo"])  # exactly the approved text, whatever wrote to the draft since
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


def _redo_update(state: BlogState, config, d, site, bid: str, s, errors: list[str]) -> dict:
    """Approved media rebuild of an already-published post: update in place (update_blog keeps it published)."""
    res = state["publish"]
    try:
        site.update_blog_draft(bid, d, state["seo"])
    except (*_CROSS_ERRORS, ToolNotAllowed) as e:
        return fail(state, config, f"site update failed: {type(e).__name__}: {e}", exc=e, stage="Site update")
    lines = [f"🖼️ Updated: {res.site_url}"]
    if res.devto_url:
        try:
            update_devto(res.devto_url, d, res.site_url, s.devto_api_key or None)
            lines.append(f"Dev.to updated: {res.devto_url}")
        except _CROSS_ERRORS as e:
            errors.append(f"devto update failed: {type(e).__name__}: {e}")
            lines.append("⚠️ Dev.to update failed")
    say(config, "\n".join(lines))
    return {"draft": d, "errors": errors, "redo_media": False, "status": "published"}
