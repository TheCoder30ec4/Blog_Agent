"""LinkedIn and X posts for the run, and the owner's per-network review of the whole package.

Replies: approve | approve <network> | skip <network> | changes: ... | changes <network>: ... | stop. A reply is bound to the
package version the owner saw (the sum of every network's version), and an approval binds to one network's version.
"""

from __future__ import annotations

import logging
import re

from langgraph.types import interrupt

from agents.feedback import route_feedback
from agents.social_agent import write_social
from agents.tools.whatsapp_tool import parse_reply
from agents.utils.settings import get_settings
from agents.utils.store import get_store
from agents.variety import pick_style
from contracts import BlogState, FeedbackRoute, ReviewDecision, Source

from ._common import fact_sources, llm_guard, say, sid

log = logging.getLogger(__name__)
SOCIAL = ("linkedin", "x")
LABEL = {"blog": "Blog", "linkedin": "LinkedIn", "x": "X"}
HELP = "Reply: approve | approve blog|linkedin|x | skip <network> | changes: <what> | changes <network>: <what> | stop"
_NET = r"(blog|linkedin|x)"
_APPROVE_NET = re.compile(rf"^approve\s+{_NET}[\s.!]*$", re.I)
_SKIP_NET = re.compile(rf"^skip\s+{_NET}[\s.!]*$", re.I)
_CHANGES_NET = re.compile(rf"^(?:changes?:?\s*)?{_NET}\s*:\s*(.+)$", re.I | re.S)


def nets(state: BlogState) -> list[str]:
    return list(state.get("networks") or [])


def has_social(state: BlogState) -> bool:
    return any(n in SOCIAL for n in nets(state))


def social_only(state: BlogState) -> bool:
    return bool(nets(state)) and "blog" not in nets(state)


def versions(state: BlogState) -> dict[str, int]:
    """Current version of everything the owner may approve."""
    v = {p.network: p.version for p in state.get("social") or [] if p.network in nets(state)}
    if "blog" in nets(state) and state.get("draft"):
        v["blog"] = state["draft"].version
    return v


def blog_link(state: BlogState) -> str:
    d = state.get("draft")
    return f"{get_settings().site_base_url.rstrip('/')}/blog/{d.slug}" if d else ""


def run_link(state: BlogState) -> str:
    """Link at the end of a post: the blog (full run, shown now, live only after the blog is published) or the source."""
    if "blog" in nets(state):
        return blog_link(state)
    repo, src = state.get("repo"), state.get("source")
    return repo.url if repo else (src.url if src else "")


def material(state: BlogState) -> str:
    """What the posts may draw on."""
    d = state.get("draft")
    if d:
        return f"{d.title}\n{d.meta_description}\n\n{d.markdown}"
    parts = []
    if repo := state.get("repo"):
        parts.append(f"{repo.name}: {repo.description}")
    if rs := state.get("research"):
        parts.append(f"{rs.chosen.title}: {rs.chosen.concept}")
    if pf := state.get("pocketflow"):
        parts.append(pf.index_md[:5000])
    if web := state.get("web_research"):
        parts += [f"{p.title}\n{p.text[:2500]}" for p in web.pages[:4]]
    if (src := state.get("source")) and src.text:
        parts.append(src.text)
    return "\n\n".join(parts)


@llm_guard
def social_node(state: BlogState, config) -> dict:
    s = sid(state)
    style = state.get("style") or pick_style(get_store(), s)
    posts = {p.network: p for p in state.get("social") or []}
    redo, skipped = state.get("social_redo") or {}, state.get("skipped") or []
    link, src, text = run_link(state), fact_sources(state, config), material(state)
    for n in (n for n in nets(state) if n in SOCIAL and n not in skipped):
        old = posts.get(n)
        if old and n not in redo:
            if old.link != link and (old.link in old.text or not old.link):  # the blog moved: only the link changes
                body = old.text.replace(old.link, link) if old.link else f"{old.text}\n\n{link}"
                posts[n] = old.model_copy(update={"text": body, "link": link, "version": old.version + 1})
            continue
        say(config, f"📣 Writing the {LABEL[n]} post{' (changed as you asked)' if old else ''}…")
        posts[n] = write_social(text, n, link=link, style=style, sources=src, feedback=redo.get(n), session_id=s, previous=old)
    return {"social": [posts[n] for n in nets(state) if n in posts], "social_redo": {}, "style": style, "status": "social"}


def parse_package(text: str) -> tuple[str, str, str]:
    """(action, network, text). action: approve | approve_net | skip_net | changes | changes_net | stop | unknown."""
    t = " ".join((text or "").split())
    if m := _APPROVE_NET.match(t):
        return "approve_net", m.group(1).lower(), ""
    if m := _SKIP_NET.match(t):
        return "skip_net", m.group(1).lower(), ""
    r = parse_reply(t)
    if r.action == "changes":
        body = r.text
        if m := _CHANGES_NET.match(body):
            return "changes_net", m.group(1).lower(), m.group(2).strip()
        return "changes", "", body
    if r.action in ("approve", "stop"):
        return r.action, "", ""
    return "unknown", "", ""


def pending(state: BlogState) -> list[str]:
    v, ap, sk = versions(state), state.get("approvals") or {}, state.get("skipped") or []
    return [n for n in nets(state) if n not in sk and ap.get(n) != v.get(n)]


def _mark(state: BlogState, net: str, status: str) -> None:
    """Keep the stored post in step with the owner's decision (the dashboard and the publish gate read it)."""
    try:
        store, rid = get_store(), sid(state)
        old = store.get_post(rid, net)
        if old:
            store.save_post(rid, net, version=old["version"], text=old["text"], status=status, title=old["title"],
                            image=old["image"], url=old["url"], preview_url=old["preview_url"], sim=old["sim"])
    except Exception as e:  # noqa: BLE001
        log.warning("post status not saved: %s", type(e).__name__)


def package_review_node(state: BlogState, config) -> dict:
    cur = versions(state)
    ver = sum(cur.values())
    v = interrupt({"kind": "review", "draft_version": ver, "site_draft_id": state.get("site_draft_id", ""),
                   "preview_url": state.get("preview_url", "")})
    text, seen = (str(v.get("text", "")), v.get("draft_version")) if isinstance(v, dict) else (str(v), None)
    keep = {"review": None, "status": "awaiting_review"}
    if seen is not None and seen != ver:
        say(config, "Ignored a reply meant for an older version; please answer the latest messages.")
        return keep
    action, net, body = parse_package(text)
    ap, sk, todo = dict(state.get("approvals") or {}), list(state.get("skipped") or []), pending(state)
    if action == "stop":
        say(config, "🛑 Stopped. Nothing published.")
        return {"review": ReviewDecision(action="stop"), "status": "stopped"}
    if action in ("approve_net", "skip_net", "changes_net") and net not in nets(state):
        say(config, f"This run has no {LABEL[net]} post. {HELP}")
        return keep
    if action == "approve":
        for n in todo:
            ap[n] = cur[n]
            _mark(state, n, "approved")
    elif action == "approve_net":
        if net not in todo:
            say(config, f"{LABEL[net]} is already {'skipped' if net in sk else 'approved'}.")
            return keep
        ap[net] = cur[net]
        _mark(state, net, "approved")
    elif action == "skip_net":
        sk.append(net)
        ap.pop(net, None)
        _mark(state, net, "skipped")
    elif action in ("changes", "changes_net"):
        return _changes(state, config, action, net, body, ap, list(sk))
    else:
        say(config, f"I did not understand that, and nothing was approved. {HELP}")
        return keep
    out = {"approvals": ap, "skipped": sk}
    left = pending({**state, **out})
    if left:
        say(config, f"Waiting for: {', '.join(LABEL[n] for n in left)}. {HELP}")
        return {**keep, **out}
    if not [n for n in nets(state) if n not in sk]:
        say(config, "🛑 Everything skipped. Nothing published.")
        return {**out, "review": ReviewDecision(action="stop"), "status": "stopped"}
    d = state.get("draft")
    say(config, "✅ Approved, publishing…")
    return {**out, "review": ReviewDecision(action="approve", feedback=f"approved draft v{d.version}" if d else "approved"),
            "status": "reviewed"}


def _changes(state: BlogState, config, action: str, net: str, body: str, ap: dict, sk: list) -> dict:
    out: dict = {"approvals": ap, "skipped": sk}
    targets = [net] if action == "changes_net" else (["blog"] if "blog" in nets(state) else [n for n in nets(state) if n in SOCIAL])
    redo = {n: body for n in targets if n in SOCIAL}
    for n in targets:
        ap.pop(n, None)  # any change voids that network's approval
        if n in sk:  # asking for a change brings a skipped network back into review
            out["skipped"] = [x for x in sk if x != n]
            out["shown"] = {k: v for k, v in (state.get("shown") or {}).items() if k != n}
    if redo:
        say(config, f"🔁 Rewriting the {', '.join(LABEL[n] for n in redo)} post…")
        out["social_redo"] = redo
    if "blog" in targets:
        route = route_feedback(body, session_id=sid(state))
        say(config, {"media": "🔁 Changing only the pictures…", "topic": "🔁 New direction, planning again…"}.get(
            route.target, "🔁 Revising the blog with your feedback…"))
        out |= {"feedback_route": route, "shown": {k: x for k, x in (state.get("shown") or {}).items() if k != "blog"}}
        if route.target == "topic":  # new direction: the posts are about the old subject
            redo = {n: f"The post now has a new direction: {body}" for n in nets(state) if n in SOCIAL}
            out["social_redo"] = redo
            for n in redo:
                ap.pop(n, None)
        if route.target == "topic" and state.get("source") and state["source"].kind == "topic":
            out["source"] = Source(kind="topic", text=route.topic or body[:300])
            out["web_research"] = None
    else:
        out["feedback_route"] = FeedbackRoute(target="text")
    return {**out, "review": ReviewDecision(action="changes", feedback=body), "status": "reviewed"}


def after_package(state: BlogState) -> str:
    rv = state.get("review")
    if rv is None:
        return "human_review"
    if rv.action == "approve":
        return "publish"
    if rv.action == "stop":
        return "end"
    if state.get("social_redo"):
        return "social"
    from .human_review_node import blog_after_review

    return blog_after_review(state)
