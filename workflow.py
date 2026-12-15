"""LangGraph pipeline (non-linear).

intake -> (repo) select_repo -> pocketflow -> research -+
       -> (topic) web_research -------------------------+-> planning -> writing -> critic -> reflect
reflect -> research | planning | writing (max 3 rounds) | accept -> fact_check -> media -> seo -> review -> publish.
seo without images -> media once. Owner changes are routed by what they ask for: pictures only -> media -> seo (the
text is not touched), new subject -> (web_research ->) planning, wording -> writing, both -> writing then fresh media. redo_media (published post) enters at media and ends in an in-place update.

interrupt() points: choose_repo (no repo hint) and human_review. State is checkpointed (SQLite), so a run
survives restarts: `resume_pipeline(thread_id, reply)` continues where it paused.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents.tools.whatsapp_tool import Reply, parse_reply
from agents.utils.store import get_store
from agents.variety import backfill
from nodes._common import FlowState, runs_dir
from nodes.critic_node import critic_node
from nodes.fact_check_node import fact_check_node
from nodes.human_review_node import after_review, human_review_node, review_prepare_node, review_save_node
from nodes.intake_node import after_intake, classify, intake_node
from nodes.media_node import media_node, strip_disallowed_images
from nodes.planning_node import planning_node
from nodes.pocketflow_node import pocketflow_node
from nodes.publish_node import publish_node
from nodes.reflect_node import after_reflect, reflect_node
from nodes.research_node import research_node
from nodes.select_repo_node import choose_repo_node, select_repo_node
from nodes.seo_node import after_seo, seo_node
from nodes.simulate_node import simulate_node
from nodes.social_node import has_social, social_node, social_only
from nodes.web_research_node import web_research_node
from nodes.writing_node import writing_node

REVIEW_WAIT_S = 24 * 3600  # then the run pauses (checkpointed); `resume` continues it

_NODES = {
    "intake": intake_node, "select_repo": select_repo_node, "choose_repo": choose_repo_node,
    "pocketflow": pocketflow_node, "research": research_node, "web_research": web_research_node,
    "planning": planning_node, "writing": writing_node, "critic": critic_node, "reflect": reflect_node,
    "fact_check": fact_check_node, "media": media_node, "seo": seo_node, "review_save": review_save_node, "review_prepare": review_prepare_node,
    "human_review": human_review_node, "publish": publish_node, "social": social_node, "simulate": simulate_node,
}
# unconditional-unless-failed edges
_NEXT = {
    "choose_repo": "pocketflow", "pocketflow": "research",
    "social": "simulate", "simulate": "review_save", "planning": "writing", "writing": "critic", "critic": "reflect", "fact_check": "media", "media": "seo",
    "review_save": "review_prepare", "review_prepare": "human_review",
}


def _failed(state: FlowState) -> bool:
    return state.get("status") == "failed"


def _after_seo(s: FlowState) -> str:
    nxt = after_seo(s)
    return "social" if nxt == "review_save" and has_social(s) and not s.get("redo_media") and not s.get("social") else nxt


def build_graph(checkpointer=None):
    g = StateGraph(FlowState)
    for name, fn in _NODES.items():
        g.add_node(name, fn, input_schema=FlowState)  # nodes are typed BlogState: keep the flow flags
    g.add_conditional_edges(START, lambda s: "media" if s.get("redo_media") else "intake", ["media", "intake"])
    g.add_conditional_edges("intake", lambda s: END if _failed(s) else after_intake(s), ["web_research", "select_repo", END])
    g.add_conditional_edges(
        "select_repo", lambda s: END if _failed(s) else ("pocketflow" if s.get("repo") else "choose_repo"),
        ["pocketflow", "choose_repo", END],
    )
    for a, b in _NEXT.items():
        g.add_conditional_edges(a, lambda s, b=b: END if _failed(s) else b, [b, END])
    for a in ("research", "web_research"):  # `post`: no blog, straight to the posts
        g.add_conditional_edges(a, lambda s: END if _failed(s) else ("social" if social_only(s) else "planning"),
                                ["social", "planning", END])
    g.add_conditional_edges(
        "reflect", lambda s: END if _failed(s) else after_reflect(s),
        ["research", "web_research", "planning", "writing", "fact_check", END],
    )
    g.add_conditional_edges("seo", lambda s: END if _failed(s) else _after_seo(s), ["media", "review_save", "social", END])
    g.add_conditional_edges(
        "human_review", lambda s: END if _failed(s) else {"end": END}.get(after_review(s), after_review(s)),
        ["publish", "writing", "media", "planning", "web_research", "social", "human_review", END],
    )
    g.add_conditional_edges("publish", lambda s: "human_review" if s.get("status") == "awaiting_review" else END,
                            ["human_review", END])
    if checkpointer is not None:  # first start on an old install: learn which pictures earlier posts used
        backfill(get_store(), checkpointer)
    return g.compile(checkpointer=checkpointer)


def sqlite_saver(dir_: Path | None = None) -> SqliteSaver:
    d = Path(dir_ or runs_dir(None))
    d.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(d / "checkpoints.sqlite"), check_same_thread=False))


def new_thread_id() -> str:
    return time.strftime("blog-%Y%m%d-%H%M%S")


def _config(thread_id: str, inj: dict[str, Any]) -> dict:
    return {"configurable": {"thread_id": thread_id, **inj}, "recursion_limit": 60}


def _pending(result: dict) -> dict | None:
    ints = result.get("__interrupt__")
    return ints[0].value if ints else None


def run_pipeline(
    thread_id: str | None = None, repo_hint: str | None = None, *, topic: str | None = None, graph=None,
    networks: list[str] | None = None, **inj
) -> dict:
    """Start a run; returns at the first interrupt (result has "__interrupt__") or at END.

    topic: a GitHub repo URL (repo path), any other URL or free text (topic path).

    inj: channel, website, runs_dir, owner, dry_run, repo_timeout_s, github_owner.
    """
    graph = graph or build_graph(sqlite_saver())
    tid = thread_id or new_thread_id()
    init: FlowState = {"thread_id": tid, "errors": [], "critic_rounds": 0, "reflection_rounds": 0}
    if networks:
        init["networks"] = list(networks)
    if repo_hint:
        init["repo_hint"] = repo_hint
    elif src := classify(topic):
        init["source"] = src
        if src.kind == "repo":
            init["repo_hint"] = src.url
    return graph.invoke(init, _config(tid, inj))


def redo_media(thread_id: str, *, graph=None, **inj) -> dict:
    """Rebuild media for a published thread; stops at human_review. Nothing is updated before approve."""
    graph = graph or build_graph(sqlite_saver())
    cfg = _config(thread_id, inj)
    st = graph.get_state(cfg).values
    if not (st.get("publish") and st.get("draft") and st.get("site_draft_id")):
        raise ValueError(f"thread {thread_id} has no published post to redo")
    d = st["draft"]
    return graph.invoke(
        {"redo_media": True, "media": None, "media_retried": False, "review": None, "status": "redo_media",
         "draft": d.model_copy(update={"markdown": strip_disallowed_images(d.markdown)})},
        cfg,
    )


def _pending_payload(graph, cfg) -> dict | None:
    for t in graph.get_state(cfg).tasks:
        if t.interrupts:
            return t.interrupts[0].value
    return None


def resume_pipeline(thread_id: str, reply_text: str, *, graph=None, **inj) -> dict:
    """Apply a reply to the pending interrupt. An "approve" only applies at human_review."""
    graph = graph or build_graph(sqlite_saver())
    cfg = _config(thread_id, inj)
    payload = _pending_payload(graph, cfg) or {}
    value: Any = reply_text
    if payload.get("kind") == "review":  # bind the reply to the draft the owner was shown
        value = {"text": reply_text, "draft_version": payload.get("draft_version")}
    elif parse_reply(reply_text).action == "approve":
        if ch := inj.get("channel"):
            ch.send_text("Nothing to approve yet. Please reply 1, 2 or 3." if payload else "Nothing to approve.")
        snap = graph.get_state(cfg)
        pend = [i for t in snap.tasks for i in t.interrupts]
        return {**snap.values, **({"__interrupt__": pend} if pend else {})}
    return graph.invoke(Command(resume=value), cfg)


def _reply_text(r: Reply) -> str:
    return {"changes": f"changes: {r.text}", "choose": str(r.choice)}.get(r.action, r.text)


def drive(graph, thread_id: str, result: dict, *, channel, **inj) -> dict:
    """Block on the owner's replies and resume until END (or a review wait times out)."""
    cfg = _config(thread_id, {"channel": channel, **inj})
    while payload := _pending(result):
        repo = payload.get("kind") == "repo"
        ver = payload.get("draft_version")
        if n := drain(channel):
            ask = "reply 1, 2 or 3" if repo else f"reply to Draft v{ver}: approve / changes: … / stop"
            channel.send_text(f"Ignored {n} earlier message(s) — please {ask}")
        while True:
            reply = channel.wait_for_reply(payload.get("timeout_s") if repo else REVIEW_WAIT_S)
            if reply is None:
                if not repo:
                    channel.send_text(f"⏸️ No reply. Paused; continue with: resume {thread_id} <reply>")
                    return result
                text = "1"  # repo choice timed out -> top candidate
            elif reply.action == "status":
                channel.send_text(f"Status: {graph.get_state(cfg).values.get('status', 'unknown')}")
                continue
            elif repo and reply.action != "choose":
                channel.send_text("Please reply 1, 2 or 3 to pick a repo.")  # never carry e.g. "approve" forward
                continue
            else:
                text = _reply_text(reply)
            break
        value: Any = text if repo else {"text": text, "draft_version": ver}
        result = graph.invoke(Command(resume=value), cfg)
    return result


def drain(channel, limit: int = 1000) -> int:
    """Discard replies already queued (they answer an earlier question). Returns how many."""
    n = 0
    while n < limit and channel.wait_for_reply(0) is not None:
        n += 1
    return n
