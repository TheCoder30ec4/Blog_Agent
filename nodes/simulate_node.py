"""Audience simulation (MiroFish), once per run. Advice only: it never blocks a run, changes a text or approves anything.

Why advice only: in two live pairs a dull post scored 86 and 97, a good one 96 and 95, so the score can't rank posts.
"""

from __future__ import annotations

from agents.tools import mirofish
from contracts import BlogState, SimReport

from ._common import say, sid
from .social_node import LABEL, SOCIAL, material, nets


def sim_line(r: SimReport | None) -> str:
    if r is None or r.status == "off":
        return "MiroFish: not simulated"
    if r.status == "failed":
        return "MiroFish: not simulated (the service did not answer)"
    if r.engaged == 0:
        return "MiroFish: no reactions, score not usable"
    return f"MiroFish {r.score}/100 on the first draft ({r.engaged} of {r.agents} simulated people reacted; advice only, it rates most posts high)"


def _text(state: BlogState, n: str) -> str:
    if n == "blog":
        d = state["draft"]
        return f"{d.title}\n\n{d.markdown}"
    return next((p.text for p in state.get("social") or [] if p.network == n), "")


def simulate_node(state: BlogState, config) -> dict:
    """One simulation per run: LinkedIn, else X, else the blog's title and opening. Later versions are not tested again."""
    if state.get("sims"):
        return {"status": "simulated"}
    posts = {p.network: p for p in state.get("social") or []}
    skipped = state.get("skipped") or []
    n = next((n for n in (*SOCIAL, "blog") if n in nets(state) and n not in skipped and (n in posts or n == "blog")), None)
    if n is None:
        return {"status": "simulated"}
    say(config, f"🐟 Simulating the {LABEL[n]} audience…")
    rep = mirofish.simulate(_text(state, n), network=n, background=material(state)[:1500], run_id=sid(state))
    say(config, f"🐟 {LABEL[n]}: {sim_line(rep).removeprefix('MiroFish: ')}")
    version = posts[n].version if n in posts else state["draft"].version
    return {"sims": [rep], "sim_done": {n: version}, "status": "simulated"}
