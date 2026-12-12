"""Deterministic link fixes, SEO audit, LLM optimise only if checks still fail."""

from __future__ import annotations

import re

from agents.critic_agent import run_seo_optimize
from agents.tools.seo_tool import audit
from agents.utils.settings import get_settings
from contracts import BlogState, Draft, RepoCandidate

from ._common import llm_guard, say, sid

_GH_SEARCH = re.compile(r"https://github\.com/search\?[^\s)\]>]*")


def ensure_links(draft: Draft, repo: RepoCandidate, site_base: str) -> Draft:
    """Real repo link (replace GitHub-search fallback, else append) + >=1 internal link."""
    md = _GH_SEARCH.sub(repo.url, draft.markdown)
    base = site_base.rstrip("/")
    tail = []
    if repo.url not in md:
        tail.append(f"Source code: [{repo.full_name}]({repo.url})")
    if f"]({base}" not in md:
        tail.append(f"More posts: [{base.split('//')[-1]} blog]({base}/blog)")
    if tail:
        md = md.rstrip() + "\n\n" + "\n\n".join(tail) + "\n"
    return draft.model_copy(update={"markdown": md})


@llm_guard
def seo_node(state: BlogState, config) -> dict:
    say(config, "📈 SEO pass…")
    base, kw, repo, outline = get_settings().site_base_url, state["outline"].keyword, state["repo"], state["outline"]
    draft = ensure_links(state["draft"], repo, base)
    report = audit(draft, kw, site_base_url=base)
    if any(not c.passed for c in report.checks):
        failed = [c.name for c in report.checks if not c.passed]
        draft = ensure_links(run_seo_optimize(draft, report, outline, session_id=sid(state)), repo, base)
        report = audit(draft, kw, site_base_url=base)
        report.fixes_applied = [f"optimised: {n}" for n in failed]
    say(config, f"📈 SEO score {report.score}/100")
    return {"draft": draft, "seo": report, "status": "seo"}
