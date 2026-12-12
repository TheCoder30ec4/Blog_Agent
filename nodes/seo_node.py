"""Deterministic link fixes, SEO audit, LLM optimise only if checks still fail."""

from __future__ import annotations

import re

from agents.critic_agent import run_seo_optimize
from agents.tools.seo_tool import audit
from agents.utils.settings import get_settings
from contracts import BlogState, Draft, RepoCandidate

from ._common import llm_guard, say, sid

_GH_SEARCH = re.compile(r"https://github\.com/search\?[^\s)\]>]*")


def ensure_links(draft: Draft, repo: RepoCandidate, site_base: str = "") -> Draft:
    """Replace a GitHub-search fallback link with the real repo URL (footer adds the rest)."""
    return draft.model_copy(update={"markdown": _GH_SEARCH.sub(repo.url, draft.markdown)})


FOOTER_HEAD = "## Links & Resources"
_FOOTER = re.compile(r"(?:\n-{3,}[ \t]*\n+)?^" + re.escape(FOOTER_HEAD) + r"[ \t]*$.*\Z", re.M | re.S)


def _esc(t: str) -> str:
    return t.replace("[", r"\[").replace("]", r"\]").replace("(", r"\(").replace(")", r"\)")


def add_footer(draft: Draft, repo: RepoCandidate, candidates: list[RepoCandidate], site_base: str, owner: str = "") -> Draft:
    """Rebuild the final '## Links & Resources' section (idempotent: any old one is stripped)."""
    owner = owner or repo.full_name.split("/")[0]
    base = site_base.rstrip("/")
    host = base.split("//")[-1]
    issues = (
        f"[good first issues]({repo.url}/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)"
        if repo.good_first_issues > 0
        else f"[open issues]({repo.url}/issues)"
    )
    rows = [
        f"- ⭐ Source code: [{_esc(repo.full_name)}]({repo.url})",
        f"- 🐛 Contribute: {issues}",
    ]
    if repo.has_contributing:
        rows.append(f"- 📘 Contributing guide: [CONTRIBUTING.md]({repo.url}/blob/HEAD/CONTRIBUTING.md)")
    rows.append(f"- 👤 GitHub: [@{_esc(owner)}](https://github.com/{owner})")
    rel = [c for c in candidates if c.url != repo.url and c.full_name != repo.full_name][:3]
    if rel:
        rows.append("- 🔗 Related projects: " + ", ".join(f"[{_esc(c.name)}]({c.url})" for c in rel))
    rows.append(f"- 🌐 Website: [{host}]({base}) · More posts: [{host}/blog]({base}/blog)")
    body = _FOOTER.sub("", draft.markdown).rstrip()
    md = f"{body}\n\n---\n{FOOTER_HEAD}\n" + "\n".join(rows) + "\n"
    return draft.model_copy(update={"markdown": md})


def has_footer(draft: Draft, repo: RepoCandidate, candidates: list[RepoCandidate], site_base: str) -> bool:
    return draft.markdown == add_footer(draft, repo, candidates, site_base).markdown


@llm_guard
def seo_node(state: BlogState, config) -> dict:
    say(config, "📈 SEO pass…")
    base, kw, repo, outline = get_settings().site_base_url, state["outline"].keyword, state["repo"], state["outline"]
    cands = state.get("candidates") or []
    fin = lambda d: add_footer(ensure_links(d, repo, base), repo, cands, base)  # noqa: E731 footer always last
    draft = fin(state["draft"])
    report = audit(draft, kw, site_base_url=base)
    if any(not c.passed for c in report.checks):
        failed = [c.name for c in report.checks if not c.passed]
        draft = fin(run_seo_optimize(draft, report, outline, session_id=sid(state)))
        report = audit(draft, kw, site_base_url=base)
        report.fixes_applied = [f"optimised: {n}" for n in failed]
    say(config, f"📈 SEO score {report.score}/100")
    return {"draft": draft, "seo": report, "status": "seo"}
