"""Deterministic link fixes, SEO audit, LLM optimise only if checks still fail."""

from __future__ import annotations

import re

from agents.critic_agent import run_seo_optimize
from agents.fact_check import recheck
from agents.tools.seo_tool import audit
from agents.utils.settings import get_settings
from contracts import BlogState, Draft, RepoCandidate, WebResearch

from ._common import fact_sources, llm_guard, say, sid

_GH_SEARCH = re.compile(r"https://github\.com/search\?[^\s)\]>]*")


def ensure_links(draft: Draft, repo: RepoCandidate | None, site_base: str = "", sources: tuple[str, ...] = ()) -> Draft:
    """Replace a GitHub-search fallback link with the real repo URL, or first source on the topic path."""
    url = repo.url if repo else (sources[0] if sources else "")
    return draft.model_copy(update={"markdown": _GH_SEARCH.sub(url, draft.markdown)}) if url else draft


def topic_sources(state: BlogState) -> tuple[str, ...]:
    web: WebResearch | None = state.get("web_research")
    return tuple(p.url for p in web.pages[:5]) if web else ()


FOOTER_HEAD = "## Links & Resources"
_FOOTER = re.compile(r"(?:\n-{3,}[ \t]*\n+)?^" + re.escape(FOOTER_HEAD) + r"[ \t]*$.*\Z", re.M | re.S)


def _esc(t: str) -> str:
    return t.replace("[", r"\[").replace("]", r"\]").replace("(", r"\(").replace(")", r"\)")


def add_footer(
    draft: Draft, repo: RepoCandidate | None, candidates: list[RepoCandidate], site_base: str, owner: str = "",
    sources: tuple[str, ...] = (),
) -> Draft:
    """Rebuild the final '## Links & Resources' section (idempotent: any old one is stripped).

    repo=None is the topic path: source links + website only."""
    base = site_base.rstrip("/")
    host = base.split("//")[-1]
    if repo is None:
        rows = [f"- 📚 Source: [{_esc(u.split('//')[-1][:60])}]({u})" for u in sources]
        rows.append(f"- 🌐 Website: [{host}]({base}) · More posts: [{host}/blog]({base}/blog)")
        body = _FOOTER.sub("", draft.markdown).rstrip()
        return draft.model_copy(update={"markdown": f"{body}\n\n---\n{FOOTER_HEAD}\n" + "\n".join(rows) + "\n"})
    owner = owner or repo.full_name.split("/")[0]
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


def has_footer(draft: Draft, repo: RepoCandidate | None, candidates: list[RepoCandidate], site_base: str,
               sources: tuple[str, ...] = ()) -> bool:
    return draft.markdown == add_footer(draft, repo, candidates, site_base, sources=sources).markdown


@llm_guard
def seo_node(state: BlogState, config) -> dict:
    say(config, "📈 SEO pass…")
    base, outline = get_settings().site_base_url, state["outline"]
    kw, repo, src = outline.keyword, state.get("repo"), topic_sources(state)
    cands = state.get("candidates") or []
    fin = lambda d: add_footer(ensure_links(d, repo, base, src), repo, cands, base, sources=src)  # noqa: E731 footer last
    draft = fin(state["draft"])
    report = audit(draft, kw, site_base_url=base)
    swapped = state.get("status") == "media_swap"  # pictures changed on their own: the prose stays as it is
    if any(c.name == "has_images" and not c.passed for c in report.checks) and not state.get("media_retried") and not swapped:
        say(config, "🖼️ No images yet, retrying media once…")
        return {"media_retried": True, "media": None, "media_attempt": state.get("media_attempt", 0) + 1,
                "status": "seo_retry_media"}  # draft untouched: no footer yet
    # no picture beats a wrong one: a missing image is never something the text model should "fix"
    failed = [c.name for c in report.checks if not c.passed and c.name != "has_images"]
    if failed and not swapped:
        better = run_seo_optimize(draft, report, outline, session_id=sid(state))
        if better != draft and not state.get("redo_media"):  # new title, summary, headings or opening: check those too
            better = recheck(draft, better, fact_sources(state, config), session_id=sid(state))
        draft = fin(better)
        report = audit(draft, kw, site_base_url=base)
        report.fixes_applied = [f"optimised: {n}" for n in failed]
    say(config, f"📈 SEO score {report.score}/100")
    return {"draft": draft, "seo": report, "status": "seo"}


def after_seo(state: BlogState) -> str:
    return "media" if state.get("status") == "seo_retry_media" else "review_save"
