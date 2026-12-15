"""Pick the blog's source repo: rank an owner's public repos by quality + contribution-friendliness.

Read-only GitHub REST v3 calls via httpx. Token optional (higher rate limit when set).
"""

from __future__ import annotations

import logging
import math
import re
from datetime import UTC, datetime, timedelta

import httpx

from contracts import RepoCandidate

API = "https://api.github.com"
PER_PAGE = 100
MAX_PAGES = 5
# ponycave: deep-inspect only top N by cheap score — caps API calls (search API is 30/min).
DEEP_LIMIT = 10
_OWNER_RE = re.compile(r"^[A-Za-z0-9-]{1,39}$")
_transport: httpx.BaseTransport | None = None  # tests only (httpx.MockTransport)

log = logging.getLogger(__name__)


def _client(token: str | None) -> httpx.Client:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=API, headers=headers, timeout=20, transport=_transport)


def _list_repos(c: httpx.Client, owner: str) -> list[dict]:
    out: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        r = c.get(f"/users/{owner}/repos", params={"type": "owner", "sort": "pushed", "per_page": PER_PAGE, "page": page})
        r.raise_for_status()  # listing failure is fatal: caller must know
        batch = r.json()
        out.extend(batch)
        if len(batch) < PER_PAGE:
            break
    return out


def _candidate(d: dict) -> RepoCandidate:
    return RepoCandidate(
        name=d["name"],
        full_name=d["full_name"],
        url=d["html_url"],
        description=d.get("description") or "",
        stars=d.get("stargazers_count") or 0,
        forks=d.get("forks_count") or 0,
        pushed_at=d.get("pushed_at") or "",
        language=d.get("language") or "",
        open_issues=d.get("open_issues_count") or 0,
        has_license=d.get("license") is not None,
    )


def _count_issues(c: httpx.Client, full_name: str, label: str) -> int:
    r = c.get("/search/issues", params={"q": f'repo:{full_name} is:issue is:open label:"{label}"', "per_page": 1})
    return int(r.json().get("total_count", 0)) if r.status_code == 200 else 0


def _deep(c: httpx.Client, cand: RepoCandidate) -> None:
    """Extra per-repo facts. Each call fails soft: field stays at default."""
    try:
        r = c.get(f"/repos/{cand.full_name}/community/profile")
        if r.status_code == 200:
            files = r.json().get("files") or {}
            cand.has_contributing = bool(files.get("contributing"))
            cand.has_license = cand.has_license or bool(files.get("license"))
        r = c.get(f"/repos/{cand.full_name}/readme")
        if r.status_code == 200:
            cand.readme_chars = int(r.json().get("size") or 0)
        cand.good_first_issues = _count_issues(c, cand.full_name, "good first issue")
        cand.help_wanted_issues = _count_issues(c, cand.full_name, "help wanted")
    except httpx.HTTPError as e:  # no URL/token in log: type only
        log.warning("deep inspect of %s failed: %s", cand.full_name, type(e).__name__)


def _days_since(iso: str, now: datetime) -> float | None:
    if not iso:
        return None
    return (now - datetime.fromisoformat(iso.replace("Z", "+00:00"))).total_seconds() / 86400


def _score(c: RepoCandidate, now: datetime) -> float:
    days = _days_since(c.pushed_at, now)
    quality = (
        3 * math.log10(c.stars + 1)
        + 1.5 * math.log10(c.forks + 1)
        + min(c.readme_chars / 2000, 3)
        + (1 if c.description else 0)
        + (0.5 if c.language else 0)
    )
    if days is not None:
        quality += 3 if days <= 30 else 2 if days <= 180 else 1 if days <= 365 else 0
    friendly = (
        min(c.open_issues, 20) * 0.2
        + min(c.good_first_issues, 5)
        + 0.5 * min(c.help_wanted_issues, 5)
        + (2 if c.has_contributing else 0)
        + (1.5 if c.has_license else 0)
        + (1.5 if days is not None and days <= 90 else 0)
    )
    return round(quality + friendly, 3)


def _reasons(c: RepoCandidate, now: datetime) -> list[str]:
    days = _days_since(c.pushed_at, now)
    out = []
    if c.stars:
        out.append(f"{c.stars}★")
    if c.has_contributing:
        out.append("CONTRIBUTING.md")
    if c.has_license:
        out.append("LICENSE")
    if c.good_first_issues:
        out.append(f"{c.good_first_issues} good-first-issues")
    if c.help_wanted_issues:
        out.append(f"{c.help_wanted_issues} help-wanted")
    if c.open_issues:
        out.append(f"{c.open_issues} open issues")
    if days is not None and days <= 90:
        out.append(f"pushed {int(days)}d ago")
    return out


def rank_repos(
    owner: str,
    token: str | None,
    exclude_names: set[str] | frozenset[str] = frozenset(),
    top_n: int = 3,
) -> list[RepoCandidate]:
    """Top N repos of `owner`, best first. Skips forks, archived, profile repo, and excluded names.

    Raises httpx.HTTPStatusError if the owner listing fails. Per-repo failures degrade to defaults.
    """
    if not _OWNER_RE.fullmatch(owner):
        raise ValueError(f"invalid GitHub owner: {owner!r}")
    excluded = {n.lower() for n in exclude_names}
    now = datetime.now(UTC)
    with _client(token) as c:
        cands = []
        for d in _list_repos(c, owner):
            name = d["name"].lower()
            if d.get("fork") or d.get("archived") or name == owner.lower():
                continue
            if name in excluded or d["full_name"].lower() in excluded:
                continue
            cands.append(_candidate(d))
        # pre-rank on cheap fields (deep fields still 0), then deep-inspect the top few only
        cands.sort(key=lambda x: (-_score(x, now), x.full_name))
        top = cands[:DEEP_LIMIT]
        for cand in top:
            _deep(c, cand)
            cand.score = _score(cand, now)
            cand.reasons = _reasons(cand, now)
    top.sort(key=lambda x: (-x.score, x.full_name))
    return top[:top_n]


def recent_public_repos(owner: str, token: str | None, days: int = 7, limit: int = 3) -> list[RepoCandidate]:
    """The owner's PUBLIC, non-fork repos with commits in the last `days` days, newest first. Private ones are never used.

    Raises httpx.HTTPStatusError if the owner listing fails.
    """
    if not _OWNER_RE.fullmatch(owner):
        raise ValueError(f"invalid GitHub owner: {owner!r}")
    now = datetime.now(UTC)
    since = (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: list[RepoCandidate] = []
    with _client(token) as c:
        for d in _list_repos(c, owner):
            if d.get("private") is not False or d.get("fork") or d.get("archived") or d["name"].lower() == owner.lower():
                continue  # `private` must be explicitly false
            age = _days_since(d.get("pushed_at") or "", now)
            if age is None or age > days:
                continue
            try:
                r = c.get(f"/repos/{d['full_name']}/commits", params={"since": since, "per_page": 1})
                has_commit = r.status_code == 200 and bool(r.json())
            except httpx.HTTPError:
                has_commit = False
            if has_commit:
                out.append(_candidate(d))
            if len(out) >= limit:
                break
    return out
