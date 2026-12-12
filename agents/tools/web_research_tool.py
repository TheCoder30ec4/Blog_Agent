"""Web research: DuckDuckGo search + SSRF-safe page fetch + X/Twitter via fxtwitter.

Individual page failures are logged and skipped in research_topic, never raised.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

from contracts import SearchResult, Source, WebPage, WebResearch

MAX_BYTES = 2 * 1024 * 1024
TIMEOUT = 20
MAX_REDIRECTS = 3
MAX_TEXT = 12_000
_transport: httpx.BaseTransport | None = None  # tests only (httpx.MockTransport)
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_TWEET_RE = re.compile(r"^/([^/]+)/status/(\d+)")
_X_HOSTS = {"x.com", "twitter.com", "www.x.com", "www.twitter.com", "mobile.twitter.com"}

log = logging.getLogger(__name__)


class UnsafeURLError(ValueError):
    """URL refused: bad scheme, non-public address, too many redirects, or too large."""


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=False,
        headers={"User-Agent": "blog-agent/0.1"},
        transport=_transport,
    )


def search(q: str, n: int = 5) -> list[SearchResult]:
    try:
        from ddgs import DDGS

        rows = DDGS().text(q, max_results=n) or []
    except Exception as e:  # noqa: BLE001  # provider flakiness must not kill the run
        log.warning("search failed: %s", type(e).__name__)
        return []
    return [
        SearchResult(url=r["href"], title=r.get("title", ""), snippet=r.get("body", ""))
        for r in rows
        if r.get("href")
    ]


def _check_url(url: str) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise UnsafeURLError(f"scheme not allowed: {p.scheme or 'none'}")
    try:
        infos = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == "https" else 80))
    except OSError as e:
        raise UnsafeURLError("cannot resolve host") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise UnsafeURLError(f"non-public address blocked: {ip}")


# ponycave: DNS checked then httpx re-resolves (rebinding window) — pin IP via custom transport if needed
def _get(url: str, accept: str | None = None) -> tuple[str, bytes, str]:
    headers = {"Accept": accept} if accept else {}
    with _client() as c:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(url)
            with c.stream("GET", url, headers=headers) as r:
                if r.is_redirect and r.headers.get("location"):
                    url = urljoin(url, r.headers["location"])
                    continue
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > MAX_BYTES:
                        raise UnsafeURLError("response exceeds 2 MB")
                return url, bytes(buf), r.headers.get("content-type", "")
    raise UnsafeURLError("too many redirects")


def _kind(url: str) -> str:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if host in _X_HOSTS and _TWEET_RE.match(p.path):
        return "post"
    if host in ("github.com", "www.github.com") and len(p.path.strip("/").split("/")) == 2:
        return "readme"
    path = p.path.lower()
    if host.startswith("docs.") or "/docs" in path or "/documentation" in path:
        return "doc"
    return "article"


def _strip(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def _html_page(url: str, raw: bytes, kind: str) -> WebPage:
    html = raw.decode("utf-8", errors="replace")
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(html) or ""
    except Exception as e:  # noqa: BLE001
        log.warning("trafilatura failed: %s", type(e).__name__)
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    return WebPage(url=url, title=title, text=(text or _strip(html))[:MAX_TEXT], kind=kind)


def _fetch_tweet(user: str, tid: str, url: str) -> WebPage:
    _, raw, _ = _get(f"https://api.fxtwitter.com/{user}/status/{tid}")
    t = json.loads(raw).get("tweet") or {}
    author = (t.get("author") or {}).get("screen_name") or user
    text = f"@{author}: {t.get('text', '')}"
    return WebPage(url=url, title=f"Post by @{author}", text=text[:MAX_TEXT], kind="post")


def fetch(url: str) -> WebPage:
    _check_url(url)
    p = urlparse(url)
    kind = _kind(url)
    if kind == "post":
        m = _TWEET_RE.match(p.path)
        return _fetch_tweet(m.group(1), m.group(2), url)
    if kind == "readme":
        owner, repo = p.path.strip("/").split("/")
        try:
            _, raw, _ = _get(
                f"https://api.github.com/repos/{owner}/{repo}/readme",
                accept="application/vnd.github.raw",
            )
            text = raw.decode("utf-8", "replace")[:MAX_TEXT]
            return WebPage(url=url, title=f"{owner}/{repo}", text=text, kind="readme")
        except (httpx.HTTPError, UnsafeURLError) as e:
            log.info("github readme api failed (%s); falling back to html", type(e).__name__)
    final, raw, ctype = _get(url)
    if ctype and "html" not in ctype and "text" not in ctype:
        raise UnsafeURLError(f"unsupported content type: {ctype.split(';')[0]}")
    return _html_page(final, raw, kind)


def _links(page: WebPage) -> list[str]:
    host = urlparse(page.url).hostname or ""
    out: list[str] = []
    for u in _URL_RE.findall(page.text):
        u = u.rstrip(".,;")
        p = urlparse(u)
        h = (p.hostname or "").lower()
        gh_repo = h == "github.com" and len(p.path.strip("/").split("/")) == 2
        ok = gh_repo or h.startswith("docs.") or (h == host and "/docs" in p.path.lower())
        if ok and u != page.url and u not in out:
            out.append(u)
    return out[:3]


def _safe_fetch(url: str) -> WebPage | None:
    try:
        return fetch(url)
    except Exception as e:  # noqa: BLE001
        log.warning("fetch skipped (%s): %s", type(e).__name__, urlparse(url).hostname)
        return None


def research_topic(source: Source) -> WebResearch:
    query = source.url or source.text
    res = WebResearch(query=query)
    if source.url:
        first = _safe_fetch(source.url)
        if first:
            res.pages.append(first)
            seen = {source.url, first.url}
            for u in _links(first):
                if u not in seen and (pg := _safe_fetch(u)):
                    seen.add(u)
                    res.pages.append(pg)
        return res
    seen: set[str] = set()
    for q in (f"{query} official documentation", f"{query} python example", f"{query} architecture"):
        for r in search(q, 4):
            if r.url not in seen:
                seen.add(r.url)
                res.search_results.append(r)
    for r in res.search_results:
        if len(res.pages) >= 5:
            break
        if pg := _safe_fetch(r.url):
            res.pages.append(pg)
    return res
