"""Find attributable media for a blog post: photos (Openverse), memes (Imgflip), GIFs (GIPHY).

Every item carries alt, credit, license and source. Provider failures are logged and skipped, never raised.
Optional creds: IMGFLIP_USER/IMGFLIP_PASS (captioned memes), GIPHY_API_KEY (GIFs; no key = no GIFs).
"""

from __future__ import annotations

import logging
import re

import httpx

from agents.utils.settings import get_settings
from contracts import MediaItem

KINDS = ("photo", "meme", "gif")
TIMEOUT = 15
_transport: httpx.BaseTransport | None = None  # tests only (httpx.MockTransport)
_STOP = frozenset({"the", "and", "for", "with", "this", "that", "from", "your"})

log = logging.getLogger(__name__)


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=False,
        headers={"User-Agent": "blog-agent-media/0.1"},
        transport=_transport,
    )


def _why(e: Exception) -> str:
    """Log-safe failure reason: never the URL (GIPHY key sits in the query string)."""
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTP {e.response.status_code}"
    return type(e).__name__


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _cc_name(lic: str, version: str) -> str:
    if lic == "cc0":
        return "CC0 1.0"
    if lic == "pdm":
        return "Public Domain Mark"
    return f"CC {lic.upper()} {version}".strip()


def _openverse(c: httpx.Client, q: str, n: int, _s) -> list[MediaItem]:
    r = c.get("https://api.openverse.org/v1/images/", params={"q": q, "page_size": n, "mature": "false"})
    r.raise_for_status()
    out = []
    for hit in r.json().get("results", [])[:n]:
        lic = (hit.get("license") or "").lower()
        if not lic or not hit.get("url"):  # fail closed: no license, no image
            continue
        out.append(
            MediaItem(
                kind="photo",
                url=hit["url"],
                alt=(hit.get("title") or q).strip(),
                credit=f"{hit.get('creator') or 'unknown creator'} via Openverse",
                license=_cc_name(lic, hit.get("license_version") or ""),
                source=hit.get("foreign_landing_url") or "https://openverse.org",
            )
        )
    return out


def _caption(c: httpx.Client, meme: dict, text: str, s) -> tuple[str, str]:
    r = c.post(
        "https://api.imgflip.com/caption_image",
        data={
            "template_id": meme["id"],
            "username": s.imgflip_user,
            "password": s.imgflip_pass,
            "text0": text,
            "text1": "",
        },
    )
    r.raise_for_status()
    body = r.json()
    if not body.get("success"):
        raise ValueError("imgflip caption rejected")  # imgflip error text is not logged
    return body["data"]["url"], body["data"].get("page_url") or "https://imgflip.com"


def _imgflip(c: httpx.Client, q: str, n: int, s) -> list[MediaItem]:
    r = c.get("https://api.imgflip.com/get_memes")
    r.raise_for_status()
    memes = r.json()["data"]["memes"]
    words = _words(q)
    scored = sorted(((len(words & _words(m["name"])), m) for m in memes), key=lambda t: -t[0])
    out = []
    for score, m in scored[:n]:
        if score == 0:  # no template name shares a word with the query
            break
        if s.imgflip_user and s.imgflip_pass:
            url, page = _caption(c, m, q, s)
            alt = f"{m['name']} meme: {q}"
        else:
            url, page = m["url"], "https://imgflip.com/memetemplates"
            alt = f"{m['name']} meme template"
        out.append(
            MediaItem(
                kind="meme",
                url=url,
                alt=alt,
                credit="Imgflip",
                license="Imgflip terms of use",
                source=page,
            )
        )
    return out


def _giphy(c: httpx.Client, q: str, n: int, s) -> list[MediaItem]:
    r = c.get(
        "https://api.giphy.com/v1/gifs/search",
        params={"api_key": s.giphy_api_key, "q": q, "limit": n, "rating": "g"},
    )
    r.raise_for_status()
    out = []
    for g in r.json().get("data", [])[:n]:
        url = ((g.get("images") or {}).get("original") or {}).get("url")
        if not url:
            continue
        out.append(
            MediaItem(
                kind="gif",
                url=url,
                alt=(g.get("title") or q).strip(),
                credit=f"{g.get('username') or 'GIPHY'} via GIPHY",
                license="GIPHY Terms of Service",
                source=g.get("url") or "https://giphy.com",
            )
        )
    return out


def find_media(
    queries: list[str],
    *,
    kinds: tuple[str, ...] = KINDS,
    per_kind: int = 2,
) -> list[MediaItem]:
    """Items for each (query, kind). Dedupes by URL. Empty list when nothing found."""
    if bad := set(kinds) - set(KINDS):
        raise ValueError(f"unknown media kinds: {sorted(bad)}")
    if per_kind < 1:
        raise ValueError("per_kind must be >= 1")
    s = get_settings()
    providers = {"photo": _openverse, "meme": _imgflip, "gif": _giphy}
    out: list[MediaItem] = []
    seen: set[str] = set()
    with _client() as c:
        for q in (x.strip() for x in queries if x and x.strip()):
            for kind in kinds:
                if kind == "gif" and not s.giphy_api_key:
                    log.info("gif search skipped: GIPHY_API_KEY unset")
                    continue
                try:
                    items = providers[kind](c, q, per_kind, s)
                except Exception as e:  # noqa: BLE001 — provider failure must not abort the pipeline
                    log.warning("media %s failed for %r: %s", kind, q, _why(e))
                    continue
                for it in items:
                    if it.url not in seen:
                        seen.add(it.url)
                        out.append(it)
    return out
