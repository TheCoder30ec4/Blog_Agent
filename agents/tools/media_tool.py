"""Find attributable media for a blog post: photos (Openverse), memes (Imgflip), GIFs (GIPHY).

Every item carries alt, credit, license and source. Provider failures are logged and skipped, never raised.
Only URLs on the site CSP hosts are returned (see _ALLOWED_HOSTS).
Optional creds: IMGFLIP_API_KEY (captioned memes), GIPHY_API_KEY (GIFs; no key = no GIFs).
"""

from __future__ import annotations

import logging
import os
import re

import httpx

from agents.utils.settings import get_settings
from contracts import MediaItem

KINDS = ("photo", "meme", "gif")
TIMEOUT = 15
_transport: httpx.BaseTransport | None = None  # tests only (httpx.MockTransport)
_STOP = frozenset({"the", "and", "for", "with", "this", "that", "from", "your"})
_GENERIC = frozenset({"diagram", "flowchart", "architecture", "sequence", "pipeline", "system",
                      "overview", "illustration", "image", "photo", "gif", "meme"})
_ALLOWED_HOSTS = frozenset({"mermaid.ink", "api.openverse.org", "media.giphy.com", "i.imgflip.com"})
_GIPHY_MEDIA = re.compile(r"media\d*\.giphy\.com")  # media.giphy.com, media0..media4.giphy.com
_OPENVERSE_ID = re.compile(r"[A-Za-z0-9-]+")
_FALLBACK_TEMPLATES = ("Drake Hotline Bling", "Distracted Boyfriend", "Two Buttons", "Expanding Brain")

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


def keywords(q: str) -> list[str]:
    """Short search phrases from a long query: first 3, first 2, first 1 remaining words (each <= 40 chars)."""
    words = [w for w in re.findall(r"[a-z0-9]+", q.lower())
             if len(w) > 2 and w not in _STOP and w not in _GENERIC]
    out: list[str] = []
    for n in (3, 2, 1):
        phrase = " ".join(words[:n])
        if phrase and len(phrase) <= 40 and phrase not in out:
            out.append(phrase)
    return out


def _candidates(q: str) -> list[str]:
    return [q] + [k for k in keywords(q) if k != q.lower()]


def _allowed(url: str) -> bool:
    try:
        u = httpx.URL(url)
    except Exception:  # noqa: BLE001 — malformed provider URL is dropped
        return False
    return u.scheme == "https" and (u.host in _ALLOWED_HOSTS or bool(_GIPHY_MEDIA.fullmatch(u.host or "")))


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
    for hit in r.json().get("results", []):
        lic = (hit.get("license") or "").lower()
        oid = str(hit.get("id") or "")
        if not lic or not _OPENVERSE_ID.fullmatch(oid):  # fail closed: no license, no usable id
            continue
        out.append(
            MediaItem(
                kind="photo",
                url=f"https://api.openverse.org/v1/images/{oid}/thumb/",
                alt=(hit.get("title") or q).strip(),
                credit=f"{hit.get('creator') or 'unknown creator'} via Openverse",
                license=_cc_name(lic, hit.get("license_version") or ""),
                source=hit.get("foreign_landing_url") or "https://openverse.org",
            )
        )
        if len(out) == n:
            break
    return out


def _imgflip_key(s) -> str:
    return (getattr(s, "imgflip_api_key", "") or os.environ.get("IMGFLIP_API_KEY", "")).strip()


def _caption(c: httpx.Client, meme: dict, q: str, key: str) -> tuple[str, str]:
    words = q.split()
    mid = (len(words) + 1) // 2
    r = c.post(
        "https://api.imgflip.com/caption_image",
        data={
            "template_id": meme["id"],
            "text0": " ".join(words[:mid])[:60],
            "text1": " ".join(words[mid:])[:60],
        },
        headers={"Authorization": f"Bearer {key}"},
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
    picked = [m for score, m in scored if score > 0][:n]
    if not picked:  # no template name shares a word with the query: popular templates instead
        by_name = {m["name"]: m for m in memes}
        picked = [by_name[name] for name in _FALLBACK_TEMPLATES if name in by_name][:n]
    key = _imgflip_key(s)
    out = []
    for m in picked:
        if key:
            url, page = _caption(c, m, q, key)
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
        params={"api_key": s.giphy_api_key, "q": q[:50], "limit": n, "rating": "g"},
    )
    r.raise_for_status()
    out = []
    for g in r.json().get("data", [])[:n]:
        url = ((g.get("images") or {}).get("fixed_height") or {}).get("url")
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
    """Items for each (query, kind). Long queries retry with keyword phrases. Dedupes by URL. Empty list when nothing found."""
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
                items: list[MediaItem] = []
                for cand in _candidates(q):
                    try:
                        found = providers[kind](c, cand, per_kind, s)
                    except Exception as e:  # noqa: BLE001 — provider failure must not abort the pipeline
                        log.warning("media %s failed for %r: %s", kind, cand, _why(e))
                        continue
                    items = [it for it in found if _allowed(it.url)][:per_kind]
                    if items:
                        break
                for it in items:
                    if it.url not in seen:
                        seen.add(it.url)
                        out.append(it)
    return out
