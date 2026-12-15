"""Find attributable media for a blog post: photos (Openverse), GIFs (GIPHY); memes (Imgflip) are built from a chosen template.

Every item carries alt, credit, license and source. Provider failures are logged and skipped, never raised.
Only URLs on the site CSP hosts are returned (see _ALLOWED_HOSTS).
Optional creds: IMGFLIP_API_KEY (captioned memes), GIPHY_API_KEY (GIFs; no key = no GIFs).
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
_GENERIC = frozenset({"diagram", "flowchart", "architecture", "sequence", "pipeline", "system",
                      "overview", "illustration", "image", "photo", "gif", "meme"})
_ALLOWED_HOSTS = frozenset({"mermaid.ink", "api.openverse.org", "media.giphy.com", "i.imgflip.com"})
_GIPHY_MEDIA = re.compile(r"media\d*\.giphy\.com")  # media.giphy.com, media0..media4.giphy.com
_OPENVERSE_ID = re.compile(r"[A-Za-z0-9-]+")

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


def _openverse(c: httpx.Client, q: str, n: int, _s, page: int = 1) -> list[MediaItem]:
    r = c.get("https://api.openverse.org/v1/images/", params={"q": q, "page_size": n, "page": page, "mature": "false"})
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


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _imgflip(c: httpx.Client, q: str, n: int, _s, _page: int = 1) -> list[MediaItem]:
    """Plain template lookup by name. Blog memes are built by meme_tool-style captioning (see make_meme), not from here."""
    r = c.get("https://api.imgflip.com/get_memes")
    r.raise_for_status()
    words = _words(q)
    hits = [m for m in r.json()["data"]["memes"] if words & _words(m["name"])][:n]
    return [
        MediaItem(kind="meme", url=m["url"], alt=f"{m['name']} meme template", credit="Imgflip",
                  license="Imgflip terms of use", source="https://imgflip.com/memetemplates", template=m["name"])
        for m in hits
    ]


def meme_templates(max_n: int = 100) -> list[dict]:
    """Imgflip templates: {id, name, url, box_count}. Raises httpx.HTTPError / ValueError on a bad answer."""
    with _client() as c:
        r = c.get("https://api.imgflip.com/get_memes")
        r.raise_for_status()
        memes = r.json()["data"]["memes"]
    return [
        {"id": str(m["id"]), "name": str(m["name"]), "url": m["url"], "box_count": int(m.get("box_count") or 2)}
        for m in memes[:max_n] if m.get("id") and m.get("name") and m.get("url")
    ]


def make_meme(template: dict, captions: list[str]) -> MediaItem:
    """Caption a template: one text per box (boxes[] when it has more than two). Needs IMGFLIP_API_KEY."""
    key = get_settings().imgflip_api_key
    if not key:
        raise ValueError("no imgflip key")
    if len(captions) != template["box_count"] or not all(t.strip() for t in captions):
        raise ValueError("one non-empty caption per box")
    data: dict[str, str] = {"template_id": template["id"]}
    if template["box_count"] > 2:
        data |= {f"boxes[{i}][text]": t[:120] for i, t in enumerate(captions)}
    else:
        data |= {f"text{i}": t[:120] for i, t in enumerate(captions)}
    with _client() as c:
        r = c.post("https://api.imgflip.com/caption_image", data=data, headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        body = r.json()
    if not body.get("success"):
        raise ValueError("imgflip caption rejected")  # imgflip error text is not logged
    url = body["data"]["url"]
    if not _allowed(url):
        raise ValueError("imgflip url not allowed")
    return MediaItem(
        kind="meme", url=url, alt=f"{template['name']} meme: {' / '.join(captions)}"[:200], credit="Imgflip",
        license="Imgflip terms of use", source=body["data"].get("page_url") or "https://imgflip.com", template=template["name"],
    )


def _giphy(c: httpx.Client, q: str, n: int, s, page: int = 1) -> list[MediaItem]:
    r = c.get(
        "https://api.giphy.com/v1/gifs/search",
        params={"api_key": s.giphy_api_key, "q": q[:50], "limit": n, "offset": (page - 1) * n, "rating": "g"},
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
    attempt: int = 0,
    exclude: frozenset[str] | set[str] = frozenset(),
) -> list[MediaItem]:
    """Items for each (query, kind). Long queries retry with keyword phrases. Dedupes by URL.

    attempt: page offset, so a re-roll does not return the same hits. exclude: URLs never returned.
    """
    if bad := set(kinds) - set(KINDS):
        raise ValueError(f"unknown media kinds: {sorted(bad)}")
    if per_kind < 1:
        raise ValueError("per_kind must be >= 1")
    s = get_settings()
    providers = {"photo": _openverse, "meme": _imgflip, "gif": _giphy}
    out: list[MediaItem] = []
    seen: set[str] = set(exclude)
    with _client() as c:
        for q in (x.strip() for x in queries if x and x.strip()):
            for kind in kinds:
                if kind == "gif" and not s.giphy_api_key:
                    log.info("gif search skipped: GIPHY_API_KEY unset")
                    continue
                items: list[MediaItem] = []
                for cand in _candidates(q):
                    try:
                        found = providers[kind](c, cand, min(per_kind + len(exclude), 20), s, attempt + 1)
                    except Exception as e:  # noqa: BLE001 — provider failure must not abort the pipeline
                        log.warning("media %s failed for %r: %s", kind, cand, _why(e))
                        continue
                    items = [it for it in found if _allowed(it.url) and it.url not in seen][:per_kind]
                    if items:
                        break
                for it in items:
                    seen.add(it.url)
                    out.append(it)
    return out
