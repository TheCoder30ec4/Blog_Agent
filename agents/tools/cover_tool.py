"""Blog cover image: AI illustration (Pollinations) first, Unsplash photo second. Failures never raise."""

from __future__ import annotations

import logging
import re
import zlib
from urllib.parse import quote

import httpx

from agents.utils.settings import get_settings

log = logging.getLogger(__name__)
_STYLE = "warm sunset palette, clean flat vector style, no text, no letters, no logos"
_UTM = "?utm_source=blog_agent&utm_medium=referral"
_transport: httpx.BaseTransport | None = None  # tests only


def _clean(s: str) -> str:
    return " ".join(re.sub(r"[^A-Za-z0-9, ]", " ", s).split())


def illustration_prompt(title: str, keywords: list[str]) -> str:
    subject = _clean(", ".join([title, *keywords[:2]]))
    head, tail = "editorial illustration, ", f", {_STYLE}"
    room = 200 - len(head) - len(tail)
    return head + subject[:room].rstrip(" ,") + tail


def ai_illustration_url(prompt: str, seed: int) -> str:
    url = (f"https://image.pollinations.ai/prompt/{quote(prompt)}"
           f"?width=1600&height=900&nologo=true&seed={seed}&model=flux")
    try:
        with httpx.Client(timeout=90, transport=_transport, follow_redirects=True) as c:
            r = c.get(url)
        if r.status_code == 200 and r.headers.get("content-type", "").lower().startswith("image/"):
            return url
        log.warning("pollinations: status %s", r.status_code)
    except httpx.HTTPError as e:
        log.warning("pollinations failed: %s", type(e).__name__)
    return ""


def unsplash_url(keywords: list[str] | str, access_key: str) -> tuple[str, str]:
    if not access_key:
        return "", ""
    q = keywords if isinstance(keywords, str) else " ".join(keywords)
    hdr = {"Authorization": f"Client-ID {access_key}"}
    try:
        with httpx.Client(timeout=15, transport=_transport) as c:
            r = c.get("https://api.unsplash.com/search/photos", headers=hdr,
                      params={"query": q, "orientation": "landscape", "per_page": 1})
            r.raise_for_status()
            hit = r.json()["results"][0]
            raw = hit["urls"]["raw"]
            if not raw.startswith("https://images.unsplash.com/"):
                return "", ""
            url = raw + ("&" if "?" in raw else "?") + "w=1600&h=900&fit=crop&q=80"
            user = hit["user"]
            credit = (f"Photo by [{user['name']}]({user['links']['html']}{_UTM}) "
                      f"on [Unsplash](https://unsplash.com/{_UTM})")
            dl = hit["links"]["download_location"]
            if dl.startswith("https://api.unsplash.com/"):
                try:  # required by Unsplash API guidelines
                    c.get(dl, headers=hdr)
                except httpx.HTTPError:
                    log.warning("unsplash download ping failed")
            return url, credit
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        log.warning("unsplash failed: %s", type(e).__name__)
    return "", ""


def pick_cover(title: str, keywords: list[str], seed: int | None = None) -> tuple[str, str]:
    if seed is None:
        seed = zlib.crc32(title.encode())
    if url := ai_illustration_url(illustration_prompt(title, keywords), seed):
        return url, ""
    return unsplash_url(keywords or [title], get_settings().unsplash_access_key)
