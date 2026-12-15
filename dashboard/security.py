"""Sign-in, signed session cookie, attempt limits, same-origin check, markdown sanitiser."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

COOKIE = "mm_session"
SESSION_TTL_S = 12 * 3600
WINDOW_S = 900
LIMIT_CLIENT = 5
LIMIT_GLOBAL = 20


def load_key(runs_dir: Path) -> bytes:
    """Random HMAC key kept in the runs dir, mode 600."""
    path = runs_dir / ".dashboard.key"
    runs_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        key = path.read_bytes()
        if len(key) >= 32:
            return key
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    os.chmod(path, 0o600)
    return key


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def make_token(key: bytes, ttl: int = SESSION_TTL_S, now: float | None = None) -> str:
    body = _b64(json.dumps({"exp": int((now or time.time()) + ttl), "n": secrets.token_hex(8)}).encode())
    return f"{body}.{_b64(hmac.new(key, body.encode(), hashlib.sha256).digest())}"


def check_token(key: bytes, token: str | None, now: float | None = None) -> bool:
    try:
        body, sig = (token or "").split(".", 1)
        want = _b64(hmac.new(key, body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, want):
            return False
        pad = "=" * (-len(body) % 4)
        return json.loads(base64.urlsafe_b64decode(body + pad))["exp"] > (now or time.time())
    except Exception:  # noqa: BLE001  any malformed cookie is simply not a session
        return False


class Limiter:
    """Failed sign-ins per client key and in total. Keys come from the socket peer (not spoofable) and,
    as a second key only, X-Forwarded-For; the global cap holds whatever a client claims."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def _count(self, k: str, now: float) -> int:
        q = self._hits.setdefault(k, deque())
        while q and q[0] < now - WINDOW_S:
            q.popleft()
        return len(q)

    def blocked(self, keys: list[str], now: float | None = None) -> bool:
        now = now or time.time()
        with self._lock:
            return self._count("*", now) >= LIMIT_GLOBAL or any(self._count(k, now) >= LIMIT_CLIENT for k in keys)

    def fail(self, keys: list[str], now: float | None = None) -> None:
        now = now or time.time()
        with self._lock:
            for k in ["*", *keys]:
                self._count(k, now)
                self._hits[k].append(now)
            if len(self._hits) > 5000:  # forged keys must not grow memory without bound
                for k in [k for k in self._hits if k != "*" and not self._count(k, now)]:
                    del self._hits[k]

    def forgive(self, keys: list[str]) -> None:
        """A right password takes its own attempt back."""
        with self._lock:
            for k in ["*", *keys]:
                if q := self._hits.get(k):
                    q.pop()


def origin_ok(origin: str | None, host: str | None, scheme: str, public_url: str = "") -> bool:
    """Writes need an Origin equal to the public URL or to this request's host."""
    if not origin or origin == "null":
        return False
    allowed = set()
    if host:
        allowed.add(f"{scheme}://{host}")
    if public_url:
        u = urlsplit(public_url)
        allowed.add(f"{u.scheme}://{u.netloc}")
    return origin.rstrip("/") in allowed


# -- markdown sanitiser -----------------------------------------------------
_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "strong", "em", "b", "i", "code", "pre",
         "blockquote", "a", "img", "hr", "br", "table", "thead", "tbody", "tr", "th", "td", "del"}
_VOID = {"img", "hr", "br"}
_DROP = {"script", "style", "iframe", "object", "embed", "template", "noscript"}
_HTTP = re.compile(r"^https?://[^\s\"'<>]+$", re.I)
_HTTPS = re.compile(r"^https://[^\s\"'<>]+$", re.I)


class _Clean(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.open: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _DROP:
            self.skip += 1
            return
        if self.skip or tag not in _TAGS:
            return
        a = dict(attrs)
        extra = ""
        if tag == "a":
            href = (a.get("href") or "").strip()
            if not _HTTP.match(href):
                self.out.append("<span>")
                self.open.append("span")
                return
            extra = f' href="{escape(href, quote=True)}" rel="noopener noreferrer nofollow" target="_blank"'
        elif tag == "img":
            src = (a.get("src") or "").strip()
            if not _HTTPS.match(src):
                return
            extra = (f' src="{escape(src, quote=True)}" alt="{escape(a.get("alt") or "", quote=True)}"'
                     ' loading="lazy" referrerpolicy="no-referrer"')
        self.out.append(f"<{tag}{extra}>")
        if tag not in _VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID and tag in self.open[-1:]:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _DROP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip or tag in _VOID:
            return
        want = "span" if tag == "a" and self.open[-1:] == ["span"] else tag
        if want in self.open:
            while self.open:
                t = self.open.pop()
                self.out.append(f"</{t}>")
                if t == want:
                    break

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.out.append(escape(data, quote=False))

    def result(self) -> str:
        while self.open:
            self.out.append(f"</{self.open.pop()}>")
        return "".join(self.out)


def sanitize_html(html: str) -> str:
    p = _Clean()
    p.feed(html)
    p.close()
    return p.result()


def render_markdown(text: str) -> str:
    import markdown

    return sanitize_html(markdown.markdown(text or "", extensions=["fenced_code", "tables"]))
