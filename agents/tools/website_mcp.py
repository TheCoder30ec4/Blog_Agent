"""Guarded client for the website MCP server (streamable HTTP, JSON-RPC).

Only a small allowlist of tools is reachable. `publish_blog` is reachable solely through
`publish_approved`, which demands an explicit `approve` ReviewDecision.
Schemas verified against the real server's tools/list (kind enum is plural: "blogs").
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from contracts import Draft, ReviewDecision, SeoReport

log = logging.getLogger(__name__)

BLOG_KIND = "blogs"
_KIND_ALIASES = {"blog", "blogs"}
ALLOWED_TOOLS = frozenset(
    {"list_items", "get_item", "create_blog", "update_blog", "get_settings", "get_sitemap",
     "refresh_sitemap"}
)
_PUBLISH = "publish_blog"
_TIMEOUT = 30.0


class ToolNotAllowed(Exception):
    """Raised for any tool or argument outside the guard's allowlist."""


class WebsiteClient:
    def __init__(self, url: str, token: str, transport: Callable[[str, dict], Any] | None = None):
        self._url = url
        self._token = token
        self._transport = transport
        self._http: httpx.Client | None = None
        self._headers: dict[str, str] = {}
        self._id = 0
        self._publish_token: object | None = None

    # ---- guard -------------------------------------------------------------------------
    def call_tool(self, name: str, args: dict) -> dict:
        if name not in ALLOWED_TOOLS:
            raise ToolNotAllowed(f"tool not allowed: {name}")
        if not isinstance(args, dict):
            raise ToolNotAllowed("args must be a dict")
        args = _validate(name, args)
        if name == "create_blog":  # drafts only, set after validation
            args["blog"]["published"] = False
        elif name == "update_blog":
            rec = self.call_tool("get_item", {"kind": BLOG_KIND, "ref": args["ref"]})
            if not rec:
                raise ToolNotAllowed("update_blog: ref is not a blog")
        res = self._checkpoint(name, args)
        if name == "get_item":
            k = res.get("kind")
            if k is not None and k not in _KIND_ALIASES:
                raise ToolNotAllowed(f"get_item returned non-blog record (kind={k!r})")
        return res

    def publish_approved(self, blog_id: str, decision: ReviewDecision) -> str:
        if not isinstance(decision, ReviewDecision) or decision.action != "approve":
            raise ToolNotAllowed("publish requires an approve ReviewDecision")
        if not isinstance(blog_id, str) or not blog_id:
            raise ValueError("blog_id required")
        self.call_tool("get_item", {"kind": BLOG_KIND, "ref": blog_id})  # must be a blog
        self._publish_token = token = object()
        try:
            res = self._checkpoint(_PUBLISH, {"ref": blog_id, "published": True}, token)
        finally:
            self._publish_token = None
        url = res.get("url") or res.get("public_url") or ""
        if not url:
            item = self.call_tool("get_item", {"kind": BLOG_KIND, "ref": blog_id})
            url = item.get("url") or item.get("public_url") or ""
            if not url and item.get("slug"):
                url = f"{self._site_base()}/blog/{item['slug']}"
        return url

    def _checkpoint(self, name: str, args: dict, token: object | None = None) -> dict:
        """Single exit for every outgoing tool call."""
        if name == _PUBLISH:
            if token is None or token is not self._publish_token:
                raise ToolNotAllowed("publish_blog only via publish_approved")
        elif name not in ALLOWED_TOOLS:
            raise ToolNotAllowed(f"tool not allowed: {name}")
        return self._send(name, args)

    def _site_base(self) -> str:
        from agents.utils.settings import get_settings

        return get_settings().site_base_url.rstrip("/")

    # ---- convenience -------------------------------------------------------------------
    def list_blogs(self) -> list[dict]:
        return _as_list(self.call_tool("list_items", {"kind": BLOG_KIND}))

    def get_blog(self, id_or_slug: str) -> dict:
        return self.call_tool("get_item", {"kind": BLOG_KIND, "ref": id_or_slug})

    @staticmethod
    def _fields(draft: Draft, seo: SeoReport) -> dict:
        f = {
            "slug": draft.slug or seo.slug,
            "title": draft.title or seo.title,
            "content": draft.markdown,
            "excerpt": draft.meta_description or seo.meta_description or None,
            "tags": list(draft.tags),
        }
        if draft.hero_image:
            f["image"] = draft.hero_image
        return f

    def create_blog_draft(self, draft: Draft, seo: SeoReport) -> str:
        res = self.call_tool("create_blog", {"blog": self._fields(draft, seo)})  # forced draft
        blog_id = res.get("id") or res.get("slug")
        if not blog_id:
            raise RuntimeError("create_blog returned no id")
        return str(blog_id)

    def update_blog_draft(self, blog_id: str, draft: Draft, seo: SeoReport) -> None:
        self.call_tool("update_blog", {"ref": blog_id, "changes": self._fields(draft, seo)})

    def get_settings(self) -> dict:
        return self.call_tool("get_settings", {})

    def get_sitemap(self) -> list[str]:
        res = self.call_tool("get_sitemap", {})
        return [x if isinstance(x, str) else str(x.get("url", x)) for x in _as_list(res)]

    def refresh_sitemap(self) -> dict:
        return self.call_tool("refresh_sitemap", {})

    # ---- transport ---------------------------------------------------------------------
    def _send(self, name: str, args: dict) -> dict:
        if self._transport is not None:
            res = self._transport(name, args)
        else:
            res = self._rpc_call(name, args)
        return res if isinstance(res, dict) else {"result": res}

    def _post(self, body: dict) -> dict | None:
        assert self._http is not None
        r = self._http.post(self._url, headers=self._headers, json=body)
        if sid := r.headers.get("mcp-session-id"):
            self._headers["Mcp-Session-Id"] = sid
        if r.status_code >= 400:
            raise RuntimeError(f"website MCP HTTP {r.status_code}")
        text = r.text.strip()
        if not text:
            return None
        if "text/event-stream" in r.headers.get("content-type", ""):
            data = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")]
            text = data[-1] if data else ""
            if not text:
                return None
        msg = json.loads(text)
        if "error" in msg:
            raise RuntimeError(f"website MCP error: {msg['error'].get('message', msg['error'])}")
        return msg

    def _rpc_call(self, name: str, args: dict) -> dict:
        if self._http is None:
            self._http = httpx.Client(timeout=_TIMEOUT)
            self._headers = {
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            }
            self._post({"jsonrpc": "2.0", "id": self._next_id(), "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                   "clientInfo": {"name": "blog-agent", "version": "0.1"}}})
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        msg = self._post({"jsonrpc": "2.0", "id": self._next_id(), "method": "tools/call",
                          "params": {"name": name, "arguments": args}}) or {}
        result = msg.get("result", {})
        text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        if result.get("isError"):
            raise RuntimeError(f"tool {name} failed: {text[:300]}")
        if result.get("structuredContent") is not None:
            return result["structuredContent"]
        try:
            return json.loads(text) if text else {}
        except ValueError:
            return {"text": text}

    def _next_id(self) -> int:
        self._id += 1
        return self._id


def _as_list(res: Any) -> list:
    if isinstance(res, list):
        return res
    if isinstance(res, dict):
        for k in ("result", "items", "blogs", "urls"):
            if isinstance(res.get(k), list):
                return res[k]
    return []


_BLOG_FIELDS = frozenset({"slug", "title", "excerpt", "tags", "content", "image"})
_IMAGE_HOST = re.compile(r"(mermaid\.ink|api\.openverse\.org|media([0-9]+)?\.giphy\.com|i\.imgflip\.com"
                        r"|image\.pollinations\.ai|images\.unsplash\.com)")


def _image_ok(v: Any) -> bool:
    if v is None:
        return True
    if not isinstance(v, str) or v != v.strip():
        return False
    try:
        u = urlparse(v)
        host, port = u.hostname, u.port
    except ValueError:
        return False
    return (u.scheme == "https" and u.username is None and u.password is None and port is None
            and "@" not in u.netloc and bool(host) and bool(_IMAGE_HOST.fullmatch(host)))
_ARG_KEYS: dict[str, frozenset[str]] = {
    "list_items": frozenset({"kind", "include_unpublished"}),
    "get_item": frozenset({"kind", "ref"}),
    "create_blog": frozenset({"blog"}),
    "update_blog": frozenset({"ref", "changes"}),
    "get_settings": frozenset(),
    "get_sitemap": frozenset(),
    "refresh_sitemap": frozenset(),
}
_NESTED = {"create_blog": "blog", "update_blog": "changes"}


def _no_published(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == "published":
                raise ToolNotAllowed("'published' argument not allowed")
            _no_published(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _no_published(v)


def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _validate(name: str, args: dict) -> dict:
    """Strict per-tool key allowlist; returns a fresh sanitized copy. Never drops silently."""
    _no_published(args)
    unknown = set(args) - _ARG_KEYS[name]
    if unknown:
        raise ToolNotAllowed(f"{name}: unknown argument(s) {sorted(map(str, unknown))}")
    out: dict[str, Any] = {}
    for k, v in args.items():
        if k == _NESTED.get(name):
            if not isinstance(v, dict):
                raise ToolNotAllowed(f"{name}.{k} must be an object")
            bad = set(v) - _BLOG_FIELDS
            if bad:
                raise ToolNotAllowed(f"{name}.{k}: unknown field(s) {sorted(map(str, bad))}")
            for fk, fv in v.items():
                ok = (isinstance(fv, list) and all(isinstance(t, str) for t in fv)
                      if fk == "tags" else _scalar(fv))
                if not ok:
                    raise ToolNotAllowed(f"{name}.{k}.{fk}: invalid value type")
                if fk == "image" and not _image_ok(fv):
                    raise ToolNotAllowed(f"{name}.{k}.image: must be https URL on allowed image host")
            out[k] = dict(v)
        elif not _scalar(v):
            raise ToolNotAllowed(f"{name}.{k}: must be a scalar")
        else:
            out[k] = v
    if "kind" in out:
        if out["kind"] not in _KIND_ALIASES:
            raise ToolNotAllowed(f"{name}: only kind=blogs allowed, got {out['kind']!r}")
        out["kind"] = BLOG_KIND
    elif name in ("list_items", "get_item"):
        out["kind"] = BLOG_KIND
    return out
