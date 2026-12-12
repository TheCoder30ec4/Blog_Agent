"""Guarded client for the website MCP server (streamable HTTP, JSON-RPC).

Only a small allowlist of tools is reachable. `publish_blog` is reachable solely through
`publish_approved`, which demands an explicit `approve` ReviewDecision.
Schemas verified against the real server's tools/list (kind enum is plural: "blogs").
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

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

    # ---- guard -------------------------------------------------------------------------
    def call_tool(self, name: str, args: dict) -> dict:
        if name not in ALLOWED_TOOLS:
            raise ToolNotAllowed(f"tool not allowed: {name}")
        args = dict(args or {})
        if name in ("list_items", "get_item"):
            if args.get("kind", BLOG_KIND) not in _KIND_ALIASES:
                raise ToolNotAllowed(f"{name}: only kind=blogs allowed, got {args.get('kind')!r}")
            args["kind"] = BLOG_KIND
        elif name == "create_blog":
            blog = dict(args.get("blog") or {})
            blog["published"] = False
            args["blog"] = blog
        elif name == "update_blog":
            changes = dict(args.get("changes") or {})
            if changes.get("published"):
                raise ToolNotAllowed("update_blog: published=True not allowed")
            changes.pop("published", None)
            args["changes"] = changes
        res = self._send(name, args)
        if name == "get_item" and isinstance(res, dict):
            k = res.get("kind")
            if k is not None and k not in _KIND_ALIASES:
                raise ToolNotAllowed(f"get_item returned non-blog record (kind={k!r})")
        return res

    def publish_approved(self, blog_id: str, decision: ReviewDecision) -> str:
        if not isinstance(decision, ReviewDecision) or decision.action != "approve":
            raise ToolNotAllowed("publish requires an approve ReviewDecision")
        if not blog_id:
            raise ValueError("blog_id required")
        res = self._send(_PUBLISH, {"ref": blog_id, "published": True})
        url = res.get("url") or res.get("public_url") or ""
        if not url:
            item = self._send("get_item", {"kind": BLOG_KIND, "ref": blog_id})
            url = item.get("url") or item.get("public_url") or ""
            if not url and item.get("slug"):
                base = self._site_base()
                url = f"{base}/blog/{item['slug']}"
        return url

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
        return {
            "slug": draft.slug or seo.slug,
            "title": draft.title or seo.title,
            "content": draft.markdown,
            "excerpt": draft.meta_description or seo.meta_description or None,
            "tags": list(draft.tags),
        }

    def create_blog_draft(self, draft: Draft, seo: SeoReport) -> str:
        res = self.call_tool("create_blog", {"blog": self._fields(draft, seo)})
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
