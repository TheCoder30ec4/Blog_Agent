"""Starlette app: sign-in, JSON API, SSE. Pages are one shell + one JS + one CSS file (no build step)."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import platform
from html import escape
from pathlib import Path
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agents.tools.channel_hub import StaleVersion
from agents.utils.settings import REPO_ROOT
from dashboard import overview as ov
from dashboard import security as sec

STATIC = Path(__file__).parent / "static"
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' https:; connect-src 'self'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
NETWORKS_PLAIN = {"x", "linkedin"}
ACTIONS = {"approve", "changes", "skip"}
HEARTBEAT_S = 15
POLL_S = 1.0


class SecurityHeaders:
    """Pure ASGI so streaming responses pass through untouched."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]

        async def wrapped(msg):
            if msg["type"] == "http.response.start":
                own = {b"content-security-policy": CSP.encode(), b"referrer-policy": b"same-origin",
                       b"x-content-type-options": b"nosniff", b"x-frame-options": b"DENY"}
                if path.startswith("/api") or path in ("/", "/login"):
                    own[b"cache-control"] = b"no-store"
                keep = [(k, v) for k, v in msg.get("headers", []) if k.lower() not in own]
                msg = {**msg, "headers": [*keep, *own.items()]}
            await send(msg)

        await self.app(scope, receive, wrapped)


def _page(title: str, body: str, script: str = "") -> HTMLResponse:
    return HTMLResponse(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta name="color-scheme" content="light dark"><title>{escape(title)}</title>'
        f'<link rel="stylesheet" href="/static/app.css"></head><body>{body}{script}</body></html>'
    )


def _login_html(name: str, error: str = "") -> HTMLResponse:
    err = f'<p class="error" role="alert">{escape(error)}</p>' if error else ""
    r = _page(f"Sign in - {name}", (
        f'<main class="signin"><h1>{escape(name)}</h1>'
        '<form method="post" action="/login"><label for="pw">Password</label>'
        '<input id="pw" name="password" type="password" autocomplete="current-password" required autofocus>'
        f'{err}<button type="submit" class="primary">Sign in</button></form></main>'))
    return r


def _shell(name: str) -> HTMLResponse:
    n = escape(name)
    tabs = "".join(f'<a href="#{t}" data-tab="{t}">{t.capitalize() if t != "browser" else "Browser tasks"}</a>'
                   for t in ("overview", "chat", "runs", "posts", "logs", "browser", "health"))
    return _page(n, (
        f'<header class="bar"><strong class="brand">{n}</strong>'
        f'<nav aria-label="Views">{tabs}</nav>'
        '<span id="live" class="live" role="status" aria-live="polite">connecting</span>'
        '<form method="post" action="/logout" class="out"><button type="submit">Sign out</button></form></header>'
        '<main id="view" tabindex="-1"></main>'),
        '<script src="/static/app.js" defer></script>')


def runs_dir() -> Path:
    return Path(os.environ.get("BLOG_AGENT_RUNS_DIR") or REPO_ROOT / "runs")


def create_app(hub, store, settings) -> Starlette:
    key = sec.load_key(Path(store.path).parent)
    limiter = sec.Limiter()
    password = settings.dashboard_password
    name = settings.app_name
    public = settings.dashboard_public_url

    def secure(req: Request) -> bool:
        return public.startswith("https://") or req.url.scheme == "https"

    signed_out: set[str] = set()  # cookies ended by sign out; a restart forgets them, they expire on their own

    def authed(req: Request) -> bool:
        token = req.cookies.get(sec.COOKIE)
        return token not in signed_out and sec.check_token(key, token)

    def client_keys(req: Request) -> list[str]:
        keys = [f"ip:{req.client.host if req.client else '?'}"]
        if xff := req.headers.get("x-forwarded-for", "").split(",")[0].strip():
            keys.append(f"xff:{xff[:64]}")
        return keys

    def same_origin(req: Request) -> bool:
        return sec.origin_ok(req.headers.get("origin"), req.headers.get("host"), req.url.scheme, public)

    def guard(fn):
        """Session for everything; Origin too for writes."""
        async def wrapper(req: Request):
            if not authed(req):
                return JSONResponse({"error": "sign in required"}, status_code=401)
            if req.method not in ("GET", "HEAD") and not same_origin(req):
                return JSONResponse({"error": "cross-origin write refused"}, status_code=403)
            return await fn(req)
        return wrapper

    async def healthz(_req):
        return PlainTextResponse("ok")

    async def index(req: Request):
        return _shell(name) if authed(req) else RedirectResponse("/login", status_code=303)

    async def login_page(req: Request):
        return RedirectResponse("/", status_code=303) if authed(req) else _login_html(name)

    async def login(req: Request):
        if not same_origin(req):
            return Response("cross-origin write refused", status_code=403)
        keys = client_keys(req)
        if limiter.blocked(keys):
            r = _login_html(name, "Too many attempts. Wait 15 minutes.")
            r.status_code = 429
            r.headers["Retry-After"] = str(sec.WINDOW_S)
            return r
        limiter.fail(keys)  # counted before any wait, so parallel tries cannot slip past the limit
        raw = b""
        async for chunk in req.stream():
            raw += chunk
            if len(raw) > 4096:
                return Response("too large", status_code=413)
        form = parse_qs(raw.decode("utf-8", "replace"))
        given = (form.get("password") or [""])[0]
        if not (password and len(password) >= 16 and hmac.compare_digest(given.encode(), password.encode())):
            r = _login_html(name, "Wrong password.")
            r.status_code = 401
            return r
        limiter.forgive(keys)
        r = RedirectResponse("/", status_code=303)
        r.set_cookie(sec.COOKIE, sec.make_token(key), max_age=sec.SESSION_TTL_S, httponly=True,
                     samesite="strict", secure=secure(req), path="/")
        return r

    async def logout(req: Request):
        if not same_origin(req):
            return Response("cross-origin write refused", status_code=403)
        if authed(req):
            signed_out.add(req.cookies[sec.COOKIE])
        r = RedirectResponse("/login", status_code=303)
        r.delete_cookie(sec.COOKIE, path="/")
        return r

    def num(req: Request, k: str, default: int, hi: int = 1000) -> int:
        try:
            return max(0, min(int(req.query_params.get(k, default)), hi))
        except ValueError:
            return default

    @guard
    async def api_messages(req: Request):
        return JSONResponse({"messages": store.messages(num(req, "after_id", 0, 10**12), num(req, "limit", 200),
                                                         newest=req.query_params.get("newest") == "1")})

    @guard
    async def api_send(req: Request):
        try:
            b = await req.json()
            text = str(b.get("text", ""))
            ver = b.get("version")
            await asyncio.to_thread(hub.submit, text, run_id=str(b.get("run_id") or ""), version=int(ver) if ver is not None else None)
        except StaleVersion as e:
            return JSONResponse({"error": "stale", "detail": str(e)}, status_code=409)
        except (ValueError, TypeError, AttributeError) as e:
            return JSONResponse({"error": str(e) or "bad request"}, status_code=400)
        return JSONResponse({"ok": True})

    @guard
    async def api_runs(_req: Request):
        return JSONResponse({"runs": store.runs(50)})

    @guard
    async def api_events(req: Request):
        q = req.query_params
        ev = store.events(num(req, "after_id", 0, 10**12), run_id=q.get("run_id") or None,
                          kind=q.get("kind") or None, level=q.get("level") or None,
                          limit=num(req, "limit", 200, 1000), newest=q.get("newest") == "1")
        return JSONResponse({"events": ev})

    def post_view(p: dict) -> dict:
        md = p["network"] not in NETWORKS_PLAIN
        return {**p, "html": sec.render_markdown(p["text"]) if md else "", "markdown": md,
                "awaiting": p["status"] == "awaiting_review"}

    @guard
    async def api_posts(req: Request):
        rid = req.query_params.get("run_id") or None
        return JSONResponse({"posts": [post_view(p) for p in store.posts(run_id=rid, limit=100)]})

    @guard
    async def api_post_action(req: Request):
        run_id, network, action = (req.path_params[k] for k in ("run_id", "network", "action"))
        if action not in ACTIONS:
            return JSONResponse({"error": "unknown action"}, status_code=404)
        try:
            b = await req.json()
            ver = int(b["version"])
            note = str(b.get("text", "")).strip()
            if network == "all":
                if action != "approve":
                    return JSONResponse({"error": "only approve works for all"}, status_code=400)
                versions = {str(k): int(v) for k, v in dict(b.get("versions") or {}).items()}
                live = {p["network"]: p["version"] for p in hub.awaiting(run_id)}
                if not live or versions != live:
                    raise StaleVersion("the posts changed; reload")
                text = "approve"
            else:
                text = {"approve": f"approve {network}", "skip": f"skip {network}",
                        "changes": f"changes {network}: {note}"}[action]
                if action == "changes" and not note:
                    return JSONResponse({"error": "say what to change"}, status_code=400)
            await asyncio.to_thread(hub.submit, text, run_id=run_id, version=ver, network=None if network == "all" else network)
        except StaleVersion as e:
            return JSONResponse({"error": "stale", "detail": str(e)}, status_code=409)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            return JSONResponse({"error": str(e) or "bad request"}, status_code=400)
        return JSONResponse({"ok": True})

    @guard
    async def api_overview(_req: Request):
        return JSONResponse(await asyncio.to_thread(ov.overview, store, runs_dir()))

    @guard
    async def api_browser(_req: Request):
        return JSONResponse({"tasks": store.browser_tasks(50)})

    def health() -> dict:
        wa = hub.whatsapp_state()
        matrix = None
        if wa.get("qr"):
            try:
                import segno
                matrix = ["".join("1" if c else "0" for c in row) for row in segno.make(wa["qr"], error="l").matrix]
            except Exception:  # noqa: BLE001  no QR drawing is better than a broken page
                matrix = None
        import starlette
        return {
            "whatsapp": {"state": wa["state"], "qr": matrix},
            "browser_agent": "configured" if settings.browser_mcp_url else "not configured",
            "mirofish": "configured" if settings.mirofish_url else "off",
            "llm_provider": settings.llm_provider,
            "versions": {"python": platform.python_version(), "starlette": starlette.__version__},
        }

    @guard
    async def api_health(_req: Request):
        return JSONResponse(health())

    @guard
    async def api_reconnect(_req: Request):
        hub.reconnect()
        return JSONResponse({"ok": True})

    def snapshot() -> dict:
        wa = hub.whatsapp_state()
        return {"runs": store.runs(50), "posts": store.posts(limit=100), "browser": store.browser_tasks(50),
                "health": [wa["state"], bool(wa["qr"])]}

    @guard
    async def stream(req: Request):
        q = req.query_params
        last = req.headers.get("last-event-id", "")
        try:
            m, e = (int(x) for x in last.split(".")) if last else (num(req, "m", 0, 10**12), num(req, "e", 0, 10**12))
        except ValueError:
            m, e = 0, 0
        once = q.get("once") == "1"

        async def gen():
            nonlocal m, e
            seen: dict[str, str] = {}
            idle = 0.0
            yield "retry: 3000\n\n"
            while True:
                if await req.is_disconnected():
                    return
                msgs = await asyncio.to_thread(store.messages, m, 200)
                evs = await asyncio.to_thread(store.events, e, None, None, None, 200)
                snap = await asyncio.to_thread(snapshot)
                out = []
                for x in msgs:
                    m = max(m, x["id"])
                    out.append(f"id: {m}.{e}\nevent: message\ndata: {json.dumps(x)}\n\n")
                for x in evs:
                    e = max(e, x["id"])
                    out.append(f"id: {m}.{e}\nevent: event\ndata: {json.dumps(x)}\n\n")
                dumps = {k: json.dumps(v, sort_keys=True, default=str) for k, v in snap.items()}
                changed = [k for k, d in dumps.items() if k in seen and seen[k] != d]
                seen.update(dumps)
                if changed:
                    out.append(f"id: {m}.{e}\nevent: refresh\ndata: {json.dumps(changed)}\n\n")
                if out:
                    idle = 0.0
                    yield "".join(out)
                else:
                    idle += POLL_S
                    if idle >= HEARTBEAT_S:
                        idle = 0.0
                        yield ": heartbeat\n\n"
                if once:
                    return
                await asyncio.sleep(POLL_S)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    routes = [
        Route("/healthz", healthz),
        Route("/", index),
        Route("/login", login_page, methods=["GET"]),
        Route("/login", login, methods=["POST"]),
        Route("/logout", logout, methods=["POST"]),
        Route("/api/messages", api_messages, methods=["GET"]),
        Route("/api/messages", api_send, methods=["POST"]),
        Route("/api/runs", api_runs),
        Route("/api/events", api_events),
        Route("/api/posts", api_posts),
        Route("/api/posts/{run_id}/{network}/{action}", api_post_action, methods=["POST"]),
        Route("/api/overview", api_overview),
        Route("/api/browser", api_browser),
        Route("/api/health", api_health),
        Route("/api/whatsapp/reconnect", api_reconnect, methods=["POST"]),
        Route("/api/stream", stream),
        Mount("/static", StaticFiles(directory=STATIC), name="static"),
    ]
    return Starlette(routes=routes, middleware=[Middleware(SecurityHeaders)])
