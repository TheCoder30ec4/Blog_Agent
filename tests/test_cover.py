from __future__ import annotations

import httpx

from agents.tools import cover_tool
from agents.utils.settings import Settings


def test_prompt_sanitized():
    p = cover_tool.illustration_prompt("Hi! <b>RAG</b> & \"agents\"" + "x" * 300, ["a/b", "c", "d"])
    assert len(p) <= 200 and p.startswith("editorial illustration, ")
    assert p.endswith("no text, no letters, no logos")
    assert all(ch.isalnum() or ch in " ," for ch in p)


def test_pollinations_ok_and_fail(monkeypatch):
    img = httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "image/jpeg"}))
    monkeypatch.setattr(cover_tool, "_transport", img)
    assert cover_tool.ai_illustration_url("a b, c", 7) == (
        "https://image.pollinations.ai/prompt/a%20b%2C%20c?width=1600&height=900&nologo=true&seed=7&model=flux")
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(lambda r: httpx.Response(500)))
    assert cover_tool.ai_illustration_url("x", 1) == ""
    html = httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "text/html"}))
    monkeypatch.setattr(cover_tool, "_transport", html)
    assert cover_tool.ai_illustration_url("x", 1) == ""


def _unsplash(calls):
    def h(req):
        calls.append(req)
        if req.url.path == "/search/photos":
            return httpx.Response(200, json={"results": [{
                "urls": {"raw": "https://images.unsplash.com/photo-1?ixid=z"},
                "user": {"name": "Ann", "links": {"html": "https://unsplash.com/@ann"}},
                "links": {"download_location": "https://api.unsplash.com/photos/1/download"}}]})
        return httpx.Response(200, json={})
    return h


def test_unsplash(monkeypatch):
    calls = []
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(_unsplash(calls)))
    url, credit = cover_tool.unsplash_url(["rag", "search"], "KEY")
    assert url == "https://images.unsplash.com/photo-1?ixid=z&w=1600&h=900&fit=crop&q=80"
    assert "Photo by [Ann](https://unsplash.com/@ann?utm_source=blog_agent&utm_medium=referral)" in credit
    assert "KEY" not in credit
    assert calls[0].headers["authorization"] == "Client-ID KEY"
    assert calls[0].url.params["orientation"] == "landscape" and calls[0].url.params["per_page"] == "1"
    assert calls[1].url.path == "/photos/1/download"


def test_no_key():
    assert cover_tool.unsplash_url(["a"], "") == ("", "")


def test_pick_cover_falls_back(monkeypatch):
    un = _unsplash([])

    def h(req):
        return httpx.Response(502) if req.url.host == "image.pollinations.ai" else un(req)
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(h))
    monkeypatch.setattr(cover_tool, "get_settings", lambda: Settings(unsplash_access_key="K"))
    url, credit = cover_tool.pick_cover("T", ["k"])
    assert url.startswith("https://images.unsplash.com/") and "Unsplash" in credit
    monkeypatch.setattr(cover_tool, "get_settings", lambda: Settings())
    assert cover_tool.pick_cover("T", ["k"]) == ("", "")


def test_pick_cover_ai_first(monkeypatch):
    img = httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "image/png"}))
    monkeypatch.setattr(cover_tool, "_transport", img)
    url, credit = cover_tool.pick_cover("T", ["k"], seed=3)
    assert "seed=3" in url and credit == ""


def test_seed_clamped_into_int32(monkeypatch):
    seen = []

    def h(req):
        seen.append(int(req.url.params["seed"]))
        return httpx.Response(200, headers={"content-type": "image/jpeg"})
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(h))
    assert cover_tool.ai_illustration_url("x", 2**40 + 5) != ""
    assert cover_tool.ai_illustration_url("x", -3) != ""
    assert all(0 <= s <= 2**31 - 1 for s in seen) and len(seen) == 2


def test_free_limit_then_ok_retries_once(monkeypatch):
    waits, calls = [], []
    body = {"error": {"code": "FREE_LIMIT", "message": "Free limit reached: 1 image every 45 seconds per IP. Retry after 29s, ..."}}

    def h(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(402, json=body)
        return httpx.Response(200, headers={"content-type": "image/jpeg"})
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(h))
    monkeypatch.setattr(cover_tool, "_sleep", waits.append)
    assert cover_tool.ai_illustration_url("x", 7).startswith("https://image.pollinations.ai/")
    assert len(calls) == 2 and waits == [31]  # Retry after 29s + 2


def test_free_limit_twice_returns_empty(monkeypatch):
    waits, calls = [], []
    body = {"error": {"code": "FREE_LIMIT", "message": "no detail here"}}

    def h(req):
        calls.append(req)
        return httpx.Response(402, json=body)
    monkeypatch.setattr(cover_tool, "_transport", httpx.MockTransport(h))
    monkeypatch.setattr(cover_tool, "_sleep", waits.append)
    assert cover_tool.ai_illustration_url("x", 7) == ""
    assert len(calls) == 2 and waits == [47]  # default 45 + 2
