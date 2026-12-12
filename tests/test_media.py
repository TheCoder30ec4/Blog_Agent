"""Media finder + Dev.to update. All HTTP mocked (httpx.MockTransport / monkeypatch), no network."""

from __future__ import annotations

import httpx
import pytest

from agents.tools import crosspost_tool, media_tool
from contracts import Draft

DRAFT = Draft(title="Auth flow", slug="auth", markdown="# Auth", meta_description="desc",
              tags=["Python", "AI/ML", "web-dev", "rust", "go"])


def _find(monkeypatch, handler, *a, **k):
    monkeypatch.setattr(media_tool, "_transport", httpx.MockTransport(handler))
    return media_tool.find_media(*a, **k)


def test_keywords_drop_generic_and_cap_phrases():
    kw = media_tool.keywords("Diagram of the authentication flow architecture for OAuth token refresh")
    assert kw == ["authentication flow oauth", "authentication flow", "authentication"]
    assert media_tool.keywords("diagram flowchart architecture") == []


def test_long_query_falls_back_to_keywords(monkeypatch):
    monkeypatch.delenv("GIPHY_API_KEY", raising=False)
    seen: list[str] = []

    def handler(req):
        q = req.url.params["q"]
        seen.append(q)
        if q != "authentication":  # only the single-word keyword matches
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"results": [
            {"id": "abc-123", "license": "by", "license_version": "2.0", "creator": "Jane",
             "title": "Lock", "foreign_landing_url": "https://src.example/lock"}]})

    items = _find(monkeypatch, handler,
                  ["Diagram of the authentication flow architecture for OAuth token refresh"],
                  kinds=("photo",), per_kind=2)
    assert seen == ["Diagram of the authentication flow architecture for OAuth token refresh",
                    "authentication flow oauth", "authentication flow", "authentication"]
    assert [i.kind for i in items] == ["photo"]


def test_openverse_thumb_url_and_credit(monkeypatch):
    def handler(req):
        return httpx.Response(200, json={"results": [
            {"id": "../evil", "license": "by", "license_version": "2.0"},  # bad id: dropped
            {"id": "abc-123", "license": "by", "license_version": "2.0", "creator": "Jane",
             "title": "A cat", "foreign_landing_url": "https://src.example/cat"}]})

    items = _find(monkeypatch, handler, ["cat"], kinds=("photo",), per_kind=2)
    assert len(items) == 1
    it = items[0]
    assert it.url == "https://api.openverse.org/v1/images/abc-123/thumb/"
    assert it.credit == "Jane via Openverse" and it.license == "CC BY 2.0"
    assert it.source == "https://src.example/cat" and it.alt == "A cat"


def test_giphy_query_truncated_and_fixed_height(monkeypatch):
    monkeypatch.setenv("GIPHY_API_KEY", "giphy-test")
    sent: list[dict] = []

    def handler(req):
        sent.append(dict(req.url.params))
        return httpx.Response(200, json={"data": [
            {"title": "dance", "images": {"fixed_height": {"url": "https://media3.giphy.com/d.gif"}}},
            {"title": "x", "images": {"fixed_height": {"url": "https://evil.example/x.gif"}}}]})

    q = "sunset " * 10  # 70 chars
    items = _find(monkeypatch, handler, [q], kinds=("gif",), per_kind=2)
    assert sent[0]["q"] == q[:50] and len(sent[0]["q"]) == 50
    assert sent[0]["api_key"] == "giphy-test"
    assert [i.url for i in items] == ["https://media3.giphy.com/d.gif"]  # evil host dropped


@pytest.mark.parametrize("url,ok", [
    ("https://media.giphy.com/a.gif", True),
    ("https://media2.giphy.com/a.gif", True),
    ("https://i.imgflip.com/a.jpg", True),
    ("https://api.openverse.org/v1/images/x/thumb/", True),
    ("https://mermaid.ink/img/x", True),
    ("http://i.imgflip.com/a.jpg", False),
    ("https://giphy.com.evil.example/a.gif", False),
    ("https://api.openverse.org@evil.example/x", False),
    ("https://img.example/cat.jpg", False),
])
def test_host_allowlist(url, ok):
    assert media_tool._allowed(url) is ok


def test_imgflip_bearer_caption_and_fallback_template(monkeypatch):
    monkeypatch.setenv("IMGFLIP_API_KEY", "imgflip-test-key")
    monkeypatch.delenv("GIPHY_API_KEY", raising=False)
    memes = {"data": {"memes": [
        {"id": "1", "name": "Two Buttons", "url": "https://i.imgflip.com/tb.jpg"},
        {"id": "2", "name": "Drake Hotline Bling", "url": "https://i.imgflip.com/drake.jpg"},
        {"id": "3", "name": "Distracted Boyfriend", "url": "https://i.imgflip.com/db.jpg"},
        {"id": "4", "name": "Expanding Brain", "url": "https://i.imgflip.com/eb.jpg"},
    ]}}
    captions: list[httpx.Request] = []

    def handler(req):
        if req.url.path == "/get_memes":
            return httpx.Response(200, json=memes)
        if req.url.path == "/caption_image":
            captions.append(req)
            tid = dict(httpx.QueryParams(req.content.decode()))["template_id"]
            return httpx.Response(200, json={"success": True, "data": {
                "url": f"https://i.imgflip.com/cap{tid}.jpg", "page_url": "https://imgflip.com/i/x"}})
        raise AssertionError(req.url)

    items = _find(monkeypatch, handler, ["quantum physics"], kinds=("meme",), per_kind=2)
    assert [c.headers["authorization"] for c in captions] == ["Bearer imgflip-test-key"] * 2
    assert all("imgflip-test-key" not in str(c.url) for c in captions)
    body = dict(httpx.QueryParams(captions[0].content.decode()))
    assert body["text0"] == "quantum" and body["text1"] == "physics"
    assert [i.url for i in items] == ["https://i.imgflip.com/cap2.jpg", "https://i.imgflip.com/cap3.jpg"]
    assert "Drake" in items[0].alt


def test_imgflip_without_key_returns_uncaptioned_template(monkeypatch):
    monkeypatch.delenv("IMGFLIP_API_KEY", raising=False)
    monkeypatch.delenv("GIPHY_API_KEY", raising=False)

    def handler(req):
        if req.url.path == "/caption_image":
            raise AssertionError("no caption without key")
        return httpx.Response(200, json={"data": {"memes": [
            {"id": "2", "name": "Drake Hotline Bling", "url": "https://i.imgflip.com/drake.jpg"}]}})

    items = _find(monkeypatch, handler, ["drake hotline"], kinds=("meme",), per_kind=1)
    assert [i.url for i in items] == ["https://i.imgflip.com/drake.jpg"]


def test_update_devto_resolves_url_and_puts_payload(monkeypatch):
    listing = {1: [{"id": 555, "url": "https://dev.to/chad/other"},
                   {"id": 42, "url": "https://dev.to/chad/auth-flow-abc"}], 2: []}
    gets: list[dict] = []
    puts: list[tuple[str, dict, dict]] = []

    def fake_get(url, params, headers, timeout):
        gets.append({"url": url, "headers": headers, **params})
        return httpx.Response(200, json=listing[params["page"]], request=httpx.Request("GET", url))

    def fake_put(url, json, headers, timeout):
        puts.append((url, json, headers))
        return httpx.Response(200, json={"url": "https://dev.to/chad/auth-flow-abc"},
                              request=httpx.Request("PUT", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "put", fake_put)
    out = crosspost_tool.update_devto("https://dev.to/chad/auth-flow-abc/", DRAFT,
                                      "https://site/blog/auth", "k-test")
    assert out == "https://dev.to/chad/auth-flow-abc"
    assert gets[0]["headers"] == {"api-key": "k-test"} and gets[0]["url"].endswith("/me/all")
    url, payload, headers = puts[0]
    assert url == "https://dev.to/api/articles/42" and headers == {"api-key": "k-test"}
    art = payload["article"]
    assert set(art) == {"title", "body_markdown", "description", "tags", "canonical_url"}
    assert art["canonical_url"] == "https://site/blog/auth" and art["title"] == "Auth flow"
    assert art["tags"] == ["python", "aiml", "webdev", "rust"]


def test_update_devto_numeric_id_skips_lookup_and_no_key_skips_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")

    monkeypatch.setattr(httpx, "get", boom)
    monkeypatch.setattr(httpx, "put", boom)
    assert crosspost_tool.update_devto("1", DRAFT, "c", None) is None
    seen = []
    monkeypatch.setattr(httpx, "put", lambda url, **k: seen.append(url) or httpx.Response(
        200, json={"url": "u"}, request=httpx.Request("PUT", url)))
    assert crosspost_tool.update_devto("77", DRAFT, "c", "k") == "u"
    assert seen == ["https://dev.to/api/articles/77"]


def test_update_devto_unknown_url_and_bad_ref(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(
        200, json=[], request=httpx.Request("GET", url)))
    with pytest.raises(RuntimeError, match="not found"):
        crosspost_tool.update_devto("https://dev.to/chad/missing", DRAFT, "c", "k")
    with pytest.raises(ValueError):
        crosspost_tool.update_devto("https://evil.example/x", DRAFT, "c", "k")
