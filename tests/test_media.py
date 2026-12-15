"""Media finder + Dev.to update. All HTTP mocked (httpx.MockTransport / monkeypatch), no network."""

from __future__ import annotations

import httpx
import pytest

from agents.tools import crosspost_tool, media_tool
from contracts import Draft, MediaItem, Outline, Section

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


def test_imgflip_search_matches_template_names_only_and_has_no_fixed_fallback(monkeypatch):
    monkeypatch.delenv("GIPHY_API_KEY", raising=False)

    def handler(req):
        if req.url.path == "/caption_image":
            raise AssertionError("search never captions")
        return httpx.Response(200, json={"data": {"memes": [
            {"id": "2", "name": "Drake Hotline Bling", "url": "https://i.imgflip.com/drake.jpg"},
            {"id": "3", "name": "Two Buttons", "url": "https://i.imgflip.com/tb.jpg"}]}})

    items = _find(monkeypatch, handler, ["drake hotline"], kinds=("meme",), per_kind=1)
    assert [i.url for i in items] == ["https://i.imgflip.com/drake.jpg"] and items[0].template == "Drake Hotline Bling"
    assert _find(monkeypatch, handler, ["quantum physics"], kinds=("meme",), per_kind=2) == []  # no popular-template fallback


def test_find_media_pages_and_excludes(monkeypatch):
    seen: list[dict] = []

    def handler(req):
        seen.append(dict(req.url.params))
        hits = [{"id": f"a{i}", "title": "t", "license": "cc0", "creator": "c"} for i in range(3)]
        return httpx.Response(200, json={"results": hits})

    skip = "https://api.openverse.org/v1/images/a0/thumb/"
    items = _find(monkeypatch, handler, ["python"], kinds=("photo",), per_kind=2, attempt=2, exclude={skip})
    assert seen[0]["page"] == "3"
    assert [i.url for i in items] == [f"https://api.openverse.org/v1/images/a{i}/thumb/" for i in (1, 2)]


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


# ---- feedback routing without an LLM ----
@pytest.mark.parametrize("text,target", [
    ("change the photos", "media"),
    ("the pictures are not relevant", "media"),
    ("the pictures are not relevant make sure the pictures are relevant", "media"),
    ("different meme", "media"),
    ("new cover image", "media"),
    ("make the intro shorter", "text"),
    ("picture a calmer opening, the reader is tired", "text"),
    ("write about X instead", "topic"),
    ("write about how python works and how to get started with python not about python interpreters", "topic"),
    ("shorten it and change the cover", "text_and_media"),
])
def test_keyword_route(text, target):
    from agents.feedback import keyword_route

    assert keyword_route(text).target == target


def test_route_feedback_falls_back_to_keywords_when_llm_is_down(monkeypatch):
    from agents import feedback
    from agents.utils.call_llm import LLMUnavailable

    def down(*a, **k):
        raise LLMUnavailable("down")

    monkeypatch.setattr(feedback.call_llm, "invoke_json", down)
    r = feedback.route_feedback("change the photos", session_id="t")
    assert r.target == "media" and r.media_request == "change the photos"


def test_route_feedback_uses_the_llm_answer(monkeypatch):
    from agents import feedback
    from contracts import FeedbackRoute

    monkeypatch.setattr(feedback.call_llm, "invoke_json", lambda *a, **k: FeedbackRoute(target="topic"))
    r = feedback.route_feedback("something odd", session_id="t")
    assert r.target == "topic" and r.topic == "something odd"


# ---- picture choice and queries ----
def _item(alt, i=0):
    return MediaItem(kind="photo", url=f"https://api.openverse.org/v1/images/{alt.replace(' ', '')}{i}/thumb/", alt=alt)


def test_no_llm_only_pictures_sharing_a_word_with_the_section(monkeypatch):
    from nodes import media_node

    monkeypatch.setattr(media_node.call_llm, "invoke_json", lambda *a, **k: (_ for _ in ()).throw(media_node.LLMUnavailable("down")))
    slots = ["Python bytecode compiler", "Cooking pasta"]
    got = media_node.pick_for_slots(slots, [_item("traffic jam on a road"), _item("python snake")], "t")
    assert [g.alt if g else None for g in got] == ["python snake", None]


def test_llm_may_choose_no_picture_and_bad_indexes_are_ignored(monkeypatch):
    from nodes import media_node

    r = media_node._Picks(picks=[media_node._Pick(slot=0, candidate=None), media_node._Pick(slot=1, candidate=7),
                                 media_node._Pick(slot=2, candidate=0), media_node._Pick(slot=3, candidate=0)])
    monkeypatch.setattr(media_node.call_llm, "invoke_json", lambda *a, **k: r)
    got = media_node.pick_for_slots(["a", "b", "c", "d"], [_item("one")], "t")
    assert [bool(g) for g in got] == [False, False, True, False]


def test_queries_drop_words_the_post_never_mentions(monkeypatch):
    from nodes import media_node

    monkeypatch.setattr(media_node.call_llm, "invoke_json", lambda *a, **k: media_node._Queries(queries=["traffic jam", "python snake", "robot"]))
    state = {"draft": Draft(title="How Python works", slug="s", markdown="## Bytecode\n\nPython compiles files."),
             "outline": Outline(title="t", slug="s", keyword="python", media_queries=["decision"], sections=[Section(heading="x")])}
    qs = media_node.make_queries(state, state["draft"].markdown)
    assert "traffic jam" not in qs and "robot" not in qs and "decision" not in qs and "python snake" in qs


def test_no_copyable_examples_in_prompts():
    from pathlib import Path

    text = " ".join(p.read_text().lower() for p in (Path(media_tool.__file__).parents[1] / "prompts").glob("*.md"))
    assert "traffic jam" not in text and "robot thinking" not in text
