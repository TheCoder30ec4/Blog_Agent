"""Publish tools: MCP guard, cross-post, preview. No network."""

from __future__ import annotations

import json

import httpx
import pytest

from agents.tools import crosspost_tool, preview_tool
from agents.tools.website_mcp import ToolNotAllowed, WebsiteClient
from contracts import Draft, MediaItem, ReviewDecision, SeoReport

SECRET = "tok-SECRET-123"
DRAFT = Draft(title="Hello <b>", slug="hello", markdown="# Hi\n\ntext", meta_description="desc",
              tags=["Python", "AI/ML", "web-dev", "rust", "go", "extra"])
SEO = SeoReport(score=90)


@pytest.fixture
def client(fake_mcp):
    return WebsiteClient("http://x", SECRET, transport=fake_mcp.transport)


@pytest.mark.parametrize("name,args", [
    ("delete_item", {"kind": "blogs", "ref": "a"}),
    ("update_about", {}),
    ("create_work", {}),
    ("get_about", {}),
    ("update_settings", {}),
    ("create_experience", {}),
    ("create_testimonial", {}),
    ("publish_blog", {"ref": "a"}),
    ("list_items", {"kind": "works"}),
    ("get_item", {"kind": "works", "ref": "a"}),
    ("update_blog", {"ref": "a", "changes": {"published": True}}),
])
def test_refused(client, fake_mcp, name, args):
    with pytest.raises(ToolNotAllowed):
        client.call_tool(name, args)
    assert fake_mcp.calls == []


def test_list_forces_blog_kind(client, fake_mcp):
    fake_mcp.responses["list_items"] = {"result": [{"id": "1"}]}
    assert client.list_blogs() == [{"id": "1"}]
    assert fake_mcp.calls[0] == ("list_items", {"kind": "blogs"})


def test_get_item_non_blog_record_refused(client, fake_mcp):
    fake_mcp.responses["get_item"] = {"kind": "works", "id": "1"}
    with pytest.raises(ToolNotAllowed):
        client.get_blog("1")


def test_create_forces_draft(client, fake_mcp):
    fake_mcp.responses["create_blog"] = {"id": "b1"}
    assert client.create_blog_draft(DRAFT, SEO) == "b1"
    blog = fake_mcp.calls[0][1]["blog"]
    assert blog["published"] is False and blog["content"] == DRAFT.markdown
    client.call_tool("create_blog", {"blog": {"slug": "s", "title": "t"}})
    assert fake_mcp.calls[1][1]["blog"]["published"] is False


def test_update_requires_blog_ref_and_no_published(client, fake_mcp):
    fake_mcp.responses["get_item"] = {"id": "a", "kind": "blogs"}
    client.update_blog_draft("a", DRAFT, SEO)
    assert fake_mcp.names == ["get_item", "update_blog"]
    assert "published" not in fake_mcp.calls[1][1]["changes"]


_BAD = {
    "create_top_level_published": ("create_blog", {"blog": {"title": "t"}, "published": True}),
    "update_top_level_published": ("update_blog", {"ref": "a", "published": True, "changes": {}}),
    "update_blog_key": ("update_blog", {"ref": "a", "blog": {"published": True}}),
    "create_Published_case": ("create_blog", {"blog": {"Published": True}}),
    "create_nested_published": ("create_blog", {"blog": {"x": {"published": True}}}),
    "update_Published_case": ("update_blog", {"ref": "a", "changes": {"Published": True}}),
    "update_nested_blog": ("update_blog", {"ref": "a", "changes": {"blog": {"published": True}}}),
    "update_kind_experiences": ("update_blog", {"ref": "a", "kind": "experiences", "changes": {}}),
    "unknown_field": ("create_blog", {"blog": {"title": "t", "image": "x"}}),
    "dict_in_scalar": ("create_blog", {"blog": {"title": {"a": 1}}}),
    "list_in_title": ("create_blog", {"blog": {"title": ["a"]}}),
    "tags_not_strings": ("create_blog", {"blog": {"tags": [{"a": 1}]}}),
    "dict_ref": ("get_item", {"kind": "blogs", "ref": {"a": 1}}),
    "args_on_noarg_tool": ("get_settings", {"x": 1}),
}


@pytest.mark.parametrize("case", list(_BAD))
def test_smuggling_refused(client, fake_mcp, case):
    name, args = _BAD[case]
    with pytest.raises(ToolNotAllowed):
        client.call_tool(name, args)
    assert fake_mcp.calls == []


def test_update_blog_ref_not_a_blog(client, fake_mcp):
    fake_mcp.responses["get_item"] = {"kind": "works", "id": "w"}
    with pytest.raises(ToolNotAllowed):
        client.call_tool("update_blog", {"ref": "w", "changes": {"title": "t"}})
    fake_mcp.responses["get_item"] = {}
    with pytest.raises(ToolNotAllowed):
        client.call_tool("update_blog", {"ref": "w", "changes": {"title": "t"}})
    assert "update_blog" not in fake_mcp.names


def test_checkpoint_blocks_direct_publish(client, fake_mcp):
    with pytest.raises(ToolNotAllowed):
        client._checkpoint("publish_blog", {"ref": "a"})
    with pytest.raises(ToolNotAllowed):
        client._checkpoint("publish_blog", {"ref": "a"}, object())
    with pytest.raises(ToolNotAllowed):
        client._checkpoint("delete_item", {})
    assert fake_mcp.calls == []


@pytest.mark.parametrize("action", ["changes", "stop"])
def test_publish_requires_approve(client, fake_mcp, action):
    with pytest.raises(ToolNotAllowed):
        client.publish_approved("b1", ReviewDecision(action=action))
    with pytest.raises(ToolNotAllowed):
        client.publish_approved("b1", {"action": "approve"})  # type: ignore[arg-type]
    assert fake_mcp.calls == []


def test_publish_approved_then_sitemap(client, fake_mcp):
    fake_mcp.responses["publish_blog"] = {"url": "https://site/blog/hello"}
    assert client.publish_approved("b1", ReviewDecision(action="approve")) == "https://site/blog/hello"
    client.refresh_sitemap()
    assert fake_mcp.names == ["get_item", "publish_blog", "refresh_sitemap"]
    with pytest.raises(ToolNotAllowed):  # token is one-shot
        client._checkpoint("publish_blog", {"ref": "b1"}, object())


class FakePost:
    def __init__(self, status=200, body=None):
        self.status, self.body, self.calls = status, body or {}, []

    def __call__(self, url, **kw):
        self.calls.append((url, kw))
        return httpx.Response(self.status, json=self.body, request=httpx.Request("POST", url))


def test_devto_payload(monkeypatch):
    fp = FakePost(201, {"url": "https://dev.to/x"})
    monkeypatch.setattr(httpx, "post", fp)
    assert crosspost_tool.post_devto(DRAFT, "https://site/blog/hello", api_key=SECRET) \
        == "https://dev.to/x"
    url, kw = fp.calls[0]
    art = kw["json"]["article"]
    assert art["canonical_url"] == "https://site/blog/hello"
    assert art["tags"] == ["python", "aiml", "webdev", "rust"]
    assert kw["headers"] == {"api-key": SECRET}


def test_hashnode_payload(monkeypatch):
    fp = FakePost(200, {"data": {"publishPost": {"post": {"url": "https://h/x"}}}})
    monkeypatch.setattr(httpx, "post", fp)
    assert crosspost_tool.post_hashnode(DRAFT, "https://site/p", token=SECRET,
                                        publication_id="pub") == "https://h/x"
    inp = fp.calls[0][1]["json"]["variables"]["input"]
    assert inp["originalArticleURL"] == "https://site/p" and inp["publicationId"] == "pub"


def test_missing_keys_skip(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")

    monkeypatch.setattr(httpx, "post", boom)
    assert crosspost_tool.post_devto(DRAFT, "u", api_key=None) is None
    assert crosspost_tool.post_hashnode(DRAFT, "u", token=None, publication_id="p") is None
    assert crosspost_tool.post_hashnode(DRAFT, "u", token="t", publication_id=None) is None


def test_errors_do_not_leak_token(monkeypatch):
    monkeypatch.setattr(httpx, "post", FakePost(401, {"error": "bad"}))
    with pytest.raises(RuntimeError, match="401") as e:
        crosspost_tool.post_devto(DRAFT, "u", api_key=SECRET)
    assert SECRET not in str(e.value)
    monkeypatch.setattr(httpx, "post", FakePost(200, {"errors": [{"message": "nope"}]}))
    with pytest.raises(RuntimeError, match="nope") as e:
        crosspost_tool.post_hashnode(DRAFT, "u", token=SECRET, publication_id="p")
    assert SECRET not in str(e.value)


def test_gist_is_secret(monkeypatch):
    fp = FakePost(201, {"html_url": "https://gist.github.com/x"})
    monkeypatch.setattr(httpx, "post", fp)
    media = [MediaItem(kind="photo", url="u", credit="Jane", license="CC0")]
    assert preview_tool.create_preview(DRAFT, SEO, media, "t1", token=SECRET) \
        == "https://gist.github.com/x"
    body = fp.calls[0][1]["json"]
    assert body["public"] is False
    content = body["files"]["hello.md"]["content"]
    assert "> desc" in content and "Jane" in content


@pytest.mark.parametrize("token", [None, SECRET])
def test_preview_fallback_file(monkeypatch, token):
    monkeypatch.setattr(httpx, "post", FakePost(403, {"message": "no"}))
    uri = preview_tool.create_preview(DRAFT, SEO, [], "t2", token=token)
    assert uri.startswith("file://")
    page = open(httpx.URL(uri).path).read()
    assert "&lt;b&gt;" in page and "<h1>" in page and SECRET not in page


def test_devto_default_is_unpublished(monkeypatch):
    fp = FakePost(201, {"url": "u"})
    monkeypatch.setattr(httpx, "post", fp)
    crosspost_tool.post_devto(DRAFT, "c", api_key=SECRET)
    assert fp.calls[0][1]["json"]["article"]["published"] is False


def _real_client(monkeypatch, handler):
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return WebsiteClient("http://mcp.test/", SECRET)


def _rpc_handler(call_result, sse=False):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((body.get("method"), req.headers))
        if "id" not in body:
            return httpx.Response(202)
        res = call_result if body["method"] == "tools/call" else {}
        msg = {"jsonrpc": "2.0", "id": body["id"], "result": res}
        h = {"mcp-session-id": "sess1"}
        if sse:
            return httpx.Response(200, text=f"event: message\ndata: {json.dumps(msg)}\n\n",
                                  headers={**h, "content-type": "text/event-stream"})
        return httpx.Response(200, json=msg, headers=h)

    handler.seen = seen
    return handler


@pytest.mark.parametrize("sse", [False, True])
def test_real_transport_parsing(monkeypatch, sse):
    h = _rpc_handler({"content": [{"type": "text", "text": '{"a": 1}'}]}, sse)
    c = _real_client(monkeypatch, h)
    assert c.get_settings() == {"a": 1}
    assert [m for m, _ in h.seen] == ["initialize", "notifications/initialized", "tools/call"]
    assert h.seen[-1][1]["mcp-session-id"] == "sess1"
    assert h.seen[-1][1]["authorization"] == f"Bearer {SECRET}"


def test_real_transport_structured_content(monkeypatch):
    h = _rpc_handler({"structuredContent": {"result": [{"id": "1"}]}, "content": []})
    assert _real_client(monkeypatch, h).list_blogs() == [{"id": "1"}]


def test_real_transport_is_error(monkeypatch):
    h = _rpc_handler({"isError": True, "content": [{"type": "text", "text": "boom"}]})
    with pytest.raises(RuntimeError, match="boom") as e:
        _real_client(monkeypatch, h).get_settings()
    assert SECRET not in str(e.value)


def test_preview_title_escaped():
    d = DRAFT.model_copy(update={"title": "<script>alert(1)</script>"})
    uri = preview_tool.create_preview(d, SEO, [], "t3", token=None)
    page = open(httpx.URL(uri).path).read()
    assert "<title>&lt;script&gt;" in page
    assert "<title><script>" not in page


IMG = "https://mermaid.ink/img/abc"


@pytest.mark.parametrize("url", [
    IMG, "https://api.openverse.org/x.jpg", "https://media.giphy.com/a.gif",
    "https://media3.giphy.com/a.gif", "https://i.imgflip.com/a.jpg", None,
    "https://image.pollinations.ai/prompt/x?seed=1", "https://images.unsplash.com/photo-1?w=1600",
])
def test_image_allowed(client, fake_mcp, url):
    client.call_tool("create_blog", {"blog": {"slug": "s", "title": "t", "image": url}})
    assert fake_mcp.calls[-1][1]["blog"]["image"] == url


@pytest.mark.parametrize("url", [
    "http://mermaid.ink/a", "https://evil.com/a.png", "https://u:p@mermaid.ink/a",
    "https://mermaid.ink:444/a", "https://media.giphy.com.evil.com/a", "https://x@evil.com@mermaid.ink/a",
    "https://mediaX.giphy.com/a", 5, " https://mermaid.ink/a", "https://mermaid.ink/a\n",
    "https://image.pollinations.ai.evil.com/a", "https://images.unsplash.com@evil.com/a",
    "https://evil-images.unsplash.com/a",
])
def test_image_refused(client, fake_mcp, url):
    with pytest.raises(ToolNotAllowed, match="image|invalid value"):
        client.call_tool("create_blog", {"blog": {"slug": "s", "image": url}})


def test_create_update_send_image(client, fake_mcp):
    fake_mcp.responses["create_blog"] = {"id": "b1"}
    fake_mcp.responses["get_item"] = {"id": "b1", "kind": "blogs"}
    d = DRAFT.model_copy(update={"hero_image": IMG})
    client.create_blog_draft(d, SEO)
    assert fake_mcp.calls[0][1]["blog"]["image"] == IMG
    client.update_blog_draft("b1", d, SEO)
    assert fake_mcp.calls[-1][1]["changes"]["image"] == IMG
    client.create_blog_draft(DRAFT, SEO)
    assert "image" not in fake_mcp.calls[-1][1]["blog"]


def test_devto_main_image(monkeypatch):
    fp = FakePost(201, {"url": "https://dev.to/x"})
    monkeypatch.setattr(httpx, "post", fp)
    crosspost_tool.post_devto(DRAFT.model_copy(update={"hero_image": IMG}), "https://s/b", api_key=SECRET)
    assert fp.calls[0][1]["json"]["article"]["main_image"] == IMG
    crosspost_tool.post_devto(DRAFT, "https://s/b", api_key=SECRET)
    assert "main_image" not in fp.calls[1][1]["json"]["article"]


def test_devto_update_main_image(monkeypatch):
    fp = FakePost(200, {"url": "https://dev.to/x"})
    monkeypatch.setattr(httpx, "put", fp)
    monkeypatch.setattr(crosspost_tool, "_devto_id", lambda a, k: 1)
    crosspost_tool.update_devto("1", DRAFT.model_copy(update={"hero_image": IMG}), "https://s/b", SECRET)
    assert fp.calls[0][1]["json"]["article"]["main_image"] == IMG
