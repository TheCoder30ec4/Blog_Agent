"""Publish tools: MCP guard, cross-post, preview. No network."""

from __future__ import annotations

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
    client.call_tool("create_blog", {"blog": {"slug": "s", "title": "t", "published": True}})
    assert fake_mcp.calls[1][1]["blog"]["published"] is False


def test_update_never_publishes(client, fake_mcp):
    client.call_tool("update_blog", {"ref": "a", "changes": {"title": "t", "published": False}})
    assert "published" not in fake_mcp.calls[0][1]["changes"]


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
    assert fake_mcp.names == ["publish_blog", "refresh_sitemap"]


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
