"""No network: getaddrinfo, httpx transport and ddgs are all faked."""

import json
import socket

import httpx
import pytest

from agents.tools import web_research_tool as w
from contracts import SearchResult, Source

HTML = "<html><head><title>Hi There</title></head><body><p>" + "hello world " * 20 + "</p></body></html>"
OK = {"content-type": "text/html"}
LOCAL = {"127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "evil.test"}


@pytest.fixture(autouse=True)
def net(monkeypatch):
    def gai(host, port, *a, **k):
        ip = {"evil.test": "127.0.0.1"}.get(host, host if host in LOCAL else "93.184.216.34")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(socket, "getaddrinfo", gai)

    def use(handler):
        monkeypatch.setattr(w, "_transport", httpx.MockTransport(handler))

    use(lambda r: httpx.Response(200, text=HTML, headers=OK))
    return use


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "data:text/plain,hi",
        "http://127.0.0.1/",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest",
        "http://[::1]/",
        "http://evil.test/",
    ],
)
def test_blocked(url):
    with pytest.raises(w.UnsafeURLError):
        w.fetch(url)


def test_redirect_to_loopback_blocked(net):
    net(lambda r: httpx.Response(302, headers={"location": "http://127.0.0.1/admin"}))
    with pytest.raises(w.UnsafeURLError):
        w.fetch("https://example.com/")


def test_too_many_redirects(net):
    net(lambda r: httpx.Response(302, headers={"location": "https://example.com/n"}))
    with pytest.raises(w.UnsafeURLError):
        w.fetch("https://example.com/")


def test_size_limit(net):
    net(lambda r: httpx.Response(200, content=b"a" * (w.MAX_BYTES + 10), headers=OK))
    with pytest.raises(w.UnsafeURLError):
        w.fetch("https://example.com/big")


def test_fetch_html_and_kind():
    p = w.fetch("https://example.com/page")
    assert p.title == "Hi There" and "hello world" in p.text and p.kind == "article"
    assert w._kind("https://docs.foo.com/") == "doc"
    assert w._kind("https://foo.com/docs/x") == "doc"
    assert w._kind("https://github.com/a/b") == "readme"
    assert w._kind("https://github.com/a/b/issues") == "article"
    assert w._kind("https://twitter.com/u/status/12") == "post"
    assert w._kind("https://x.com/u") == "article"


def test_github_readme(net):
    seen = []

    def h(r):
        seen.append(str(r.url))
        return httpx.Response(200, text="# Readme body", headers={"content-type": "text/plain"})

    net(h)
    p = w.fetch("https://github.com/a/b")
    assert p.kind == "readme" and "Readme body" in p.text
    assert seen == ["https://api.github.com/repos/a/b/readme"]


def test_fxtwitter(net):
    seen = []

    def h(r):
        seen.append(str(r.url))
        body = {"tweet": {"text": "check https://docs.tool.dev/start now", "author": {"screen_name": "bob"}}}
        return httpx.Response(200, text=json.dumps(body), headers={"content-type": "application/json"})

    net(h)
    p = w.fetch("https://x.com/bob/status/99")
    assert seen == ["https://api.fxtwitter.com/bob/status/99"]
    assert p.kind == "post" and "@bob" in p.text
    assert w._links(p) == ["https://docs.tool.dev/start"]


def test_topic_dedupe_and_skip_failures(monkeypatch, net):
    def fake(q, n=5):
        return [
            SearchResult(url="https://a.com/1"),
            SearchResult(url="https://bad.com/x"),
            SearchResult(url="https://a.com/2"),
        ]

    monkeypatch.setattr(w, "search", fake)
    net(lambda r: httpx.Response(500) if r.url.host == "bad.com" else httpx.Response(200, text=HTML, headers=OK))
    res = w.research_topic(Source(kind="topic", text="foo"))
    assert [s.url for s in res.search_results] == ["https://a.com/1", "https://bad.com/x", "https://a.com/2"]
    assert [p.url for p in res.pages] == ["https://a.com/1", "https://a.com/2"]


def test_search_error_returns_empty(monkeypatch):
    import ddgs

    class Boom:
        def text(self, *a, **k):
            raise RuntimeError("down")

    monkeypatch.setattr(ddgs, "DDGS", Boom)
    assert w.search("x") == []


def test_url_source_follows_docs_links(net):
    def h(r):
        text = HTML.replace("hello", "see https://docs.tool.dev/a") if r.url.host == "example.com" else HTML
        return httpx.Response(200, text=text, headers=OK)

    net(h)
    res = w.research_topic(Source(kind="topic", url="https://example.com/post"))
    assert [p.url for p in res.pages] == ["https://example.com/post", "https://docs.tool.dev/a"]
