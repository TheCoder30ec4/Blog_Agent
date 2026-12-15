from __future__ import annotations

import json
from typing import ClassVar

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agents.utils import call_llm
from agents.utils.call_llm import LLMUnavailable, complete, get_model, invoke_json
from agents.utils.settings import Settings, get_settings
from contracts import BlogState, Critique, Draft  # noqa: F401


# ------------------------------------------------------------------ mock gateway
def _sse(content: str, model: str) -> str:
    def ev(d):
        return f"data: {json.dumps(d)}\n\n"

    base = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model}
    out = ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}]})
    out += ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    out += ev({**base, "choices": [],
               "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
    return out + "data: [DONE]\n\n"


class Gateway:
    """script[model] = list of str (ok content) or int (HTTP status, optionally (status, code))."""

    def __init__(self, script: dict[str, list]):
        self.script = script
        self.requests: list[httpx.Request] = []
        self.models: list[str] = []

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, req: httpx.Request) -> httpx.Response:
        model = json.loads(req.content)["model"]
        self.requests.append(req)
        self.models.append(model)
        item = self.script[model].pop(0)
        rid = {"x-request-id": f"rid-{len(self.models)}"}
        if isinstance(item, str):
            return httpx.Response(200, headers={**rid, "content-type": "text/event-stream"},
                                  content=_sse(item, model))
        status, code = item if isinstance(item, tuple) else (item, "x")
        err = {"error": {"message": "boom", "type": "t", "code": code}}
        return httpx.Response(status, headers=rid, json=err)


Q, G = "qwen3.5:4b", "gemma4:e2b"


def _complete(gw: Gateway, **kw):
    return complete("hi", http_client=gw.client(), **kw)


# ---------------------------------------------------------------------- fallback
def test_5xx_retried_then_fallback():
    gw = Gateway({Q: [500, 502, 503], G: ["from gemma"]})
    assert _complete(gw) == "from gemma"
    assert gw.models == [Q, Q, Q, G]


def test_5xx_retry_recovers_without_fallback():
    gw = Gateway({Q: [500, "ok now"], G: []})
    assert _complete(gw) == "ok now"
    assert gw.models == [Q, Q]


@pytest.mark.parametrize("status", [400, 401, 403])
def test_4xx_not_retried_and_fails_fast(status):
    gw = Gateway({Q: [(status, "invalid")], G: ["never"]})
    with pytest.raises(openai.APIStatusError):
        _complete(gw)
    assert gw.models == [Q]


def test_403_model_not_allowed_falls_back():
    gw = Gateway({Q: [(403, "model_not_allowed")], G: ["gemma ok"]})
    assert _complete(gw) == "gemma ok"
    assert gw.models == [Q, G]


def test_empty_content_falls_back():
    gw = Gateway({Q: [""], G: ["gemma ok"]})
    assert _complete(gw) == "gemma ok"
    assert gw.models == [Q, G]


def test_both_fail_raises_llm_unavailable():
    gw = Gateway({Q: [500, 500, 500], G: [500, 500, 500]})
    with pytest.raises(LLMUnavailable):
        _complete(gw)


class Thing(BaseModel):
    a: int


def test_invalid_json_repaired_once_then_falls_back():
    gw = Gateway({Q: ["not json", "still not"], G: ['```json\n{"a": 7}\n```']})
    out = invoke_json("give a", Thing, http_client=gw.client())
    assert out == Thing(a=7)
    assert gw.models == [Q, Q, G]  # one repair retry on primary, then fallback


def test_json_repair_succeeds_on_primary_and_strips_think():
    gw = Gateway({Q: ["nope", '<think>hmm</think>{"a": 1}'], G: []})
    assert invoke_json("x", Thing, http_client=gw.client()) == Thing(a=1)
    assert gw.models == [Q, Q]


def test_invoke_json_all_bad_raises():
    gw = Gateway({Q: ["x", "x"], G: ["y", "y"]})
    with pytest.raises(LLMUnavailable):
        invoke_json("x", Thing, http_client=gw.client())


def test_get_model_falls_back_via_chat_model_invoke():
    gw = Gateway({Q: [500, 500, 500], G: ["hello"]})
    m = get_model(http_client=gw.client())
    assert m.invoke([HumanMessage("hi")]).content == "hello"
    assert gw.models[-1] == G


def test_bind_tools_works_on_factory_model():
    from langchain_core.tools import tool

    @tool
    def ping(x: str) -> str:
        """Ping."""
        return x

    gw = Gateway({Q: [500, 500, 500], G: ["hi"]})
    m = get_model(http_client=gw.client()).bind_tools([ping])
    assert m.invoke("hello").content == "hi"
    assert json.loads(gw.requests[0].content)["tools"][0]["function"]["name"] == "ping"
    assert json.loads(gw.requests[-1].content)["tools"][0]["function"]["name"] == "ping"


# ------------------------------------------------------------- allow-list/headers
def test_non_allowed_model_rejected(monkeypatch):
    with pytest.raises(ValueError):
        get_model(model="gpt-4o")
    with pytest.raises(ValueError):
        call_llm._chat("llama3", None)
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    get_settings.cache_clear()
    with pytest.raises(ValueError):
        get_model()


def test_headers_on_every_request_and_logging(tmp_path):
    gw = Gateway({Q: [500, "ok"], G: []})
    _complete(gw, session_id="thread-42")
    assert len(gw.requests) == 2
    for r in gw.requests:
        assert r.headers["cf-access-client-id"] == "cf-id-test"
        assert r.headers["cf-access-client-secret"] == "cf-secret-test"
        assert r.headers["x-session-id"] == "thread-42"
        assert r.headers["x-end-user"] == "blog-agent"
        assert r.headers["authorization"] == "Bearer sk-test-secret"
        assert json.loads(r.content)["stream"] is True
    log = (tmp_path / "runs" / "thread-42" / "llm.jsonl").read_text()
    rows = [json.loads(line) for line in log.splitlines()]
    assert rows[0]["status"] == 500 and rows[0]["request_id"] == "rid-1"
    assert rows[1]["request_id"] == "rid-2" and rows[1]["usage"]["total_tokens"] == 5
    assert "sk-test-secret" not in log and "cf-secret-test" not in log and "hi" not in rows[1].values()


# -------------------------------------------------------------------- guards/settings
def test_safe_deep_agent_has_no_execute():
    from langchain_core.tools import tool

    from agents.utils.guards import BLOCKED_TOOLS, safe_deep_agent
    from tests.conftest import FakeChat

    @tool
    def ping(x: str) -> str:
        """Ping."""
        return x

    fake = FakeChat(script=["done"])
    agent = safe_deep_agent(model=fake, tools=[ping], system_prompt="sys", name="t")
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    bound = set(fake.bound_tool_names)
    assert "ping" in bound and "task" in bound
    assert not (bound & BLOCKED_TOOLS)


def test_guard_refuses_blocked_tool_call():
    from agents.utils.guards import GuardMiddleware

    class Req:
        tool_call: ClassVar = {"name": "execute", "id": "1", "args": {}}

    out = GuardMiddleware().wrap_tool_call(Req(), lambda r: pytest.fail("must not execute"))
    assert out.status == "error"


def test_settings_repr_hides_secrets(tmp_path, monkeypatch):
    f = tmp_path / "x.env"
    f.write_text("GITHUB_TOKEN =gh-from-file\nSITE_BASE_URL = https://example.org\n")
    monkeypatch.setenv("BLOG_AGENT_ENV", str(f))
    monkeypatch.delenv("GITHUB_TOKEN")
    get_settings.cache_clear()
    s = get_settings()
    assert s.github_token == "gh-from-file"  # 'KEY =value' spacing handled
    assert s.site_base_url == "https://example.org"
    text = repr(s) + str(s)
    for secret in ("sk-test-secret", "cf-secret-test", "cf-id-test", "gh-from-file"):
        assert secret not in text
    assert "<set>" in text and isinstance(s, Settings)


def test_contracts_roundtrip():
    c = Critique(score=8, approved=True)
    assert Critique.model_validate_json(c.model_dump_json()) == c
    with pytest.raises(ValueError):
        Critique(score=11, approved=False)
    st: BlogState = {"thread_id": "t", "errors": []}
    assert st["thread_id"] == "t"


def test_fake_llm_fixture_patches(fake_llm):
    fake_llm.say("scripted")
    assert call_llm.complete("x") == "scripted"


# ------------------------------------------------------------------------- live
@pytest.mark.live
@pytest.mark.parametrize("model", [Q, G])
def test_live_streaming_ping(model):
    chat = call_llm._chat(model, "pytest-live")
    chunks = list(chat.stream("Reply with: ok"))
    assert chunks
    assert any(getattr(c, "usage_metadata", None) for c in chunks)


def test_m2_models_and_state():
    from pydantic import ValidationError

    from contracts import Reflection, SearchResult, Section, Source, WebPage, WebResearch

    assert Source(kind="topic").url == ""
    assert WebPage(url="u").kind == "article"
    w = WebResearch(query="q", pages=[WebPage(url="u")], search_results=[SearchResult(url="u")])
    assert w.pages[0].url == "u"
    assert Reflection(critique_valid=True, route="accept").new_issues == []
    with pytest.raises(ValidationError):
        Reflection(critique_valid=True, route="bogus")
    assert Section(heading="h").tone == "serious"
    keys = BlogState.__annotations__
    for k in ("source", "web_research", "reflection", "reflection_rounds"):
        assert k in keys


def test_draft_hero_image_default():
    assert Draft(title="t", slug="s", markdown="m").hero_image == ""


# ---------------------------------------------------------------- Groq provider
OSS120, OSS20 = "openai/gpt-oss-120b", "openai/gpt-oss-20b"


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-secret")
    get_settings.cache_clear()


def test_groq_resolves_provider_and_sends_no_gateway_credentials(groq):
    gw = Gateway({OSS120: ["hi from groq"]})
    assert _complete(gw, session_id="t1") == "hi from groq"
    req = gw.requests[0]
    assert req.url.host == "api.groq.com"
    assert req.headers["authorization"] == "Bearer gsk-test-secret"
    sent = str(req.headers.raw)
    assert "cf-" not in sent.lower() and "sk-test-secret" not in sent.replace("gsk-test-secret", "")
    assert "x-session-id" not in req.headers
    assert "gsk-test-secret" not in repr(get_settings())


def test_groq_rejects_gateway_models_and_skips_feedback(groq, monkeypatch):
    with pytest.raises(ValueError):
        get_model(model=Q)
    monkeypatch.setattr(call_llm.httpx, "post", lambda *a, **k: pytest.fail("feedback sent to Groq"))
    assert call_llm.report_feedback("x") is False


def test_groq_needs_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    monkeypatch.setenv("GROQ_API_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_settings()


@pytest.mark.parametrize("header,expected", [("7", 7.0), ("9999", 60.0), ("soon", 1.0), (None, 1.0)])
def test_429_waits_retry_after_then_recovers(groq, monkeypatch, header, expected):
    waits, calls = [], []
    monkeypatch.setattr(call_llm, "_sleep", waits.append)

    def handle(req):
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": header} if header else {},
                                  json={"error": {"code": "rate_limit_exceeded", "message": "slow"}})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse("ok", OSS120))

    assert complete("hi", http_client=httpx.Client(transport=httpx.MockTransport(handle))) == "ok"
    assert waits == [expected]


def test_groq_persistent_429_and_bad_tool_call_fall_back(groq):
    gw = Gateway({OSS120: [429, 429, 429], OSS20: ["small ok"]})
    assert _complete(gw) == "small ok"
    gw = Gateway({OSS120: [(400, "tool_use_failed")] * 2, OSS20: ["small ok"]})
    assert _complete(gw) == "small ok"
    assert gw.models == [OSS120, OSS120, OSS20]


def test_non_breaking_chars_normalised(groq):
    gw = Gateway({OSS120: ["sub\u2011second\u202fsprint\u00a0now"]})
    assert _complete(gw) == "sub-second sprint now"


def test_groq_empty_reply_retried_with_low_effort_before_fallback(groq):
    gw = Gateway({OSS120: ["", "second try"], OSS20: ["never"]})
    assert _complete(gw) == "second try"
    assert gw.models == [OSS120, OSS120]
    first, second = (json.loads(r.content) for r in gw.requests)
    assert "reasoning_effort" not in first and second["reasoning_effort"] == "low"
    assert first["max_completion_tokens"] == call_llm.GROQ_MAX_TOKENS


def test_gateway_redirect_never_carries_the_cloudflare_keys():
    """Audit M1: the SDK default follows redirects and would send the CF-Access headers along."""
    from agents.utils import call_llm

    assert call_llm._no_redirects().follow_redirects is False
    assert call_llm._chat(call_llm.get_settings().llm_model, "s").http_client is call_llm._no_redirects()
