"""Shared fixtures. No network in non-live tests."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

TEST_ENV = {
    "LLM_BASE_URL": "http://gw.test/v1",
    "LLM_API_KEY": "sk-test-secret",
    "LLM_MODEL": "qwen3.5:4b",
    "LLM_FALLBACK_MODEL": "gemma4:e2b",
    "CF_ACCESS_CLIENT_ID": "cf-id-test",
    "CF_ACCESS_CLIENT_SECRET": "cf-secret-test",
    "GITHUB_TOKEN": "gh-secret-test",
}


def pytest_collection_modifyitems(config, items):
    if "live" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="live test: run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path, request):
    """Hermetic settings + runs dir; backoff sleeps disabled."""
    from agents.utils import call_llm
    from agents.utils.settings import get_settings

    get_settings.cache_clear()
    if "live" in request.keywords:  # real gateway: keep the real env (BLOG_AGENT_ENV / .env)
        monkeypatch.setenv("BLOG_AGENT_RUNS_DIR", str(tmp_path / "runs"))
        yield
        get_settings.cache_clear()
        return
    empty = tmp_path / "empty.env"
    empty.write_text("")
    monkeypatch.setenv("BLOG_AGENT_ENV", str(empty))
    monkeypatch.setenv("BLOG_AGENT_RUNS_DIR", str(tmp_path / "runs"))
    for k, v in TEST_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(call_llm, "_sleep", lambda s: None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _store(_env, monkeypatch, tmp_path):
    """Store lives under tmp_path; the singleton is reset so no test touches the real runs dir."""
    from agents.utils.store import reset_store

    monkeypatch.setenv("BLOG_AGENT_RUNS_DIR", str(tmp_path / "runs"))
    reset_store()
    yield
    reset_store()


class FakeChat(BaseChatModel):
    """Scripted chat model; records tools passed to bind_tools."""

    script: list[Any] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names.extend(convert_to_openai_tool(t)["function"]["name"] for t in tools)
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, Exception):
            raise item
        msg = item if isinstance(item, AIMessage) else AIMessage(content=str(item))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeLLM:
    """Handle returned by `fake_llm`. Push responses with .say(); inspect .prompts."""

    def __init__(self) -> None:
        self.script: list[Any] = []
        self.prompts: list[Any] = []

    def say(self, *items: Any) -> FakeLLM:
        self.script.extend(items)
        return self

    def _next(self) -> Any:
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, Exception):
            raise item
        return item

    def get_model(self, *a, **k):
        return FakeChat(script=self.script)

    def complete(self, prompt, *, session_id=None, system=None, **k):
        self.prompts.append(prompt)
        return str(self._next())

    def invoke_json(self, messages_or_prompt, schema: type[BaseModel], *, session_id=None, **k):
        self.prompts.append(messages_or_prompt)
        item = self._next()
        if isinstance(item, BaseModel):
            return item
        if isinstance(item, dict):
            return schema.model_validate(item)
        return schema.model_validate_json(item)


@pytest.fixture
def fake_llm(monkeypatch) -> FakeLLM:
    """Patch get_model/complete/invoke_json in call_llm and in modules that imported them."""
    from agents.utils import call_llm

    fake = FakeLLM()
    for name in ("get_model", "complete", "invoke_json"):
        orig = getattr(call_llm, name)
        for mod in list(sys.modules.values()):
            if mod and getattr(mod, "__name__", "").startswith(("agents", "nodes")) \
                    and getattr(mod, name, None) is orig:
                monkeypatch.setattr(mod, name, getattr(fake, name))
        monkeypatch.setattr(call_llm, name, getattr(fake, name))
    return fake


class FakeMCP:
    """In-memory transport for WebsiteClient: records calls, returns canned results.

    `transport(name, args) -> dict` is the callable to hand to WebsiteClient(transport=...).
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.responses: dict[str, Any] = {}

    def transport(self, name: str, args: dict) -> Any:
        self.calls.append((name, args))
        r = self.responses.get(name, {})
        return r(args) if callable(r) else r

    __call__ = transport

    @property
    def names(self) -> list[str]:
        return [n for n, _ in self.calls]


@pytest.fixture
def fake_mcp() -> FakeMCP:
    return FakeMCP()


class NullChannelFixture:
    """Records sends; replies come from `.replies` (list of reply objects / None)."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []
        self.replies: list[Any] = []

    def send_text(self, text: str) -> None:
        self.sent.append(("text", text))

    def send_document(self, path, caption: str) -> None:
        self.sent.append(("document", (path, caption)))

    def wait_for_reply(self, timeout_s: float):
        return self.replies.pop(0) if self.replies else None


@pytest.fixture
def null_channel() -> NullChannelFixture:
    return NullChannelFixture()
