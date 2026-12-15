"""Single LLM entry point for the whole pipeline (OpenAI-compatible: own gateway or Groq).

Rules:
- LLM_PROVIDER picks the provider; only its ALLOWED_MODELS are accepted.
  GATEWAY: qwen3.5:4b -> gemma4:e2b. GROQ: openai/gpt-oss-120b -> openai/gpt-oss-20b.
- Gateway only: CF-Access-Client-Id/Secret, X-Session-Id, X-End-User headers and /feedback.
- Retry on 5xx (exponential backoff) and 429 (Retry-After, capped), 3 tries, then fall back.
  Other 4xx fail fast, except FALLBACK_CODES (model-specific errors) which fall back.
- Fallback primary -> fallback on: exception after retries, empty output,
  invalid JSON (after one repair retry, for invoke_json). Both fail -> LLMUnavailable.
- Each call appends a JSON line (request id, usage, no prompts/secrets) to
  runs/<session_id>/llm.jsonl (base dir override: BLOG_AGENT_RUNS_DIR).

Which API to use:
- ``get_model()`` returns ``FallbackChatModel`` (a BaseChatModel). ``bind_tools`` works
  (it is a normal bind), so it is safe inside ``create_deep_agent`` / ``create_agent``.
  Fallback happens per model call, for plain and tool-bound calls alike.
- ``complete()`` and ``invoke_json()`` are helpers for non-agent calls.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import generate_from_stream
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from agents.utils.settings import get_settings

ALLOWED_MODELS = {
    "GATEWAY": frozenset({"qwen3.5:4b", "gemma4:e2b"}),
    "GROQ": frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"}),
}
# tool_use_failed / json_validate_failed: Groq rejected the model's own malformed output (400).
FALLBACK_CODES = frozenset({"model_not_allowed", "tool_use_failed", "json_validate_failed"})
MAX_RETRY_AFTER_S = 60.0
GROQ_MAX_TOKENS = 12288  # reasoning + answer; Groq's default can be used up by reasoning alone
MAX_TRIES = 3
BACKOFF_S = 1.0
_sleep = time.sleep  # patched in tests


class LLMUnavailable(Exception):
    """Primary and fallback models both failed."""


# ---------------------------------------------------------------- construction

def _is_groq() -> bool:
    return get_settings().llm_provider == "GROQ"


def _check_model(name: str) -> str:
    allowed = ALLOWED_MODELS["GROQ" if _is_groq() else "GATEWAY"]
    if name not in allowed:
        raise ValueError(f"model {name!r} not allowed; use one of {sorted(allowed)}")
    return name


def _headers(session_id: str | None) -> dict[str, str]:
    if _is_groq():
        return {}
    s = get_settings()
    return {
        "CF-Access-Client-Id": s.cf_access_client_id,
        "CF-Access-Client-Secret": s.cf_access_client_secret,
        "X-Session-Id": session_id or "no-session",
        "X-End-User": "blog-agent",
    }


@lru_cache(maxsize=1)
def _no_redirects() -> httpx.Client:
    return httpx.Client(follow_redirects=False, timeout=300)


def _chat(model: str, session_id: str | None, http_client: httpx.Client | None = None,
          effort: str | None = None) -> ChatOpenAI:
    s = get_settings()
    kw: dict[str, Any] = {}
    if _is_groq():
        kw["max_tokens"] = GROQ_MAX_TOKENS
        if effort:
            kw["reasoning_effort"] = effort
    # No redirects: the SDK default would carry the Cloudflare keys to another host.
    kw["http_client"] = http_client or _no_redirects()
    return ChatOpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key or "unset",
        model=_check_model(model),
        timeout=300,
        streaming=True,
        stream_usage=True,
        max_retries=0,  # we retry 5xx ourselves
        include_response_headers=True,  # exposes X-Request-Id
        default_headers=_headers(session_id),
        **kw,
    )


def _models(primary: str | None = None) -> list[str]:
    s = get_settings()
    p = _check_model(primary or s.llm_model)
    out = [p]
    if s.llm_fallback_model != p:
        out.append(_check_model(s.llm_fallback_model))
    return out


# --------------------------------------------------------------------- logging

def _log(session_id: str | None, rec: dict[str, Any]) -> None:
    import os

    base = Path(os.environ.get("BLOG_AGENT_RUNS_DIR", "runs"))
    d = base / (session_id or "no-session")
    d.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **rec}
    with (d / "llm.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _request_id(msg: BaseMessage, gen_info: dict | None) -> str | None:
    for src in (gen_info or {}, getattr(msg, "response_metadata", None) or {}):
        h = src.get("headers") or {}
        for k, v in h.items():
            if k.lower() == "x-request-id":
                return v
    return None


def _has_output(msg: BaseMessage) -> bool:
    return bool(_text(msg).strip()) or bool(getattr(msg, "tool_calls", None))


def _text(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c or ""


# ------------------------------------------------------------------ core chain

def _retry(fn: Callable[[], Any]) -> Any:
    for i in range(MAX_TRIES):
        try:
            return fn()
        except openai.APIStatusError as e:
            if not _transient(e) or i == MAX_TRIES - 1:
                raise
            _sleep(_wait_s(e, i))


def _transient(e: openai.APIStatusError) -> bool:
    return e.status_code >= 500 or e.status_code == 429


def _wait_s(e: openai.APIStatusError, i: int) -> float:
    """Retry-After seconds when the server gives them (capped), else exponential backoff."""
    try:
        return min(max(float(e.response.headers["retry-after"]), 0.0), MAX_RETRY_AFTER_S)
    except (KeyError, ValueError):
        return BACKOFF_S * 2**i


def _err_code(e: openai.APIStatusError) -> str | None:
    body = e.body if isinstance(e.body, dict) else {}
    body = body.get("error", body) if isinstance(body, dict) else {}
    return body.get("code") if isinstance(body, dict) else None


def _run(
    models: list[str],
    session_id: str | None,
    call: Callable[[ChatOpenAI], Any],
    message_of: Callable[[Any], tuple[BaseMessage, dict | None]],
    http_client: httpx.Client | None = None,
) -> Any:
    """Try each model in order. Returns the first result with non-empty output.

    Groq's reasoning models sometimes return nothing (all tokens spent on reasoning, or a malformed
    tool call), so each gets a second try with low reasoning effort before the next model.
    """
    last: Exception | None = None
    efforts: list[str | None] = [None, "low"] if _is_groq() else [None]
    down: set[str] = set()  # 5xx/429 already retried by _retry
    for name, effort in [(m, eff) for m in models for eff in efforts]:
        if name in down:
            continue
        t0 = time.time()
        rec: dict[str, Any] = {"model": name, **({"effort": effort} if effort else {})}
        def attempt(name=name, t0=t0, rec=rec, effort=effort):
            try:
                return call(_chat(name, session_id, http_client, effort))
            except openai.APIStatusError as e:
                _log(session_id, {**rec, "ok": False, "status": e.status_code, "code": _err_code(e),
                                  "request_id": e.request_id, "latency_s": round(time.time() - t0, 2)})
                raise

        try:
            out = _retry(attempt)
            msg, info = message_of(out)
            rec.update(request_id=_request_id(msg, info),
                       usage=getattr(msg, "usage_metadata", None),
                       latency_s=round(time.time() - t0, 2), ok=_has_output(msg))
            _log(session_id, rec)
            if _has_output(msg):
                return out
            last = LLMUnavailable(f"{name}: empty response")
        except openai.APIStatusError as e:
            if not _transient(e) and _err_code(e) not in FALLBACK_CODES:
                raise  # fail fast: 400/401/403/...
            if _transient(e):
                down.add(name)
            last = e
        except Exception as e:  # noqa: BLE001 - timeouts, connection errors -> fallback
            _log(session_id, {**rec, "ok": False, "error": type(e).__name__})
            last = e
    raise LLMUnavailable(f"all models failed ({', '.join(models)}): {last!r}") from last


def _chat_result(r: ChatResult) -> tuple[BaseMessage, dict | None]:
    g = r.generations[0]
    return g.message, g.generation_info


def _msg(m: BaseMessage) -> tuple[BaseMessage, None]:
    return m, None


class FallbackChatModel(BaseChatModel):
    """BaseChatModel facade: primary then fallback per call. bind_tools supported."""

    session_id: str | None = None
    primary: str | None = None
    http_client: Any = None

    @property
    def _llm_type(self) -> str:
        return "blog-agent-gateway"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        formatted = [convert_to_openai_tool(t) for t in tools]
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=formatted, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return _run(
            _models(self.primary), self.session_id,
            lambda c: generate_from_stream(c._stream(messages, stop=stop, run_manager=run_manager, **kwargs)),
            _chat_result, self.http_client,
        )


def get_model(
    role: str = "default",
    *,
    session_id: str | None = None,
    model: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseChatModel:
    """Chat model with primary->fallback. `role` is informational (future per-role tuning)."""
    if model is not None:
        _check_model(model)
    _check_model(get_settings().llm_model)
    return FallbackChatModel(session_id=session_id, primary=model, http_client=http_client)


# --------------------------------------------------------------------- helpers

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.DOTALL)


# gpt-oss emits non-breaking hyphens/spaces that break search, word counts and copy-paste.
_ODD_CHARS = str.maketrans({"\u2011": "-", "\u202f": " ", "\u00a0": " "})


def strip_think(text: str) -> str:
    return _THINK.sub("", text).translate(_ODD_CHARS).strip()


def _as_messages(x: str | list[BaseMessage]) -> list[BaseMessage]:
    return [HumanMessage(x)] if isinstance(x, str) else list(x)


def complete(prompt: str, *, session_id: str | None = None, system: str | None = None,
             http_client: httpx.Client | None = None) -> str:
    msgs: list[BaseMessage] = ([SystemMessage(system)] if system else []) + [HumanMessage(prompt)]
    out = _run(_models(), session_id, lambda c: c.invoke(msgs), _msg, http_client)
    return strip_think(_text(out))


def _parse_json(text: str) -> Any:
    t = _FENCE.sub("", strip_think(text).strip()).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")  # last resort: outermost object
        if i < 0 or j <= i:
            raise
        return json.loads(t[i : j + 1])


def invoke_json(
    messages_or_prompt: str | list[BaseMessage],
    schema: type[BaseModel],
    *,
    session_id: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseModel:
    """Ask for JSON matching `schema`. Per model: one try + one repair retry; then next model."""
    instr = ("Reply with ONLY a JSON object (no prose, no markdown fences) matching this JSON schema:\n"
             + json.dumps(schema.model_json_schema()))
    base = [SystemMessage(instr), *_as_messages(messages_or_prompt)]
    last: Exception | None = None
    for name in _models():
        msgs = list(base)
        for _attempt in range(2):
            try:
                out = _run([name], session_id, lambda c, m=msgs: c.invoke(m), _msg, http_client)
            except LLMUnavailable as e:
                last = e
                break  # model unusable -> next model
            text = _text(out)
            try:
                return schema.model_validate(_parse_json(text))
            except (ValueError, json.JSONDecodeError) as e:  # pydantic ValidationError is a ValueError
                last = e
                msgs = [*base, AIMessage(strip_think(text)),
                        HumanMessage(f"That was invalid ({str(e)[:300]}). Reply with ONLY the corrected JSON object.")]
        _log(session_id, {"model": name, "ok": False, "error": "invalid_json"})
    raise LLMUnavailable(f"no valid JSON from any model: {last!r}") from last


def report_feedback(message: str, *, request_id: str | None = None, kind: str = "bad_answer",
                    severity: str = "medium", session_id: str | None = None) -> bool:
    """POST {LLM_BASE_URL}/feedback (gateway only). Returns True on 2xx; never raises."""
    if kind not in {"bug", "bad_answer", "other"} or severity not in {"low", "medium", "high"}:
        raise ValueError("bad kind/severity")
    if _is_groq():
        return False
    s = get_settings()
    body = {"message": message, "request_id": request_id, "kind": kind,
            "severity": severity, "session_id": session_id}
    try:
        r = httpx.post(f"{s.llm_base_url.rstrip('/')}/feedback", json=body, timeout=30,
                       headers={**_headers(session_id), "Authorization": f"Bearer {s.llm_api_key}"})
        return r.is_success
    except httpx.HTTPError:
        return False


# ------------------------------------------------------------------------- CLI

def _smoke() -> int:
    s = get_settings()
    sid = f"smoke-{int(time.time())}"
    chat = _chat(s.llm_model, sid)
    first, usage, rid, n = "", None, None, 0
    for chunk in chat.stream("Reply with: ok"):
        n += 1
        if len(first) < 60:
            first += _text(chunk)
        usage = getattr(chunk, "usage_metadata", None) or usage
        rid = rid or _request_id(chunk, None)
    print(f"model={s.llm_model} chunks={n}")
    print(f"first_tokens={strip_think(first)[:60]!r}")
    print(f"usage={usage}")
    print(f"x-request-id={rid}")
    return 0 if n else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    raise SystemExit(_smoke() if a.smoke else ap.print_help())
