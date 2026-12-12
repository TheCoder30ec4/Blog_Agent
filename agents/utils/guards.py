"""Deep Agents guard: virtual filesystem only, no shell / real-disk tools.

`create_deep_agent` adds `execute` + filesystem tools and a general-purpose
subagent by default. `safe_deep_agent` pins a StateBackend (in-memory files) and
installs GuardMiddleware on the main agent and every subagent (including an
explicit general-purpose one, so the default un-guarded copy is never created):
the tools are hidden from the model and refused if still called.
"""

from __future__ import annotations

from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage

BLOCKED_TOOLS = frozenset({
    "execute", "shell", "bash", "terminal", "run_command", "python_repl",
    "read_text_file", "write_text_file", "delete_file", "move_file",
})


def _name(t: Any) -> str | None:
    n = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
    return n if isinstance(n, str) else None


class GuardMiddleware(AgentMiddleware):
    def __init__(self, blocked: frozenset[str] = BLOCKED_TOOLS) -> None:
        self._blocked = blocked

    def _filter(self, request):
        return request.override(tools=[t for t in request.tools if _name(t) not in self._blocked])

    def _refuse(self, request):
        n = request.tool_call["name"]
        if n in self._blocked:
            return ToolMessage(content=f"Error: {n} is not available.",
                               tool_call_id=request.tool_call["id"] or "", name=n, status="error")
        return None

    def wrap_model_call(self, request, handler):
        return handler(self._filter(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._filter(request))

    def wrap_tool_call(self, request, handler):
        return self._refuse(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refuse(request) or await handler(request)


def safe_deep_agent(
    *,
    model,
    tools,
    system_prompt,
    subagents=None,
    skills=None,
    response_format=None,
    name=None,
    **kw,
):
    """create_deep_agent with a state-only backend and the guard on every agent level."""
    for banned in ("backend", "permissions"):
        if banned in kw:
            raise ValueError(f"safe_deep_agent does not accept {banned!r}")
    mw = list(kw.pop("middleware", ()) or ())
    guard = GuardMiddleware()
    subs: list[Any] = []
    for s in subagents or []:
        if isinstance(s, dict) and "graph" not in s and "runnable" not in s:
            s = {**s, "middleware": [*s.get("middleware", []), GuardMiddleware()]}
        subs.append(s)
    if not any(isinstance(s, dict) and s.get("name") == "general-purpose" for s in subs):
        subs.append({**GENERAL_PURPOSE_SUBAGENT, "model": model, "tools": list(tools or []),
                     "middleware": [GuardMiddleware()]})
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[*mw, guard],
        subagents=subs,
        skills=skills,
        backend=StateBackend(),
        response_format=response_format,
        name=name,
        **kw,
    )
