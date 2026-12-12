"""Load subagent specs from the (parenthesised) files by path; build guard-safe dict specs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_DIR = Path(__file__).parent
_FILES = {  # stem -> file
    "solution_architect": "solution_architech(planing).py",
    "code_writer": "code_writing_agent(writing).py",
    "diagram": "diagram_agent(writing).py",
    "seo_optimizer": "seo_optimizing_agent(critic).py",
}


def load_module(stem: str):
    path = _DIR / _FILES[stem]
    spec = importlib.util.spec_from_file_location(f"agents.subagents._{stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_subagent(stem: str) -> dict:
    """Return a copy of subagent `stem`'s SPEC. KeyError for unknown stems."""
    return dict(load_module(stem).SPEC)


SUBAGENTS = {stem: load_subagent(stem) for stem in _FILES}


def build_subagents(stems: list[str], tools: list, model) -> list[dict]:
    """Dict specs only (never compiled graphs: those bypass the guard middleware)."""
    out = []
    for s in stems:
        spec = dict(SUBAGENTS[s])
        names = spec.pop("tool_names", [])
        spec["tools"] = [t for t in tools if getattr(t, "name", None) in names]
        spec["model"] = model
        out.append(spec)
    return out
