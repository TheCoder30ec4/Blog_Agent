"""Scrub secrets from text before it is stored or logged."""

from __future__ import annotations

import re
from dataclasses import fields

import os

from dotenv import dotenv_values

from agents.utils.settings import Settings, _env_file, get_settings

__all__ = ["redact"]

_PATTERNS = [
    (re.compile(r"(?i)\b((?:api[_-]?)?key=)[^&\s\"'<>]+"), r"\1***"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer ***"),
    (re.compile(r"\bjev_[A-Za-z0-9_-]+"), "***"),
]


def _secrets(s: Settings) -> list[str]:
    vals = {getattr(s, f.name) for f in fields(s) if f.metadata["secret"]}
    return sorted((v for v in vals if len(v) >= 6), key=len, reverse=True)


def _env_secrets() -> list[str]:
    """Fallback when settings fail to load: secret values straight from the env and .env file."""
    vals: dict[str, str] = {}
    try:
        if (path := _env_file()) is not None:
            vals = {k.strip(): (v or "").strip() for k, v in dotenv_values(path).items() if k}
    except Exception:  # noqa: BLE001  unreadable .env: the process env and patterns still apply
        pass
    vals.update(os.environ)
    names = {f.metadata["env"] for f in fields(Settings) if f.metadata["secret"]}
    got = {vals.get(n, "").strip() for n in names}
    return sorted((v for v in got if len(v) >= 6), key=len, reverse=True)


def redact(text: str, settings: Settings | None = None) -> str:
    """Replace exact secret setting values (len >= 6), key= values, Bearer and jev_ tokens with ***."""
    if not text:
        return text
    try:
        secrets = _secrets(settings or get_settings())
    except Exception:  # noqa: BLE001  any settings failure
        secrets = _env_secrets()
    for v in secrets:
        text = text.replace(v, "***")
    for rx, sub in _PATTERNS:
        text = rx.sub(sub, text)
    return text
