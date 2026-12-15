"""Scrub secrets from text before it is stored or logged."""

from __future__ import annotations

import re
from dataclasses import fields

from agents.utils.settings import Settings, get_settings

__all__ = ["redact"]

_PATTERNS = [
    (re.compile(r"(?i)\b((?:api[_-]?)?key=)[^&\s\"'<>]+"), r"\1***"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer ***"),
    (re.compile(r"\bjev_[A-Za-z0-9_-]+"), "***"),
]


def _secrets(s: Settings) -> list[str]:
    vals = {getattr(s, f.name) for f in fields(s) if f.metadata["secret"]}
    return sorted((v for v in vals if len(v) >= 6), key=len, reverse=True)


def redact(text: str, settings: Settings | None = None) -> str:
    """Replace exact secret setting values (len >= 6), key= values, Bearer and jev_ tokens with ***."""
    if not text:
        return text
    for v in _secrets(settings or get_settings()):
        text = text.replace(v, "***")
    for rx, sub in _PATTERNS:
        text = rx.sub(sub, text)
    return text
