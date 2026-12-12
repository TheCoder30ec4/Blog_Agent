"""Env-driven settings. Secrets never appear in repr()."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]


def _s(env: str, default: str = "", *, secret: bool = False):
    return field(default=default, metadata={"env": env, "secret": secret})


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = _s("LLM_BASE_URL")
    llm_api_key: str = _s("LLM_API_KEY", secret=True)
    llm_model: str = _s("LLM_MODEL", "qwen3.5:4b")
    llm_fallback_model: str = _s("LLM_FALLBACK_MODEL", "gemma4:e2b")
    cf_access_client_id: str = _s("CF_ACCESS_CLIENT_ID", secret=True)
    cf_access_client_secret: str = _s("CF_ACCESS_CLIENT_SECRET", secret=True)
    github_token: str = _s("GITHUB_TOKEN", secret=True)
    website_mcp_url: str = _s("WEBSITE_MCP_URL")
    website_mcp_api_token: str = _s("WEBSITE_MCP_API_TOKEN", secret=True)
    site_base_url: str = _s("SITE_BASE_URL", "https://ch-varun.xyz")
    whatsapp_owner_number: str = _s("WHATSAPP_OWNER_NUMBER", secret=True)
    devto_api_key: str = _s("DEVTO_API_KEY", secret=True)
    hashnode_token: str = _s("HASHNODE_TOKEN", secret=True)
    hashnode_publication_id: str = _s("HASHNODE_PUBLICATION_ID")
    giphy_api_key: str = _s("GIPHY_API_KEY", secret=True)
    imgflip_user: str = _s("IMGFLIP_USER")
    imgflip_api_key: str = _s("IMGFLIP_API_KEY", secret=True)
    unsplash_access_key: str = _s("UNSPLASH_ACCESS_KEY", secret=True)
    imgflip_pass: str = _s("IMGFLIP_PASS", secret=True)

    def redact(self) -> dict[str, str]:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = ("<set>" if v else "<unset>") if f.metadata["secret"] else v
        return out

    def __repr__(self) -> str:
        return "Settings(" + ", ".join(f"{k}={v!r}" for k, v in self.redact().items()) + ")"

    __str__ = __repr__


def _env_file() -> Path | None:
    for p in (os.environ.get("BLOG_AGENT_ENV"), Path.cwd() / ".env", REPO_ROOT / ".env"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def load_settings() -> Settings:
    """Process env wins over the .env file. Keys in the file are stripped (`KEY =v`)."""
    vals: dict[str, str] = {}
    if (path := _env_file()) is not None:
        vals = {k.strip(): (v or "").strip() for k, v in dotenv_values(path).items() if k}
    vals.update(os.environ)
    kw = {}
    for f in fields(Settings):
        v = vals.get(f.metadata["env"], "").strip()
        if v:
            kw[f.name] = v
    return Settings(**kw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
