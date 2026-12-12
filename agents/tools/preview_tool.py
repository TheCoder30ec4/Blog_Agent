"""Preview for review: secret GitHub gist, falling back to a local HTML file."""

from __future__ import annotations

import html
import logging
from pathlib import Path

import httpx
import markdown as md

from contracts import Draft, MediaItem, SeoReport

log = logging.getLogger(__name__)

GISTS_URL = "https://api.github.com/gists"
_CSS = ("body{max-width:760px;margin:2rem auto;padding:0 1rem;font:16px/1.6 system-ui,sans-serif}"
        "pre{background:#f4f4f4;padding:.8rem;overflow:auto}img{max-width:100%}"
        "blockquote{color:#555;border-left:3px solid #ccc;margin-left:0;padding-left:1rem}")


def _body(draft: Draft, seo: SeoReport, media: list[MediaItem]) -> str:
    meta = draft.meta_description or seo.meta_description
    parts = [f"# {draft.title}", ""]
    if meta:
        parts += [f"> {meta}", ""]
    parts.append(draft.markdown)
    credits = [m for m in media if m.credit]
    if credits:
        parts += ["", "---", "Media credits:"]
        parts += [f"- {m.credit}" + (f" ({m.license})" if m.license else "")
                  + (f" - {m.source}" if m.source else "") for m in credits]
    return "\n".join(parts) + "\n"


def _runs_dir() -> Path:
    from agents.utils.settings import REPO_ROOT

    import os

    return Path(os.environ.get("BLOG_AGENT_RUNS_DIR") or REPO_ROOT / "runs")


def create_preview(draft: Draft, seo: SeoReport, media: list[MediaItem], thread_id: str, *,
                   token: str | None) -> str:
    text = _body(draft, seo, media)
    if token:
        try:
            r = httpx.post(
                GISTS_URL,
                headers={"Authorization": f"Bearer {token}",
                         "Accept": "application/vnd.github+json"},
                json={"description": f"Draft preview: {draft.title}"[:200], "public": False,
                      "files": {f"{draft.slug or 'draft'}.md": {"content": text}}},
                timeout=30.0,
            )
            r.raise_for_status()
            return r.json()["html_url"]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            log.warning("gist preview failed (%s), using local html", type(e).__name__)
    else:
        log.info("no github token, using local html preview")
    out = _runs_dir() / thread_id / "preview.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    page = (f"<!doctype html><meta charset=utf-8><title>{html.escape(draft.title)}</title>"
            f"<style>{_CSS}</style>{md.markdown(text, extensions=['fenced_code', 'tables'])}")
    out.write_text(page, encoding="utf-8")
    return out.resolve().as_uri()
