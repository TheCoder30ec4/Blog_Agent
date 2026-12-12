"""Cross-post to Dev.to and Hashnode with canonical URL back to the main site."""

from __future__ import annotations

import logging
import re

import httpx

from contracts import Draft

log = logging.getLogger(__name__)

DEVTO_URL = "https://dev.to/api/articles"
HASHNODE_URL = "https://gql.hashnode.com"
_TIMEOUT = 30.0


def _tags(tags: list[str], n: int = 4) -> list[str]:
    out: list[str] = []
    for t in tags:
        t = re.sub(r"[^a-z0-9]", "", t.lower())
        if t and t not in out:
            out.append(t)
    return out[:n]


def post_devto(draft: Draft, canonical_url: str, *, api_key: str | None,
               published: bool = False) -> str | None:
    if not api_key:
        log.info("devto: no api key, skipping")
        return None
    article = {
        "title": draft.title,
        "body_markdown": draft.markdown,
        "published": published,
        "canonical_url": canonical_url,
        "tags": _tags(draft.tags),
        "description": draft.meta_description,
    }
    r = httpx.post(DEVTO_URL, json={"article": article}, headers={"api-key": api_key},
                   timeout=_TIMEOUT)
    if r.status_code >= 400:
        raise RuntimeError(f"devto HTTP {r.status_code}: {r.text[:300]}")
    return r.json().get("url")


_MUTATION = """mutation Publish($input: PublishPostInput!) {
  publishPost(input: $input) { post { id url } }
}"""


def post_hashnode(draft: Draft, canonical_url: str, *, token: str | None,
                  publication_id: str | None) -> str | None:
    if not token or not publication_id:
        log.info("hashnode: missing token or publication id, skipping")
        return None
    inp = {
        "title": draft.title,
        "contentMarkdown": draft.markdown,
        "publicationId": publication_id,
        "originalArticleURL": canonical_url,
        "tags": [{"slug": t, "name": t} for t in _tags(draft.tags, 5)],
        "subtitle": draft.meta_description[:250],
    }
    r = httpx.post(HASHNODE_URL, json={"query": _MUTATION, "variables": {"input": inp}},
                   headers={"Authorization": token}, timeout=_TIMEOUT)
    if r.status_code >= 400:
        raise RuntimeError(f"hashnode HTTP {r.status_code}: {r.text[:300]}")
    body = r.json()
    if body.get("errors"):
        msg = "; ".join(str(e.get("message", e)) for e in body["errors"])
        raise RuntimeError(f"hashnode GraphQL error: {msg[:300]}")
    return body["data"]["publishPost"]["post"]["url"]
