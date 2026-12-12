"""Deterministic SEO audit of a Draft. No LLM, stdlib only.

H1 choice: the site renders `Draft.title` as the page H1, so the markdown body must contain
ZERO H1 (one is tolerated; two or more fail). Headings may not skip a level (H2 -> H4).
"""

from __future__ import annotations

import re

from contracts import Draft, SeoCheck, SeoReport

STOP = {"a", "an", "the", "of", "to", "in", "for", "and", "on", "with", "how", "is"}
_FENCE = re.compile(r"```.*?```", re.S)
_IMG = re.compile(r"!\[([^\]]*)\]\(([^)\s]*)[^)]*\)")
_HTML_IMG = re.compile(r"<img\b[^>]*>", re.I)
_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)[^)]*\)")
_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.M)


def _prose(md: str) -> str:
    """Markdown -> plain prose (no code, images, urls, markup)."""
    t = _FENCE.sub(" ", md)
    t = _IMG.sub(" ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"^#{1,6}\s+", "", t, flags=re.M)
    t = re.sub(r"https?://\S+|`|[*_>|]", " ", t)
    return t


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def _syllables(w: str) -> int:
    w = w.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def flesch(text: str) -> float:
    """Flesch reading ease (simple syllable heuristic)."""
    ws = _words(text)
    sents = max(len([s for s in re.split(r"[.!?]+(?:\s|$)|\n\s*\n", text) if _words(s)]), 1)
    if not ws:
        return 0.0
    return 206.835 - 1.015 * (len(ws) / sents) - 84.6 * (sum(map(_syllables, ws)) / len(ws))


def audit(draft: Draft, keyword: str, *, site_base_url: str) -> SeoReport:
    kw = keyword.strip().lower()
    kw_words = [w for w in _words(kw) if w not in STOP] or _words(kw)
    md = draft.markdown
    checks: list[SeoCheck] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append(SeoCheck(name=name, passed=bool(ok), detail=detail))

    t, m = draft.title.strip(), draft.meta_description.strip()
    add("title length 50-60", 50 <= len(t) <= 60, f"{len(t)} chars")
    add("title has keyword", kw in t.lower(), t)
    add("meta length 140-160", 140 <= len(m) <= 160, f"{len(m)} chars")
    add("meta has keyword", kw in m.lower(), "")
    s = draft.slug
    add("slug format", bool(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", s)) and len(s) <= 60, s)
    slug_parts = set(s.split("-"))
    add("slug has keyword words", all(w in slug_parts for w in kw_words), f"need {kw_words}")

    heads = [(len(h), x) for h, x in _HEAD.findall(_FENCE.sub("", md))]
    h1 = sum(1 for lvl, _ in heads if lvl == 1)
    add("at most one H1", h1 <= 1, f"{h1} H1")
    prev, skipped = 1, False
    for lvl, _ in heads:
        skipped |= lvl > prev + 1
        prev = lvl
    add("no skipped heading levels", not skipped, "")

    prose = _prose(md)
    first100 = " ".join(_words(prose)[:100]).lower()
    add("keyword in first 100 words", kw in first100, "")
    add("keyword in an H2", any(lvl == 2 and kw in x.lower() for lvl, x in heads), "")

    imgs = [a for a, _ in _IMG.findall(_FENCE.sub("", md))]
    imgs += [(re.search(r'alt\s*=\s*"([^"]*)"', i) or [None, ""])[1] for i in _HTML_IMG.findall(md)]
    missing = sum(1 for a in imgs if not a.strip())
    n_img = len(re.findall(r"!\[[^\]]*\]\(\s*https?://", _FENCE.sub("", md))) + len(_HTML_IMG.findall(md))
    add("has_images", n_img >= 1, f"{n_img} image(s)")
    add("images have alt", missing == 0, f"{missing}/{len(imgs)} missing alt")

    base = site_base_url.rstrip("/").lower()
    urls = [u.lower() for u in _LINK.findall(_FENCE.sub("", md))]
    internal = [u for u in urls if u.startswith("/") or (base and u.startswith(base))]
    external = [u for u in urls if u.startswith("http") and u not in internal]
    add("internal link", bool(internal), f"{len(internal)} found")
    add("external link", bool(external), f"{len(external)} found")

    total = max(len(_words(prose)), 1)
    hits = len(re.findall(re.escape(kw), prose.lower())) if kw else 0
    dens = hits * max(len(_words(kw)), 1) / total * 100
    add("keyword density 0.5-2.5%", 0.5 <= dens <= 2.5, f"{dens:.2f}%")
    fl = flesch(prose)
    add("readability (Flesch >= 50)", fl >= 50, f"{fl:.0f}")

    score = round(100 * sum(c.passed for c in checks) / len(checks))
    return SeoReport(score=score, checks=checks, title=t, meta_description=m, slug=s, keywords=[keyword])
