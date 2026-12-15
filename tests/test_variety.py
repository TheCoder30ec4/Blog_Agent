"""Variety: memes, GIFs, formats, openings and cover styles do not repeat inside their windows. Offline."""

from __future__ import annotations

import random
import re

import httpx
import pytest

from agents import variety
from agents.tools import media_tool
from agents.utils.call_llm import LLMUnavailable
from agents.utils.store import get_store
from contracts import Draft, MediaItem, Outline, Section, StyleChoice
from nodes import media_node
from nodes.human_review_node import record_variety

TEMPLATES = [{"id": str(i), "name": f"Template {i}", "url": f"https://i.imgflip.com/t{i}.jpg", "box_count": 3 if i % 2 else 2}
             for i in range(1, 9)]
GIFS = [MediaItem(kind="gif", url=f"https://media.giphy.com/media/g{i}/giphy.gif", alt=f"python gif {i}") for i in range(12)]
MD = "## How Python runs\n\nPython compiles code.\n\n## Getting started\n\nInstall python.\n\n## Your first script\n\nRun python.\n\n## Wrap-up\n\nDone.\n"


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setenv("IMGFLIP_API_KEY", "k-test-key")
    from agents.utils.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(media_node, "meme_templates", lambda: [dict(t) for t in TEMPLATES])
    monkeypatch.setattr(media_node, "make_meme", lambda t, caps: MediaItem(
        kind="meme", url=f"https://i.imgflip.com/m{t['id']}.jpg", alt=" / ".join(caps), template=t["name"]))
    monkeypatch.setattr(media_node, "make_queries", lambda state, md, request="": ["python"])
    monkeypatch.setattr(media_node, "pick_for_slots", lambda slots, items, sid: [items[i] if i < len(items) else None for i in range(len(slots))])
    monkeypatch.setattr(media_node, "find_media", lambda q, *, exclude=frozenset(), **k: [g for g in GIFS if g.url not in exclude][:3])
    monkeypatch.setattr(media_node.cover_tool, "pick_cover", lambda t, k, seed=None, style="", **kw: (f"https://image.pollinations.ai/p?seed={seed}&s={len(style)}", ""))

    def llm(prompt, schema, **k):  # a meme model that always takes the first template offered
        name = re.search(r"<templates>\n- (.+?) \((\d) text boxes\)", prompt)
        return schema(template=name.group(1), captions=[f"line {i}" for i in range(int(name.group(2)))])

    monkeypatch.setattr(media_node.call_llm, "invoke_json", llm)


def _post(run_id: str, rng: random.Random):
    store = get_store()
    style = variety.pick_style(store, run_id, rng=rng)
    state = {"thread_id": run_id, "style": style,
             "draft": Draft(title="How Python works", slug="s", markdown=MD),
             "outline": Outline(title="t", slug="s", keyword="python", sections=[Section(heading="x")])}
    out = media_node.media_node(state, {})
    state |= out
    record_variety(state)
    return style, out


def test_six_posts_in_a_row_repeat_no_template_gif_style_format_or_opening(fakes):
    rng = random.Random(1)
    posts = [_post(f"run-{i}", rng) for i in range(6)]
    styles = [p[0] for p in posts]
    for i in range(len(styles) - 1):
        win = styles[i : i + 5]
        for axis in ("format", "opening", "cover_style"):
            vals = [getattr(s, axis) for s in win]
            assert len(set(vals)) == len(vals), (axis, vals)
    memes = [m.template for _, o in posts for m in o["media"] if m.kind == "meme"]
    gifs = [m.url for _, o in posts for m in o["media"] if m.kind == "gif"]
    assert len(memes) == 6 and len(set(memes)) == 6  # one meme per post, a new template every time
    assert len(gifs) == 12 and len(set(gifs)) == 12  # two GIF slots per post, none ever repeated
    assert len({o["draft"].hero_image for _, o in posts}) == 6


def test_meme_needs_a_real_answer_no_llm_no_meme(fakes, monkeypatch):
    def down(*a, **k):
        raise LLMUnavailable("down")

    monkeypatch.setattr(media_node.call_llm, "invoke_json", down)
    _, out = _post("r0", random.Random(2))
    assert not [m for m in out["media"] if m.kind == "meme"]


def test_meme_declined_or_wrong_caption_count_gives_no_meme(fakes, monkeypatch):
    for answer in (media_node._MemeChoice(), media_node._MemeChoice(template="Template 2", captions=["only one"]),
                   media_node._MemeChoice(template="Not a template", captions=["a", "b"])):
        monkeypatch.setattr(media_node.call_llm, "invoke_json", lambda *a, answer=answer, **k: answer)
        _, out = _post("r0", random.Random(2))
        assert not [m for m in out["media"] if m.kind == "meme"]


def test_no_imgflip_key_no_meme(fakes, monkeypatch):
    monkeypatch.delenv("IMGFLIP_API_KEY")
    from agents.utils.settings import get_settings

    get_settings.cache_clear()
    _, out = _post("r0", random.Random(2))
    assert not [m for m in out["media"] if m.kind == "meme"]


def test_recent_templates_are_not_offered(fakes, monkeypatch):
    seen = []
    get_store().use_media("old", "https://i.imgflip.com/x.jpg", "meme", "Template 1")
    monkeypatch.setattr(media_node.call_llm, "invoke_json", lambda p, s, **k: seen.append(p) or media_node._MemeChoice())
    _post("new", random.Random(3))
    assert "Template 1 (" not in seen[-1] and "Template 2 (" in seen[-1]


def test_meme_boxes_use_boxes_syntax_above_two(monkeypatch):
    monkeypatch.setenv("IMGFLIP_API_KEY", "k-test-key")
    from agents.utils.settings import get_settings

    get_settings.cache_clear()
    bodies = []

    def handler(req):
        bodies.append(dict(httpx.QueryParams(req.content.decode())))
        return httpx.Response(200, json={"success": True, "data": {"url": "https://i.imgflip.com/z.jpg", "page_url": "https://imgflip.com/i/z"}})

    monkeypatch.setattr(media_tool, "_transport", httpx.MockTransport(handler))
    three = media_tool.make_meme({"id": "9", "name": "Three", "box_count": 3, "url": "u"}, ["a", "b", "c"])
    two = media_tool.make_meme({"id": "8", "name": "Two", "box_count": 2, "url": "u"}, ["a", "b"])
    assert bodies[0]["boxes[2][text]"] == "c" and "text0" not in bodies[0]
    assert bodies[1]["text1"] == "b" and three.template == "Three" and two.kind == "meme"
    with pytest.raises(ValueError):
        media_tool.make_meme({"id": "9", "name": "Three", "box_count": 3, "url": "u"}, ["a", "b"])


def test_options_are_wide_enough_and_cover_styles_differ():
    assert len(variety.FORMATS) >= 8 and len(variety.OPENINGS) >= 8 and len(variety.COVER_STYLES) >= 10
    assert len(set(variety.COVER_STYLES.values())) == len(variety.COVER_STYLES)


def test_pick_style_avoids_the_window_even_with_many_posts(fakes):
    rng, store, seen = random.Random(5), get_store(), []
    for i in range(30):
        s = variety.pick_style(store, f"r{i}", rng=rng)
        for axis in ("format", "opening", "cover_style"):
            assert getattr(s, axis) not in [getattr(x, axis) for x in seen[-variety.STYLE_WINDOW :]]
        seen.append(s)


def test_style_prompt_keeps_the_honesty_rule_and_names_format_and_opening():
    s = StyleChoice(format="q-and-a", opening="analogy", cover_style="blueprint")
    txt = variety.style_prompt(s)
    assert "never claim to have run" in txt and "questions a newcomer" in txt and "everyday comparison" in txt
    assert variety.style_prompt(None) == "" and "no text" in variety.cover_art(s)


def test_cover_style_changes_on_reroll_and_new_seed_each_attempt(fakes):
    store = get_store()
    s = variety.pick_style(store, "r1", rng=random.Random(4))
    new = variety.reroll_cover(store, "r1", s, rng=random.Random(4))
    assert new.cover_style != s.cover_style and (new.format, new.opening) == (s.format, s.opening)
    from agents.tools import cover_tool

    assert len({cover_tool.seed_for("same title", n) for n in range(5)}) == 5


def test_backfill_reads_published_posts_once_and_never_raises():
    store = get_store()

    class Bad:
        def list(self, *a, **k):
            raise RuntimeError("boom")

    assert variety.backfill(store, Bad()) == 0
    store.use_media("x", "k", "photo")
    assert variety.backfill(store, Bad()) == 0  # history not empty: nothing to do
