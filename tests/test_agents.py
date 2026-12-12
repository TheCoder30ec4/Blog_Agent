"""Agent tests: fake model only, no network."""

from __future__ import annotations

import pytest

from agents.subagents import SUBAGENTS, build_subagents, load_subagent
from agents.tools import seo_tool
from agents.tools.read_tool import make_read_tools
from agents.utils import call_llm
from agents.utils.guards import BLOCKED_TOOLS
from contracts import (
    Chapter,
    Critique,
    Draft,
    Outline,
    PocketFlowResult,
    RepoCandidate,
    ResearchBrief,
    Section,
    SeoCheck,
    SeoReport,
    TopicIdea,
)

KW = "vector search"


@pytest.fixture
def pf():
    return PocketFlowResult(
        project="demo",
        output_dir="/x",
        index_md="Demo repo https://github.com/acme/demo does vector search",
        chapters=[
            Chapter(index=1, title="Vector search core", path="1.md", content="def search(q): return index.top(q)\n" * 5,
                    mermaid=["graph TD\n A-->B"]),
            Chapter(index=2, title="Storage", path="2.md", content="Rows are stored on disk."),
        ],
    )


@pytest.fixture
def outline():
    return Outline(
        title="Vector Search Explained: A Practical Guide",
        slug="vector-search-guide",
        keyword=KW,
        sections=[
            Section(heading="How vector search works", points=["index", "query"], needs_code=True, needs_diagram=True),
            Section(heading="Storage", points=["disk"], needs_media=True),
        ],
    )


def _idea(t="T"):
    return TopicIdea(title=t, concept="c")


# ------------------------------------------------------------ subagents / tools
def test_subagents_load_from_parenthesised_files():
    assert set(SUBAGENTS) == {"solution_architect", "code_writer", "diagram", "seo_optimizer"}
    for stem in SUBAGENTS:
        s = load_subagent(stem)
        assert {"name", "description", "system_prompt", "tool_names"} <= set(s)


def test_build_subagents_are_dict_specs_with_read_tools(pf):
    subs = build_subagents(["code_writer"], make_read_tools(pf), object())
    assert isinstance(subs[0], dict) and "graph" not in subs[0] and "runnable" not in subs[0]
    assert {t.name for t in subs[0]["tools"]} == {"read_chapter", "read_chapter_lines"}


def test_read_tools_are_in_memory(pf):
    lc, rc, rl = make_read_tools(pf)
    assert "1: Vector search core" in lc.invoke({})
    assert "def search" in rc.invoke({"index": 1})
    assert rc.invoke({"index": 9}).startswith("Error")
    assert rl.invoke({"index": 1, "start_line": 1, "end_line": 1}).startswith("1: def search")


def test_diagram_validation():
    from agents.subagents import load_module

    cm = load_module("diagram").clean_mermaid
    assert cm("```mermaid\ngraph TD\n A-->B\n```") == "graph TD\n A-->B"
    assert cm("hello world\nfoo") is None


# ------------------------------------------------------------ guard: no execute bound
def test_no_blocked_tools_bound(pf, monkeypatch):
    from agents.critic_agent import build_critic_agent
    from agents.planning_agent import build_planning_agent
    from agents.research_agent import build_research_agent
    from agents.writing_agent import build_writing_agent
    from tests.conftest import FakeChat

    builders = [lambda: build_research_agent(pf), lambda: build_planning_agent(pf),
                lambda: build_writing_agent(pf), build_critic_agent]
    for build in builders:
        chat = FakeChat(script=["done"])
        monkeypatch.setattr(call_llm, "get_model", lambda *a, _c=chat, **k: _c)
        build().invoke({"messages": [{"role": "user", "content": "hi"}]})
        bound = set(chat.bound_tool_names)
        assert "task" in bound and not (bound & BLOCKED_TOOLS)


# ------------------------------------------------------------ run_* return contract models
def test_run_research(fake_llm, pf):
    brief = {"ideas": [{"title": f"I{i}", "concept": "c"} for i in range(5)],
             "chosen": {"title": "Pick", "concept": "c"}, "key_facts": ["f"]}
    fake_llm.say(brief)
    from agents.research_agent import run_research

    out = run_research(pf, RepoCandidate(name="demo", full_name="acme/demo", url="u"), session_id="t")
    assert isinstance(out, ResearchBrief) and out.chosen in out.ideas and len(out.ideas) >= 5


def test_run_planning(fake_llm, pf):
    o = {"title": "T", "slug": "My Slug!!", "keyword": "", "sections": [{"heading": "H"}]}
    fake_llm.say(o)
    from agents.planning_agent import run_planning

    brief = ResearchBrief(ideas=[_idea("Fast vector search")], chosen=_idea("Fast vector search"))
    out = run_planning(brief, pf, session_id="t")
    assert isinstance(out, Outline) and out.slug == "my-slug" and out.keyword == "Fast vector search"


def _script_writing(fake_llm, intro="Intro."):
    meta = {"meta_description": "m" * 150, "tags": ["a"]}
    fake_llm.say(
        intro,
        "Body one.", "```python\nprint(1)\n```\nexplains", "graph TD\n A-->B",
        "Body two.", "Wrap up. https://github.com/acme/demo", meta,
    )


def test_run_writing(fake_llm, pf, outline):
    _script_writing(fake_llm)
    from agents.writing_agent import run_writing

    d = run_writing(outline, pf, session_id="t")
    assert isinstance(d, Draft) and d.version == 1 and d.slug == outline.slug
    md = d.markdown
    assert md.split()[0:3] == ["Here", "is", "what"] or KW in md[:300]  # keyword forced into intro
    assert "```python" in md and "```mermaid" in md and "{{diagram:0}}" in md and "{{media:0}}" in md
    assert "## Conclusion" in md and "https://github.com/acme/demo" in md


def test_writing_revision_bumps_version_and_uses_feedback(fake_llm, pf, outline):
    _script_writing(fake_llm)
    from agents.writing_agent import run_writing

    prev = Draft(title="t", slug="s", markdown="## Storage\n\nold storage text", version=2)
    d = run_writing(outline, pf, feedback="make it punchier", previous=prev, session_id="t")
    assert d.version == 3
    assert any("make it punchier" in str(p) for p in fake_llm.prompts)
    assert any("old storage text" in str(p) for p in fake_llm.prompts)


def test_writing_uses_given_media(fake_llm, pf, outline):
    from contracts import MediaItem

    _script_writing(fake_llm)
    from agents.writing_agent import run_writing

    d = run_writing(outline, pf, media=[MediaItem(kind="photo", url="https://img/x.jpg", alt="a pic")], session_id="t")
    assert "![a pic](https://img/x.jpg)" in d.markdown and "{{media:0}}" not in d.markdown


def test_writing_falls_back_when_deep_agent_raises(fake_llm, pf, outline, monkeypatch):
    import agents.writing_agent as wa

    class Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("deep agent died")

    monkeypatch.setattr(wa, "build_writing_agent", lambda *a, **k: Boom())
    fake_llm.say("Intro.", "Body one.", "code", "not mermaid", "Body two.", "End", {"meta_description": "m"})
    d = wa.run_writing(outline, pf, session_id="t")
    assert isinstance(d, Draft)
    assert "```mermaid\ngraph TD\n A-->B" in d.markdown  # fell back to chapter's own mermaid
    assert "```\ncode\n```" in d.markdown


def test_run_critic_scores_and_reports_low(fake_llm, outline, monkeypatch):
    sent = []
    monkeypatch.setattr(call_llm, "report_feedback", lambda *a, **k: sent.append((a, k)) or True)
    from agents.critic_agent import run_critic

    d = Draft(title="t", slug="s", markdown="## A\n\ntext")
    fake_llm.say({"score": 3, "approved": True, "issues": ["thin"]})
    c = run_critic(d, outline, session_id="t")
    assert isinstance(c, Critique) and c.score == 3 and c.approved is False
    assert sent and sent[0][1]["kind"] == "bad_answer"
    sent.clear()
    fake_llm.say({"score": 8, "approved": False})
    c = run_critic(d, outline, session_id="t")
    assert c.approved is True and not sent


def test_critic_agent_has_seo_skill_seeded():
    from agents.critic_agent import SKILL_PATH, seed_files

    assert "name: seo-audit" in seed_files()[SKILL_PATH]["content"]


def test_run_seo_optimize_fixes_only_failed(fake_llm, outline):
    from agents.critic_agent import run_seo_optimize

    d = Draft(title="Short", slug="s", markdown="## Old head\n\nHello.\n\n![](http://i/x.png)", meta_description="keep me")
    rep = SeoReport(score=50, checks=[
        SeoCheck(name="title length 50-60", passed=False),
        SeoCheck(name="images have alt", passed=False),
        SeoCheck(name="meta length 140-160", passed=True),
    ])
    fake_llm.say({"title": "Vector Search Explained: A Practical Guide", "meta_description": "SHOULD NOT APPLY",
                  "headings": [{"old": "Old head", "new": "New head"}]})
    out = run_seo_optimize(d, rep, outline, session_id="t")
    assert out.title.startswith("Vector Search") and out.meta_description == "keep me"
    assert "## Old head" in out.markdown and "![vector search](" in out.markdown


# ------------------------------------------------------------ seo audit
GOOD_MD = (
    "Vector search helps you find similar items fast. It is easy to learn and fun to use. "
    "We show how it works in this short guide. Read on to see each step.\n\n"
    "## Why vector search matters\n\nIt finds results by meaning. The index is small. Queries are quick. "
    "You can start with a tiny demo and grow it later. Each part of the system has one clear job, so the "
    "code stays small and easy to read. Teams like this because they can test every part alone. See our [home](https://blog.example.com/) page.\n\n"
    "![Diagram of the index](https://img.example.com/a.png)\n\n"
    "## Next steps\n\nTry the [repo](https://github.com/acme/demo) today. Each step is small. "
    "You will get results in minutes. We keep every step short so you can follow along on a lazy afternoon. "
    "Pick one small data set, load it, and run a few test queries. Look at the top hits and ask if they make "
    "sense to you. If they do, scale up. If not, tweak the setup and try again with new data. "
    "Share what you build with the team and ask for help when stuck.\n"
)


def _good():
    return Draft(
        title="Vector Search Explained: A Practical Guide",  # 41? padded below
        slug="vector-search-guide",
        markdown=GOOD_MD,
        meta_description="Learn how vector search works, from the index to fast queries, with a small demo you can run today and extend.",
    )


def _tuned() -> Draft:
    d = _good()
    d.title = "Vector Search Explained: A Practical Guide for Devs"
    d.meta_description = (d.meta_description + " " + "x" * 40)[:155]
    return d


def test_seo_good_fixture_passes():
    d = _tuned()
    r = seo_tool.audit(d, KW, site_base_url="https://blog.example.com")
    bad = [c for c in r.checks if not c.passed]
    assert len(d.title) in range(50, 61) and not bad, [(c.name, c.detail) for c in bad]
    assert r.score == 100


def test_seo_flags_bad_title_meta_alt():
    d = _tuned()
    d.title = "Hi"
    d.meta_description = "short"
    d.markdown += "\n![](https://x/y.png)\n"
    r = seo_tool.audit(d, KW, site_base_url="https://blog.example.com")
    failed = {c.name for c in r.checks if not c.passed}
    assert {"title length 50-60", "title has keyword", "meta length 140-160", "meta has keyword", "images have alt"} <= failed
    assert r.score < 100


def test_seo_heading_skip_and_links():
    d = _tuned()
    d.markdown = "Intro vector search.\n\n#### Deep\n\ntext"
    r = {c.name: c.passed for c in seo_tool.audit(d, KW, site_base_url="https://blog.example.com").checks}
    assert not r["no skipped heading levels"] and not r["internal link"] and not r["external link"]
