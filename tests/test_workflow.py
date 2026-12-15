"""End-to-end graph tests on fakes: interrupts, resume, publish gating, critic cap. Fully offline."""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agents.tools.pocketflow_tool import load_pocketflow_output
from agents.tools.website_mcp import WebsiteClient
from agents.tools.whatsapp_tool import NullChannel, Reply, parse_reply
from agents.utils.call_llm import LLMUnavailable
from contracts import Critique, Draft, EngagementReport, FactReport, MediaItem, Outline, Reflection, RepoCandidate, ResearchBrief, Section, TopicIdea, WebPage, WebResearch
from agents.feedback import keyword_route
from nodes.media_node import fill_placeholders
from nodes.seo_node import add_footer, ensure_links
from workflow import build_graph, drive, resume_pipeline, run_pipeline

FIXTURE = Path(__file__).parent / "fixtures" / "pocketflow_sample"
SITE = "https://ch-varun.xyz"
BODY = (
    "## Intro\n\nHello flows.\n\n"
    "![Diagram: Flow]({{diagram:0}})\n\n```mermaid\nflowchart TD\n  A-->B\n```\n\n"
    "![Photo]({{media:0}})\n\nSee [the repo](https://github.com/search?q=sample)."
)


class Harness:
    def __init__(self, monkeypatch, fake_mcp, tmp_path):
        self.mcp, self.tmp = fake_mcp, tmp_path
        self.channel = NullChannel()
        self.writes: list[dict] = []
        self.critiques: list[Critique | Exception] = []
        self.critic_calls = 0
        self.reflections: list = []  # scripted Reflection routes; default mimics the critic verdict
        self.reflect_calls: list[list[str]] = []
        self.devto: list[tuple] = []
        self.hashnode: list[tuple] = []
        fake_mcp.responses.update(
            list_items=[{"slug": "old-post", "title": "Old"}],
            create_blog={"id": "b1"},
            get_item={"id": "b1", "slug": "sample-flows", "published": False},
            publish_blog={"url": f"{SITE}/blog/sample-flows"},
        )
        self.site = WebsiteClient("http://mcp.test", "tok", transport=fake_mcp.transport)
        cands = [
            RepoCandidate(name=n, full_name=f"octo/{n}", url=f"https://github.com/octo/{n}", stars=i, reasons=["active"])
            for i, n in enumerate(["alpha", "beta", "gamma"], 1)
        ]
        self.ranked_exclude: list = []
        self.reflect_eng: list = []
        self.engagements = [EngagementReport(hook=6, clarity=6, skimmability=6, voice=6, overall=6, reading_minutes=2.0)]
        self.cloned: list[str] = []
        self.shorten = lambda md, n, sid: md
        self.facts = lambda d, src: (d, FactReport(checked=True))

        def rank(owner, token, exclude_names=frozenset(), top_n=3):
            self.ranked_exclude.append(set(exclude_names))
            return cands

        def pocketflow(url, out_dir, **kw):
            self.cloned.append(url)
            return load_pocketflow_output(FIXTURE)

        def writing(outline, pf, *, media=None, feedback=None, previous=None, sources=None, repo_url="", session_id, style=None):
            self.writes.append({"sources": sources, "repo_url": repo_url, "feedback": feedback, "previous": previous, "style": style})
            return Draft(title="Sample Flows", slug="sample-flows", markdown=BODY, meta_description="m", tags=["a"])

        def revise(draft, notes, *, sources=None, only=None, session_id):
            self.writes.append({"feedback": "\n".join(notes), "previous": draft, "edit": True})
            return draft.model_copy(update={"markdown": draft.markdown + f"\n\nEdit {len(self.writes)}."})

        def critic(draft, outline, *, session_id):
            self.critic_calls += 1
            item = self.critiques.pop(0) if self.critiques else Critique(score=9, approved=True)
            if isinstance(item, Exception):
                raise item
            return item

        def reflect(draft, critique, sources, session_id=None, engagement=None):
            self.reflect_calls.append(sources)
            self.reflect_eng.append(engagement)
            if self.reflections:
                return self.reflections.pop(0)
            return Reflection(critique_valid=True, route="accept" if critique.approved else "writing",
                              kept_issues=list(critique.issues))

        outline = Outline(
            title="Sample Flows", slug="sample-flows", keyword="flows", media_queries=["flow"],
            sections=[Section(heading="Intro", needs_diagram=True, needs_media=True)],
        )
        brief = TopicIdea(title="Sample Flows", concept="c")
        photo = MediaItem(kind="photo", url="https://api.openverse.org/v1/images/0/thumb/", alt="a photo", credit="Ann", license="CC0")
        self.outline_fn = outline
        self.outline_fn = outline
        by_position = lambda slots, items, session_id: [items[i] if i < len(items) else None for i in range(len(slots))]  # noqa: E731
        patches = {
            "nodes.select_repo_node.rank_repos": rank,
            "nodes.pocketflow_node.run_pocketflow": pocketflow,
            "nodes.research_node.run_research": lambda pf, repo, *, session_id: ResearchBrief(ideas=[brief], chosen=brief),
            "nodes.planning_node.run_planning": lambda b, pf, *, sources=None, session_id, **kw: outline,
            "nodes.writing_node.run_writing": writing,
            "nodes.writing_node.revise": revise,
            "nodes.critic_node.run_critic": critic,
            "nodes.reflect_node.reflect": reflect,
            "nodes.reflect_node.shorten_to": lambda md, n, sid: self.shorten(md, n, sid),
            "nodes.reflect_node.score": lambda d, session_id=None: self.engagements.pop(0) if len(self.engagements) > 1 else self.engagements[0],
            "nodes.fact_check_node.check_and_fix": lambda d, src, session_id=None, revise=None: self.facts(d, src),
            "nodes.media_node.find_media": lambda q, **k: [photo],
            "nodes.media_node.make_queries": lambda state, md, request="": ["flow"],
            "nodes.media_node.pick_for_slots": by_position,
            "nodes.human_review_node.route_feedback": lambda text, *, session_id=None: keyword_route(text),
            "nodes.seo_node.run_seo_optimize": lambda d, r, o, *, session_id: d,
            "nodes.human_review_node.create_preview": lambda d, s, m, t, *, token: f"https://gist.test/{t}/v{d.version}",
            "nodes.publish_node.post_devto": lambda d, url, *, api_key, published=False: self.devto.append((url, published)) or "https://dev.to/x",
            "nodes.publish_node.post_hashnode": lambda d, url, *, token, publication_id: self.hashnode.append(url) or "https://h.test/x",
        }
        for target, fn in patches.items():
            monkeypatch.setattr(target, fn)
        self.graph = build_graph(InMemorySaver())
        self.inj = {"channel": self.channel, "website": self.site, "runs_dir": tmp_path, "github_owner": "octo"}

    def start(self, **kw):
        return run_pipeline("t1", graph=self.graph, **self.inj, **kw)

    def reply(self, text):
        return resume_pipeline("t1", text, graph=self.graph, **self.inj)

    def to_review(self):
        self.start()
        return self.reply("2")

    @property
    def texts(self) -> str:
        return "\n".join(t for k, t in self.channel.sent if k == "text")

    def state(self):
        return self.graph.get_state({"configurable": {"thread_id": "t1"}}).values

    def no_publish(self):
        assert "publish_blog" not in self.mcp.names


@pytest.fixture
def h(monkeypatch, fake_mcp, tmp_path):
    return Harness(monkeypatch, fake_mcp, tmp_path)


def _kind(res):
    return res["__interrupt__"][0].value["kind"]


def test_a_interrupts_at_repo_choice_and_reply_2_picks_candidate_2(h):
    res = h.start()
    assert _kind(res) == "repo"
    assert "2) octo/beta" in h.texts and "old-post" in h.ranked_exclude[0]
    res = h.reply("2")
    assert h.cloned == ["https://github.com/octo/beta"]
    assert h.state()["repo"].name == "beta"
    assert _kind(res) == "review"
    h.no_publish()


def test_b_interrupts_at_human_review_with_preview_sent(h):
    res = h.to_review()
    assert _kind(res) == "review"
    assert "https://gist.test/t1/v1" in h.texts and "SEO " in h.texts and "Critic 9/10" in h.texts
    assert "approve / changes" in h.texts
    assert "create_blog" in h.mcp.names
    h.no_publish()


def test_c_changes_returns_to_writing_with_feedback_and_interrupts_again(h):
    h.to_review()
    res = h.reply("changes: shorter intro")
    assert _kind(res) == "review"
    assert "shorter intro" in h.writes[1]["feedback"]
    assert h.writes[1]["previous"].version == 1
    assert h.state()["draft"].version == 2
    assert "https://gist.test/t1/v2" in h.texts
    assert h.mcp.names.count("update_blog") == 1 and h.mcp.names.count("create_blog") == 1  # same site draft
    h.no_publish()


def test_d_approve_publishes_once_then_sitemap_and_crossposts_use_canonical(h):
    h.to_review()
    res = h.reply("approve")
    assert "__interrupt__" not in res
    n = h.mcp.names
    assert n.count("publish_blog") == 1 and n.index("refresh_sitemap") > n.index("publish_blog")
    canon = f"{SITE}/blog/sample-flows"
    assert h.devto == [(canon, True)] and h.hashnode == [canon]
    assert h.state()["publish"].site_url == canon
    assert canon in h.texts and "dev.to/x" in h.texts


def test_d2_crosspost_failure_never_blocks_site_publish(h, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("devto HTTP 500")

    monkeypatch.setattr("nodes.publish_node.post_devto", boom)
    h.to_review()
    h.reply("approve")
    assert h.mcp.names.count("publish_blog") == 1
    assert h.state()["publish"].hashnode_url and any("devto failed" in e for e in h.state()["errors"])


def test_e_stop_ends_without_publish(h):
    h.to_review()
    res = h.reply("stop")
    assert "__interrupt__" not in res and h.state()["status"] == "stopped"
    h.no_publish()
    assert not h.devto and not h.hashnode


def test_f_llm_unavailable_in_critic_ends_cleanly_with_notice(h):
    h.critiques.append(LLMUnavailable("down"))
    h.start()
    res = h.reply("1")
    assert "__interrupt__" not in res and h.state()["status"] == "failed"
    assert "primary and fallback models both failed" in h.texts and h.state()["errors"]
    h.no_publish()


def test_g_publish_never_without_approve_unknown_replies_do_not_publish(h):
    h.to_review()
    for junk in ("looks good maybe", "publish it"):
        assert _kind(h.reply(junk)) == "review"
    h.no_publish()
    assert not h.devto


def test_g2_publish_node_refuses_without_approve(h):
    from nodes.publish_node import publish_node

    out = publish_node({"draft": Draft(title="t", slug="s", markdown="x"), "site_draft_id": "b1"},
                       {"configurable": {"channel": h.channel, "website": h.site}})
    assert out["status"] == "failed"
    h.no_publish()


def test_h_critic_loop_capped_at_three(h):
    h.critiques.extend(Critique(score=3, approved=False, issues=[f"bad{i}"]) for i in range(10))
    h.start()
    res = h.reply("1")
    assert h.critic_calls == 3 and len(h.writes) == 3
    assert "bad0" in h.writes[1]["feedback"]
    assert _kind(res) == "review"  # carried on to review after the cap


def test_i_seo_adds_repo_link_and_internal_link(h):
    h.to_review()
    md = h.state()["draft"].markdown
    assert "https://github.com/octo/beta" in md and "github.com/search" not in md
    assert f"]({SITE}/blog)" in md
    assert "{{" not in md and "mermaid.ink/img/" in md and "```mermaid" not in md
    assert h.state()["draft"].hero_image == "https://api.openverse.org/v1/images/0/thumb/"  # hero, so not repeated in body
    assert "api.openverse.org/v1/images/0/" not in md
    ok = {c.name: c.passed for c in h.state()["seo"].checks}
    assert ok["internal link"] and ok["external link"]


def test_ensure_links_replaces_search_url_only():
    repo = RepoCandidate(name="r", full_name="o/r", url="https://github.com/o/r")
    d = ensure_links(Draft(title="t", slug="s", markdown="[x](https://github.com/search?q=r)"), repo, SITE)
    assert d.markdown == "[x](https://github.com/o/r)"


def _cands(n=5, **kw):
    return [RepoCandidate(name=f"p{i}", full_name=f"o/p{i}", url=f"https://github.com/o/p{i}", **kw) for i in range(n)]


def _footer_of(md):
    assert md.count("## Links & Resources") == 1
    return md[md.index("---\n## Links & Resources"):]


def test_footer_present_last_and_complete_after_full_run(h):
    h.to_review()
    md = h.state()["draft"].markdown
    f = _footer_of(md)
    assert md.endswith(f) and f.rstrip().endswith(f"[ch-varun.xyz/blog]({SITE}/blog)")
    assert "https://github.com/octo/beta" in f and "https://github.com/octo" in f and SITE in f
    assert "[alpha](https://github.com/octo/alpha)" in f and "[gamma](https://github.com/octo/gamma)" in f
    assert "[beta](" not in f  # chosen repo excluded from related
    assert md.count("Source code:") == 1
    assert all(c.passed for c in h.state()["seo"].checks if c.name in ("internal link", "external link"))


def test_footer_idempotent_across_changes_revision(h):
    h.to_review()
    h.reply("changes: shorter intro")
    md = h.state()["draft"].markdown
    assert md.endswith(_footer_of(md)) and md.count("Source code:") == 1


def test_footer_related_capped_at_three_and_omitted_when_none():
    repo = _cands(1)[0]
    d = Draft(title="t", slug="s", markdown="body")
    f = add_footer(d, repo, _cands(6), SITE, "o").markdown
    assert f.split("Related projects:")[1].count("[p") == 3 and "[p0]" not in f.split("Related projects:")[1]
    assert "Related projects" not in add_footer(d, repo, [repo], SITE, "o").markdown


def test_footer_issue_link_branch():
    d = Draft(title="t", slug="s", markdown="body")
    a, b = _cands(2, good_first_issues=2)[0], _cands(2)[0]
    assert "[good first issues](https://github.com/o/p0/issues?q=is%3Aissue" in add_footer(d, a, [], SITE).markdown
    fb = add_footer(d, b, [], SITE).markdown
    assert "[open issues](https://github.com/o/p0/issues)" in fb and "good first" not in fb


def test_footer_contributing_only_when_has_contributing():
    d = Draft(title="t", slug="s", markdown="body")
    yes = add_footer(d, _cands(1, has_contributing=True)[0], [], SITE).markdown
    no = add_footer(d, _cands(1)[0], [], SITE).markdown
    assert "[CONTRIBUTING.md](https://github.com/o/p0/blob/HEAD/CONTRIBUTING.md)" in yes
    assert "CONTRIBUTING" not in no


def test_footer_escapes_brackets_in_names():
    repo = RepoCandidate(name="a]b", full_name="o/a]b(c)", url="https://github.com/o/ab")
    rel = RepoCandidate(name="x]y", full_name="o/x]y", url="https://github.com/o/xy")
    md = add_footer(Draft(title="t", slug="s", markdown="b"), repo, [rel], SITE).markdown
    assert r"[o/a\]b\(c\)](https://github.com/o/ab)" in md and r"[x\]y](https://github.com/o/xy)" in md


def test_fill_placeholders_removes_media_without_item():
    assert "{{" not in fill_placeholders("a\n\n![x]({{media:3}})\n\nb", [])


class StageChannel(NullChannel):
    """Models a real inbox: `stale_on` pushes replies when a status text is sent (they sit queued, as if the
    owner typed early); `fresh` replies are only delivered by a blocking wait (timeout > 0), i.e. after a drain."""

    def __init__(self, fresh=(), stale_on=None):
        super().__init__()
        self.fresh, self.stale_on = list(fresh), dict(stale_on or {})

    def send_text(self, text):
        super().send_text(text)
        for key in [k for k in self.stale_on if k in text]:
            self.replies.extend(self.stale_on.pop(key))

    def wait_for_reply(self, timeout_s):
        if self.replies:
            return self.replies.pop(0)
        return self.fresh.pop(0) if timeout_s and self.fresh else None

    @property
    def text(self):
        return "\n".join(t for k, t in self.sent if k == "text")


def _drive(h, tid, ch, **kw):
    inj = {**h.inj, "channel": ch}
    res = run_pipeline(tid, graph=h.graph, **inj, **kw)
    return drive(h.graph, tid, res, **inj)


def test_repo_choice_timeout_picks_first(h):
    ch = StageChannel(fresh=[None, Reply("stop", "stop")])  # repo wait times out once, then review: stop
    _drive(h, "t2", ch)
    assert h.cloned == ["https://github.com/octo/alpha"]


def test_drive_review_loop_changes_then_approve(h):
    ch = StageChannel(fresh=[parse_reply(x) for x in ("2", "changes: more code", "status", "approve")])
    _drive(h, "t3", ch)
    assert "more code" in h.writes[1]["feedback"] and h.mcp.names.count("publish_blog") == 1
    assert "Status:" in ch.text


def test_stale_approve_queued_during_seo_does_not_publish(h):
    ch = StageChannel(fresh=[parse_reply("stop")], stale_on={"SEO pass": [parse_reply("approve")]})
    _drive(h, "t4", ch, repo_hint="https://github.com/octo/delta")
    h.no_publish()
    assert "Ignored 1 earlier message(s)" in ch.text and "Draft v1" in ch.text  # drain notice
    assert not h.devto and not h.hashnode


def test_stale_approve_for_v1_queued_during_revision_does_not_publish_v2(h):
    ch = StageChannel(
        fresh=[parse_reply("changes: shorter"), parse_reply("stop")],
        stale_on={"Draft v2 ready": [parse_reply("approve")]},
    )
    _drive(h, "t5", ch, repo_hint="https://github.com/octo/delta")
    h.no_publish()
    assert "Ignored 1 earlier message(s) — please reply to Draft v2" in ch.text


def test_publish_refuses_version_mismatch_and_returns_to_review(h):
    from contracts import ReviewDecision
    from nodes.publish_node import publish_node

    st = {"draft": Draft(title="t", slug="s", markdown="x", version=2), "site_draft_id": "b1",
          "review": ReviewDecision(action="approve", feedback="approved draft v1")}
    out = publish_node(st, {"configurable": {"channel": h.channel, "website": h.site}})
    assert out["status"] == "awaiting_review" and out["review"] is None
    h.no_publish()


def test_approve_at_repo_choice_gets_hint_and_is_not_carried_forward(h):
    ch = StageChannel(fresh=[parse_reply("approve"), parse_reply("2"), parse_reply("stop")])
    _drive(h, "t6", ch)
    assert "Please reply 1, 2 or 3" in ch.text and h.cloned == ["https://github.com/octo/beta"]
    h.no_publish()


def test_stale_messages_at_repo_choice_are_drained(h):
    ch = StageChannel(fresh=[parse_reply("1"), parse_reply("stop")])
    ch.replies.append(parse_reply("approve"))  # queued before the repo question is asked
    _drive(h, "t7", ch)
    assert "Ignored 1 earlier message(s) — please reply 1, 2 or 3" in ch.text
    h.no_publish()


def test_resume_approve_at_repo_choice_is_ignored(h):
    h.start()
    res = h.reply("approve")
    assert _kind(res) == "repo" and not h.cloned
    h.no_publish()


def test_review_decision_records_approved_version(h):
    h.to_review()
    h.reply("changes: x")
    h.reply("approve")
    assert h.state()["review"].feedback == "approved draft v2"


def test_existing_site_draft_with_same_slug_is_reused(h):
    h.mcp.responses["list_items"] = [{"id": "x9", "slug": "sample-flows", "published": False}]
    h.to_review()
    assert "create_blog" not in h.mcp.names and h.state()["site_draft_id"] == "x9"


@pytest.mark.parametrize("flag", [{"published": True}, {}])
def test_live_post_with_same_slug_is_never_written(h, flag):
    h.mcp.responses["list_items"] = [{"id": "live1", "slug": "sample-flows", **flag},
                                     {"id": "live2", "slug": "sample-flows-2", "published": True}]
    h.to_review()
    assert not [a for n, a in h.mcp.calls if n == "update_blog"] and h.state()["draft"].slug == "sample-flows-3"
    h.reply("stop")
    assert "update_blog" not in h.mcp.names and "publish_blog" not in h.mcp.names


def test_blog_already_live_is_not_published_or_crossposted_again(h):
    h.to_review()
    h.mcp.responses["get_item"] = {"id": "b1", "kind": "blogs", "published": True}
    h.reply("approve")
    assert "publish_blog" not in h.mcp.names and "update_blog" not in h.mcp.names and not h.devto


def test_approved_text_is_saved_again_right_before_publish(h):
    h.to_review()
    h.reply("approve")
    names = [n for n in h.mcp.names if n in ("update_blog", "publish_blog")]
    assert names == ["update_blog", "publish_blog"]


def test_raw_exception_text_never_sent_to_whatsapp(h, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("SECRET-BODY-123")

    monkeypatch.setattr("nodes.publish_node.post_devto", boom)
    h.to_review()
    h.reply("approve")
    assert "SECRET-BODY-123" not in h.texts and "devto failed" in h.texts
    assert any("SECRET-BODY-123" in e for e in h.state()["errors"])


def test_repo_hint_skips_choice_and_dry_run_skips_publish(h):
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert _kind(res) == "review" and h.cloned == ["https://github.com/octo/delta"]
    res = resume_pipeline("t1", "approve", graph=h.graph, **h.inj, dry_run=True)
    assert h.state()["status"] == "dry_run"
    h.no_publish()


def test_sqlite_checkpoint_survives_new_graph_instance(h, tmp_path):
    from workflow import sqlite_saver

    g1 = build_graph(sqlite_saver(tmp_path))
    run_pipeline("t9", graph=g1, **h.inj)
    g2 = build_graph(sqlite_saver(tmp_path))  # "restart"
    res = resume_pipeline("t9", "3", graph=g2, **h.inj)
    assert _kind(res) == "review" and h.cloned == ["https://github.com/octo/gamma"]


# ---- M5: topic mode, reflection loop, media placement, redo-media -------------------------------------------------


class TopicKit:
    """Fakes for the topic path; counts fetches and syntheses."""

    def __init__(self, monkeypatch):
        self.fetched: list = []
        self.synth = 0
        page = WebPage(url="https://docs.test/a", title="A", text="alpha text")
        topic = TopicIdea(title="Async Rust", concept="c")

        def fetch(source):
            self.fetched.append(source)
            return WebResearch(query=source.url or source.text, pages=[page, WebPage(url="https://docs.test/b", text="b")])

        def synth(web, session_id=None):
            self.synth += 1
            return ResearchBrief(ideas=[topic], chosen=topic)

        monkeypatch.setattr("nodes.web_research_node.fetch_web", fetch)
        monkeypatch.setattr("nodes.web_research_node.synthesize", synth)


def test_topic_run_skips_pocketflow_and_repo_ranking(h, monkeypatch):
    kit = TopicKit(monkeypatch)
    res = h.start(topic="async rust")
    assert _kind(res) == "review" and not h.cloned and not h.ranked_exclude
    assert kit.fetched[0].kind == "topic" and kit.fetched[0].text == "async rust"
    md = h.state()["draft"].markdown
    assert "https://docs.test/a" in md and "## Links & Resources" in md and "github.com/search" not in md
    assert h.reflect_calls == [["https://docs.test/a", "https://docs.test/b"]]
    h.no_publish()


def test_non_github_url_is_topic_and_github_url_is_repo(h, monkeypatch):
    kit = TopicKit(monkeypatch)
    h.start(topic="https://blog.test/post")
    assert kit.fetched[0].url == "https://blog.test/post" and not h.cloned
    h2 = Harness(monkeypatch, h.mcp, h.tmp)
    res = h2.start(topic="https://github.com/octo/delta")
    assert _kind(res) == "review" and h2.cloned == ["https://github.com/octo/delta"]


def test_web_research_failure_ends_with_message(h, monkeypatch):
    TopicKit(monkeypatch)
    monkeypatch.setattr("nodes.web_research_node.fetch_web", lambda s: WebResearch(query="x"))
    res = h.start(topic="nothing")
    assert "__interrupt__" not in res and h.state()["status"] == "failed" and "found nothing" in h.texts
    h.no_publish()


def test_reflect_routes_back_to_planning_then_accepts(h, monkeypatch):
    plans = []
    orig = h.outline_fn
    monkeypatch.setattr("nodes.planning_node.run_planning", lambda b, pf, *, sources=None, session_id, **kw: plans.append(1) or orig)
    h.reflections = [Reflection(critique_valid=True, route="planning", new_issues=["restructure"]),
                     Reflection(critique_valid=True, route="accept")]
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert len(plans) == 2 and h.critic_calls == 2 and len(h.writes) == 2
    assert "restructure" in h.writes[1]["feedback"]
    assert h.state()["reflection_rounds"] == 2 and _kind(res) == "review"


def test_reflect_capped_at_three_rounds(h):
    h.reflections = [Reflection(critique_valid=True, route="writing", kept_issues=["x"]) for _ in range(10)]
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert len(h.reflect_calls) == 3 and len(h.writes) == 3 and _kind(res) == "review"


def test_topic_research_route_reuses_fetched_pages(h, monkeypatch):
    kit = TopicKit(monkeypatch)
    h.reflections = [Reflection(critique_valid=True, route="research", new_issues=["more facts"]),
                     Reflection(critique_valid=True, route="accept")]
    h.start(topic="async rust")
    assert len(kit.fetched) == 1 and kit.synth == 2 and len(h.reflect_calls) == 2


def _state(md, outline_q=("flow",)):
    return {"draft": Draft(title="t", slug="s", markdown=md),
            "outline": Outline(title="t", slug="s", keyword="k", media_queries=list(outline_q),
                               sections=[Section(heading="x")])}


KINDS3 = [
    MediaItem(kind="photo", url="https://api.openverse.org/v1/images/1/thumb/", alt="p"),
    MediaItem(kind="gif", url="https://media.giphy.com/g.gif", alt="g"),
    MediaItem(kind="photo", url="https://api.openverse.org/v1/images/2/thumb/", alt="p2"),
]


def _by_position(monkeypatch):
    monkeypatch.setattr("nodes.media_node.make_queries", lambda state, md, request="": ["k"])
    monkeypatch.setattr("nodes.media_node.pick_for_slots", lambda slots, items, sid: [items[i] if i < len(items) else None for i in range(len(slots))])


def test_media_auto_inserts_pictures_under_h2s(monkeypatch):
    from nodes.media_node import media_node

    _by_position(monkeypatch)
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: list(KINDS3))
    md = "".join(f"## H{i}\n\ntext {i}\n\n" for i in range(5))
    new = media_node(_state(md), {})["draft"].markdown
    assert "{{" not in new and "images/1/" not in new  # first photo is the cover, not repeated in the body
    assert new.index("## H2") < new.index("giphy") < new.index("## H3")  # middle
    assert new.index("## H3") < new.index("images/2/") < new.index("## H4")  # last-but-one


def test_media_no_unresolved_placeholders_even_without_items(monkeypatch):
    from nodes.media_node import media_node

    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: [])
    out = media_node(_state("## A\n\n![x]({{media:2}})\n\n![d]({{diagram:0}})\n"), {})
    assert "{{" not in out["draft"].markdown


def test_media_hero_is_photo_then_gif_never_diagram(monkeypatch):
    from nodes.media_node import media_node, pick_hero

    _by_position(monkeypatch)
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: [KINDS3[0], KINDS3[2]])
    out = media_node(_state("## A\n\ntext\n\n## B\n\ntext\n"), {})
    assert out["draft"].hero_image == "https://api.openverse.org/v1/images/1/thumb/"
    assert pick_hero({}, [KINDS3[1]]) == (KINDS3[1].url, "")
    assert pick_hero({}, [MediaItem(kind="diagram", url="https://mermaid.ink/img/x")]) == ("", "")


def test_seo_image_failure_goes_back_to_media_once(h, monkeypatch):
    calls = []
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: calls.append(1) or [])
    monkeypatch.setattr(
        "nodes.writing_node.run_writing",
        lambda *a, **k: Draft(title="Sample Flows", slug="sample-flows", markdown="## Intro\n\nplain text only.\n"),
    )
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert len(calls) == 2 and _kind(res) == "review"  # one retry, then on to review
    assert h.critic_calls == 1  # not back to writing


def test_publish_only_after_approve_of_current_version(h):
    h.start(repo_hint="https://github.com/octo/delta")
    h.reply("changes: tighter")
    h.no_publish()
    h.reply("approve")
    assert h.mcp.names.count("publish_blog") == 1 and h.state()["review"].feedback == "approved draft v2"


def _published(h, monkeypatch):
    h.devto_updates = []
    monkeypatch.setattr(
        "nodes.publish_node.update_devto", lambda art, d, canon, key: h.devto_updates.append((art, canon, d)) or art
    )
    h.start(repo_hint="https://github.com/octo/delta")
    h.reply("approve")
    assert h.state()["status"] == "published"
    d = h.state()["draft"]
    bad = d.model_copy(update={"markdown": d.markdown + "\n\n![x](https://evil.test/x.png)\n"})
    h.graph.update_state({"configurable": {"thread_id": "t1"}}, {"draft": bad})


def test_redo_media_updates_site_and_devto_only_after_approve(h, monkeypatch):
    from workflow import redo_media

    _published(h, monkeypatch)
    new = MediaItem(kind="photo", url="https://api.openverse.org/v1/images/9/thumb/", alt="new")
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: [new])
    before = list(h.mcp.names)
    res = redo_media("t1", graph=h.graph, **h.inj)
    assert _kind(res) == "review" and res["__interrupt__"][0].value["draft_version"] == 2
    assert h.mcp.names == before and not h.devto_updates  # live post untouched before approve
    md = h.state()["draft"].markdown
    assert "evil.test" not in md and "{{" not in md and h.state()["draft"].hero_image == new.url
    h.reply("approve")
    assert h.mcp.names[len(before):].count("update_blog") == 1 and h.mcp.names.count("publish_blog") == 1
    art, canon, d = h.devto_updates[0]
    assert art == "https://dev.to/x" and canon == f"{SITE}/blog/sample-flows" and "evil.test" not in d.markdown
    assert len(h.devto) == 1  # no second create


def test_redo_media_stop_changes_nothing(h, monkeypatch):
    from workflow import redo_media

    _published(h, monkeypatch)
    n = h.mcp.names.count("update_blog")
    redo_media("t1", graph=h.graph, **h.inj)
    h.reply("stop")
    assert h.mcp.names.count("update_blog") == n and not h.devto_updates


def test_redo_media_needs_published_thread(h):
    from workflow import redo_media

    h.start(repo_hint="https://github.com/octo/delta")
    with pytest.raises(ValueError):
        redo_media("t1", graph=h.graph, **h.inj)


def test_log_redaction_filter():
    import logging

    from main import RedactFilter, redact

    assert redact("GET https://x/y?api_key=SECRET&q=1 key=abc Bearer tok.en-1") == "GET https://x/y?api_key=***&q=1 key=*** Bearer ***"
    rec = logging.LogRecord("n", logging.INFO, "f", 1, "url %s", ("https://a/b?api_key=ZZZ",), None)
    assert RedactFilter().filter(rec) and "ZZZ" not in rec.getMessage()


def test_serve_message_routing(h, monkeypatch):
    import main

    seen = []
    monkeypatch.setattr(main, "_run", lambda args, graph, ch, **k: seen.append(("run", args.topic)))
    monkeypatch.setattr(main, "_redo", lambda thread, graph, ch: seen.append(("redo", thread)))
    args = type("A", (), {})()
    main.handle_message("new https://github.com/o/r", "unknown", args, None, h.channel)
    main.handle_message("new async rust", "unknown", args, None, h.channel)
    main.handle_message("redo-media blog-1", "unknown", args, None, h.channel)
    main.handle_message("status", "status", args, None, h.channel)
    assert seen == [("run", "https://github.com/o/r"), ("run", "async rust"), ("redo", "blog-1")]
    assert "Idle" in h.texts


@pytest.fixture(autouse=True)
def _no_cover(monkeypatch):
    monkeypatch.setattr("nodes.media_node.cover_tool.pick_cover", lambda t, k, seed=None, **kw: ("", ""))


def test_engagement_passed_to_reflect_and_in_review_message(h):
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert h.reflect_eng[0].overall == 6 and h.state()["engagement"].overall == 6
    assert "Engagement 6/10, 2.0 min read, 0 AI-isms" in h.texts and _kind(res) == "review"
    assert h.texts.count("Engagement 6/10") == 2  # status line + review message


def test_long_draft_never_accepted_before_cap(h):
    h.engagements = [EngagementReport(hook=5, clarity=5, skimmability=5, voice=5, overall=8, reading_minutes=4.1, fixes=["cut"])]
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert len(h.reflect_calls) == 3 and len(h.writes) == 3 and _kind(res) == "review"
    assert "4.1 min read" in h.texts and "rewriting" in h.texts
    assert any("cut" in (w["feedback"] or "") for w in h.writes[1:])


def test_hero_from_cover_tool_with_credit_else_fallback(monkeypatch):
    from nodes.media_node import media_node

    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: list(KINDS3))
    monkeypatch.setattr("nodes.media_node.cover_tool.pick_cover", lambda t, k, seed=None, **kw: ("https://images.unsplash.com/p", "Photo by A on Unsplash"))
    out = media_node(_state("Intro para.\n\n## A\n\ntext\n"), {})
    assert out["draft"].hero_image == "https://images.unsplash.com/p"
    assert out["draft"].markdown.startswith("Intro para.\n\n*Photo by A on Unsplash*\n\n## A")
    monkeypatch.setattr("nodes.media_node.cover_tool.pick_cover", lambda t, k, seed=None, **kw: ("https://image.pollinations.ai/x", ""))
    out = media_node(_state("Intro para.\n\n## A\n\ntext\n"), {})
    assert out["draft"].hero_image == "https://image.pollinations.ai/x" and "*Photo" not in out["draft"].markdown


def test_long_draft_trimmed_before_media_and_review(h):
    h.engagements = [EngagementReport(hook=5, clarity=5, skimmability=5, voice=5, overall=8, reading_minutes=4.8)]
    calls = []
    h.shorten = lambda md, n, sid: calls.append(n) or md.replace("Hello flows.", "Hi.")
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert calls == [560] and _kind(res) == "review"  # only once, when heading to media
    assert "✂️ Trimmed to" in h.texts and h.state()["draft"].version == 4  # 3 writes + 1 trim
    assert "Hi." in h.state()["draft"].markdown


def test_trim_unchanged_keeps_version_and_failure_never_fails_run(h):
    h.engagements = [EngagementReport(hook=5, clarity=5, skimmability=5, voice=5, overall=8, reading_minutes=4.8)]
    h.start(repo_hint="https://github.com/octo/delta")
    assert h.state()["draft"].version == 3 and "Trimmed" not in h.texts

    def boom(md, n, sid):
        raise RuntimeError("llm")

    h.shorten = boom
    from nodes.reflect_node import trim_if_long

    assert trim_if_long({"draft": h.state()["draft"]}, {}, h.engagements[0]) is None


def test_writing_status_is_not_the_review_message(h):
    res = h.start(repo_hint="https://github.com/octo/delta")
    assert "Draft v1 written (" in h.texts and "critic reviewing next" in h.texts
    assert "ready for review" in h.texts and _kind(res) == "review"


def test_media_never_repeats_an_image_or_the_hero(monkeypatch):
    from nodes.media_node import dedupe_images, media_node

    u = "https://api.openverse.org/v1/images/0/thumb/"
    md = f"## A\n\n![x]({u})\n\n*Ann*\n\ntext\n\n## B\n\n![y]({u})\n\n*Ann*\n\nmore\n"
    assert dedupe_images(md).count(u) == 1 and dedupe_images(md).count("*Ann*") == 1
    assert dedupe_images(md, u).count(u) == 0
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: [MediaItem(kind="photo", url=u, alt="p")])
    monkeypatch.setattr("nodes.media_node.cover_tool.pick_cover", lambda t, k, seed=None, **kw: (u, "c"))
    out = media_node(_state(md), {})["draft"]
    assert out.hero_image == u and out.markdown.count(u) == 0


def test_close_with_timeout_returns_even_if_close_hangs(monkeypatch):
    import threading

    import main

    gate = threading.Event()

    class Hung:
        def close(self):
            gate.wait(5)

    class Ok:
        closed = False

        def close(self):
            self.closed = True

    ok = Ok()
    assert main.close_with_timeout(ok, 1) and ok.closed
    assert main.close_with_timeout(Hung(), 0.1) is False
    exits = []
    monkeypatch.setattr(main.os, "_exit", exits.append)
    main._finish(Hung(), 0, 0.1)
    assert exits == [1]
    gate.set()


class _Chan:
    closed = False

    def close(self):
        self.closed = True


def _cli(monkeypatch, main, impl, impl_fn, *, close_ok=True):
    """Stub channel/graph/impl for cmd_run|cmd_redo; record (code, channel closed at exit)."""
    import argparse

    chan, exits = _Chan(), []
    monkeypatch.setattr(main.os, "_exit", lambda code: exits.append((code, chan.closed)))
    monkeypatch.setattr(main, "_open_channel", lambda: chan)
    monkeypatch.setattr(main, "build_graph", lambda saver: None)
    monkeypatch.setattr(main, "sqlite_saver", lambda: None)
    monkeypatch.setattr(main, impl, impl_fn)
    if not close_ok:
        monkeypatch.setattr(main, "close_with_timeout", lambda ch, timeout_s=10: False)
    args = argparse.Namespace(dry_run=False, repo=None, topic=None, thread="t1")
    return args, exits


@pytest.mark.parametrize("cmd, impl", [("cmd_run", "_run"), ("cmd_redo", "_redo")])
def test_cli_success_closes_then_hard_exits_0(monkeypatch, cmd, impl):
    import main

    args, exits = _cli(monkeypatch, main, impl, lambda *a, **k: None)
    getattr(main, cmd)(args)
    assert exits == [(0, True)]


@pytest.mark.parametrize("cmd, impl", [("cmd_run", "_run"), ("cmd_redo", "_redo")])
def test_cli_graph_raise_prints_traceback_and_exits_1(monkeypatch, capsys, cmd, impl):
    import main

    def boom(*a, **k):
        raise RuntimeError("graph boom")

    args, exits = _cli(monkeypatch, main, impl, boom)
    getattr(main, cmd)(args)
    err = capsys.readouterr().err
    assert "Traceback" in err and "RuntimeError: graph boom" in err
    assert exits == [(1, True)]


@pytest.mark.parametrize("cmd, impl", [("cmd_run", "_run"), ("cmd_redo", "_redo")])
def test_cli_hung_close_exits_1(monkeypatch, cmd, impl):
    import main

    args, exits = _cli(monkeypatch, main, impl, lambda *a, **k: None, close_ok=False)
    getattr(main, cmd)(args)
    assert [code for code, _ in exits] == [1]


def test_fact_check_runs_before_media_and_is_shown_in_the_review(h):
    h.facts = lambda d, src: (
        d.model_copy(update={"markdown": d.markdown.replace("Hello flows.", "Checked flows.")}),
        FactReport(checked=True, found=["x"], unresolved=["Sample Flows"]),
    )
    h.to_review()
    s = h.state()
    assert "Checked flows." in s["draft"].markdown and s["draft"].version == 2
    assert "1 unsupported claim fixed or removed" in h.texts and "Please verify: Sample Flows" in h.texts
    h.no_publish()


def test_owner_feedback_is_a_source_for_the_next_fact_check(h):
    seen = []
    h.facts = lambda d, src: (seen.append(src), (d, FactReport(checked=True)))[1]
    h.to_review()
    h.reply("changes: say I measured 0.9 s")
    assert h.state()["owner_notes"] == ["say I measured 0.9 s"]
    assert len(seen) == 2


def test_writer_gets_the_cloned_files_and_the_repo_url(h, tmp_path):
    (tmp_path / "t1" / "src").mkdir(parents=True)
    (tmp_path / "t1" / "src" / "main.ts").write_text("export const realCode = 1")
    h.to_review()
    w = h.writes[0]
    assert "realCode" in w["sources"].excerpt(["realCode"], 5000) and w["repo_url"] == "https://github.com/octo/beta"


def test_best_scoring_draft_goes_on_when_edits_get_worse(h):
    h.critiques = [Critique(score=s, approved=False, issues=["x"]) for s in (6, 4, 3)]
    h.to_review()
    s = h.state()
    assert "Edit 2." not in s["draft"].markdown and s["critique"].score == 6
    assert s["draft"].version == 4 and "Critic 6/10" in h.texts  # a new version number, the old text


def test_later_draft_wins_a_tie_and_accept_is_never_overruled(h):
    h.critiques = [Critique(score=5, approved=False), Critique(score=5, approved=False), Critique(score=5, approved=False)]
    h.to_review()
    assert h.state()["draft"].version == 3


def test_critic_fixes_reach_the_writer_without_the_dropped_ones(h):
    h.critiques = [Critique(score=4, approved=False, issues=["weak hook", "wrong point"], suggestions=["open with the bug", "nope"])]
    h.reflections = [Reflection(critique_valid=True, route="writing", kept_issues=["weak hook"], dropped_issues=["wrong point"])]
    h.to_review()
    fb = h.writes[1]["feedback"]
    assert "weak hook Fix: open with the bug" in fb and "nope" not in fb


def test_seo_changes_are_rechecked(h, monkeypatch):
    seen = []
    monkeypatch.setattr("nodes.seo_node.run_seo_optimize", lambda d, r, o, *, session_id: d.model_copy(update={"title": "100x faster"}))
    monkeypatch.setattr("nodes.seo_node.recheck", lambda a, b, src, session_id=None: seen.append((a.title, b.title)) or a)
    h.to_review()
    assert seen and seen[0][1] == "100x faster" and h.state()["draft"].title == "Sample Flows"


# ---- owner feedback: pictures only, topic change, text and media ----
PY_MD = (
    "Python reads your file top to bottom.\n\n"
    "## How Python runs a script\n\n![x]({{media:0}})\n\nIt compiles the source to bytecode first.\n\n"
    "## Getting started with Python\n\n![x]({{media:1}})\n\nInstall it, then open a terminal.\n\n"
    "## Your first program\n\n![x]({{media:2}})\n\nPrint one line and run it.\n\n"
    "## Conclusion\n\nTry it today."
)
POOL = [MediaItem(kind="photo", url=f"https://api.openverse.org/v1/images/p{i}/thumb/", alt=f"python snake {i}", credit="Ann", license="CC0")
        for i in range(9)]
OWNER = "the pictures are not relevant make sure the pictures are relevant"


def _python_post(h, monkeypatch):
    from nodes.media_node import strip_pictures  # noqa: F401

    monkeypatch.setattr("nodes.writing_node.run_writing", lambda *a, **k: h.writes.append({"previous": k.get("previous")}) or Draft(
        title="How Python works", slug="how-python-works", markdown=PY_MD, meta_description="m", tags=["a"]))
    monkeypatch.setattr("nodes.media_node.find_media", lambda q, **k: list(POOL))
    monkeypatch.setattr("nodes.media_node.cover_tool.pick_cover", lambda t, k, seed=None, **kw: (f"https://image.pollinations.ai/prompt/x?seed={seed}", ""))
    h.start(repo_hint="https://github.com/octo/delta")
    return h.state()["draft"]


def test_picture_feedback_changes_every_picture_and_cover_but_not_the_prose(h, monkeypatch):
    from nodes.media_node import image_urls, strip_pictures

    v1 = _python_post(h, monkeypatch)
    assert len(image_urls(v1.markdown)) == 3 and v1.hero_image
    writes = len(h.writes)
    res = h.reply("changes: " + OWNER)
    v2 = h.state()["draft"]
    assert len(h.writes) == writes and h.critic_calls == 1  # the writer never ran
    assert _kind(res) == "review" and v2.version == v1.version + 1
    assert strip_pictures(v2.markdown) == strip_pictures(v1.markdown)  # prose byte-identical
    assert len(image_urls(v2.markdown)) == 3
    assert not image_urls(v2.markdown) & image_urls(v1.markdown) and v2.hero_image != v1.hero_image
    h.reply("changes: different photos")
    v3 = h.state()["draft"]
    assert not image_urls(v3.markdown) & (image_urls(v1.markdown) | image_urls(v2.markdown))
    assert v3.hero_image not in {v1.hero_image, v2.hero_image} and len(h.writes) == writes
    assert strip_pictures(v3.markdown) == strip_pictures(v1.markdown)
    assert h.state()["critic_rounds"] == 0 and h.state()["review"] is None


def test_picture_feedback_skips_the_seo_text_rewrite(h, monkeypatch):
    called = []
    monkeypatch.setattr("nodes.seo_node.run_seo_optimize", lambda d, r, o, *, session_id: called.append(1) or d)
    _python_post(h, monkeypatch)
    called.clear()
    h.reply("changes: " + OWNER)
    assert not called


def test_topic_feedback_goes_to_planning_with_the_owners_words(h, monkeypatch):
    plans = []
    monkeypatch.setattr("nodes.planning_node.run_planning", lambda b, pf, *, sources=None, session_id, **kw: plans.append(kw) or h.outline_fn)
    _python_post(h, monkeypatch)
    plans.clear()
    ask = "write about how python works and how to get started with python not about python interpreters"
    res = h.reply("changes: " + ask)
    assert len(plans) == 1 and ask in plans[0]["direction"] and _kind(res) == "review"
    assert h.writes[-1]["previous"] is None  # a new subject is not an edit of the old text


def test_text_feedback_goes_to_writing_and_keeps_pictures_search(h, monkeypatch):
    plans = []
    monkeypatch.setattr("nodes.planning_node.run_planning", lambda b, pf, *, sources=None, session_id, **kw: plans.append(1) or h.outline_fn)
    _python_post(h, monkeypatch)
    plans.clear()
    n = len(h.writes)
    h.reply("changes: make the intro shorter")
    assert len(h.writes) == n + 1 and not plans


def test_text_and_media_feedback_rewrites_then_searches_other_pictures(h, monkeypatch):
    from nodes.media_node import image_urls

    v1 = _python_post(h, monkeypatch)
    n = len(h.writes)
    h.reply("changes: shorten it and change the cover")
    v2 = h.state()["draft"]
    assert len(h.writes) == n + 1 and v2.hero_image != v1.hero_image
    assert not image_urls(v2.markdown) & image_urls(v1.markdown)


def test_backfill_learns_pictures_of_published_posts_once(h, tmp_path):
    from agents.utils.store import Store
    from agents.variety import backfill

    h.start(repo_hint="https://github.com/octo/delta")
    h.reply("approve")
    store = Store(tmp_path / "fresh.sqlite")  # the run's own store already knows these pictures
    assert backfill(store, h.graph.checkpointer) == 1
    assert {r["key"] for r in store.recent_media(5)} >= {"https://api.openverse.org/v1/images/0/thumb/"}
    assert backfill(store, h.graph.checkpointer) == 0  # history is no longer empty


def test_backfill_works_on_the_sqlite_checkpoint_file(h, tmp_path):
    from agents.utils.store import Store
    from agents.variety import backfill
    from workflow import sqlite_saver

    saver = sqlite_saver(tmp_path / "ck")
    g = build_graph(saver)
    run_pipeline("t7", graph=g, repo_hint="https://github.com/octo/delta", **h.inj)
    resume_pipeline("t7", "approve", graph=g, **h.inj)
    assert backfill(Store(tmp_path / "fresh2.sqlite"), saver) == 1
