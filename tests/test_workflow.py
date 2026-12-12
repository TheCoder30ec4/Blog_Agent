"""End-to-end graph tests on fakes: interrupts, resume, publish gating, critic cap. Fully offline."""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agents.tools.pocketflow_tool import load_pocketflow_output
from agents.tools.website_mcp import WebsiteClient
from agents.tools.whatsapp_tool import NullChannel, Reply, parse_reply
from agents.utils.call_llm import LLMUnavailable
from contracts import Critique, Draft, MediaItem, Outline, RepoCandidate, ResearchBrief, Section, TopicIdea
from nodes.media_node import fill_placeholders
from nodes.seo_node import ensure_links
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
        self.devto: list[tuple] = []
        self.hashnode: list[tuple] = []
        fake_mcp.responses.update(
            list_items=[{"slug": "old-post", "title": "Old"}],
            create_blog={"id": "b1"},
            get_item={"id": "b1", "slug": "sample-flows"},
            publish_blog={"url": f"{SITE}/blog/sample-flows"},
        )
        self.site = WebsiteClient("http://mcp.test", "tok", transport=fake_mcp.transport)
        cands = [
            RepoCandidate(name=n, full_name=f"octo/{n}", url=f"https://github.com/octo/{n}", stars=i, reasons=["active"])
            for i, n in enumerate(["alpha", "beta", "gamma"], 1)
        ]
        self.ranked_exclude: list = []
        self.cloned: list[str] = []

        def rank(owner, token, exclude_names=frozenset(), top_n=3):
            self.ranked_exclude.append(set(exclude_names))
            return cands

        def pocketflow(url, out_dir, **kw):
            self.cloned.append(url)
            return load_pocketflow_output(FIXTURE)

        def writing(outline, pf, *, media=None, feedback=None, previous=None, session_id):
            self.writes.append({"feedback": feedback, "previous": previous})
            return Draft(title="Sample Flows", slug="sample-flows", markdown=BODY, meta_description="m", tags=["a"])

        def critic(draft, outline, *, session_id):
            self.critic_calls += 1
            item = self.critiques.pop(0) if self.critiques else Critique(score=9, approved=True)
            if isinstance(item, Exception):
                raise item
            return item

        outline = Outline(
            title="Sample Flows", slug="sample-flows", keyword="flows", media_queries=["flow"],
            sections=[Section(heading="Intro", needs_diagram=True, needs_media=True)],
        )
        brief = TopicIdea(title="Sample Flows", concept="c")
        photo = MediaItem(kind="photo", url="https://img.test/p.jpg", alt="a photo", credit="Ann", license="CC0")
        patches = {
            "nodes.select_repo_node.rank_repos": rank,
            "nodes.pocketflow_node.run_pocketflow": pocketflow,
            "nodes.research_node.run_research": lambda pf, repo, *, session_id: ResearchBrief(ideas=[brief], chosen=brief),
            "nodes.planning_node.run_planning": lambda b, pf, *, session_id: outline,
            "nodes.writing_node.run_writing": writing,
            "nodes.critic_node.run_critic": critic,
            "nodes.media_node.find_media": lambda q, **k: [photo],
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
    assert "consider an alternative model" in h.texts and h.state()["errors"]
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
    assert "https://img.test/p.jpg" in md and "*Ann / CC0*" in md
    ok = {c.name: c.passed for c in h.state()["seo"].checks}
    assert ok["internal link"] and ok["external link"]


def test_ensure_links_appends_when_no_search_link():
    repo = RepoCandidate(name="r", full_name="o/r", url="https://github.com/o/r")
    d = ensure_links(Draft(title="t", slug="s", markdown="## End\n\ntext"), repo, SITE + "/")
    assert "[o/r](https://github.com/o/r)" in d.markdown and "(https://ch-varun.xyz/blog)" in d.markdown
    assert ensure_links(d, repo, SITE).markdown == d.markdown  # idempotent


def test_fill_placeholders_removes_media_without_item():
    assert "{{" not in fill_placeholders("a\n\n![x]({{media:3}})\n\nb", [])


def test_repo_choice_timeout_picks_first(h):
    ch = NullChannel([None])  # wait_for_reply times out once, then review: stop
    ch.replies.append(Reply("stop", "stop"))
    inj = {**h.inj, "channel": ch}
    res = run_pipeline("t2", graph=h.graph, **inj)
    drive(h.graph, "t2", res, **inj)
    assert h.cloned == ["https://github.com/octo/alpha"]


def test_drive_review_loop_changes_then_approve(h):
    ch = NullChannel([parse_reply("2"), parse_reply("changes: more code"), parse_reply("status"), parse_reply("approve")])
    inj = {**h.inj, "channel": ch}
    res = run_pipeline("t3", graph=h.graph, **inj)
    drive(h.graph, "t3", res, **inj)
    assert "more code" in h.writes[1]["feedback"] and h.mcp.names.count("publish_blog") == 1
    assert any("Status:" in t for k, t in ch.sent if k == "text")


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
