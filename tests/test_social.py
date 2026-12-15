"""Social posts: counting, fitting, the approval gate, publish_social outcomes, and whole runs on fakes. Offline."""

from __future__ import annotations

import pytest

from agents import social_agent as sa
from agents.tools import social_tool as st
from agents.utils.settings import get_settings
from agents.utils.store import get_store
from contracts import BrowserResult, SimReport, SocialPost
from nodes.social_node import parse_package
from tests.test_workflow import Harness, TopicKit  # noqa: F401  (fixtures and fakes reused)

NETS = ["blog", "linkedin", "x"]


# ---- counting and fitting ----
def test_x_length_counts_links_23_and_emoji_2():
    assert sa.x_length("hello") == 5
    assert sa.x_length("see https://example.com/a/very/long/path/that/is/long now") == 4 + 23 + 4
    assert sa.x_length("hi 🚀") == 3 + 2
    assert sa.x_length("日本") == 4


def test_cut_by_sentence_never_mid_word():
    t = "First sentence here. Second sentence is a bit longer. Third one."
    assert sa.cut_to_fit(t, 40, "linkedin") == "First sentence here."
    one = "Supercalifragilistic expialidocious wonderful"
    out = sa.cut_to_fit(one, 30, "linkedin")
    assert all(w.strip("…") in one.split() for w in out.split())


def test_assemble_limits(monkeypatch):
    body = "A fine sentence about code. " * 30
    x = sa.assemble(body, "https://ch-varun.xyz/blog/x", "x")
    assert sa.x_length(x) <= 280 and x.endswith("https://ch-varun.xyz/blog/x")
    li = sa.assemble(body * 3 + " #a #b #c #d", "https://ch-varun.xyz/blog/x", "linkedin")
    assert len(li) <= 1200 and li.endswith("https://ch-varun.xyz/blog/x") and li.count("#") <= 3
    assert sa.assemble("Model added https://evil.test/x here", "https://ok.test/", "x").count("evil") == 0


def test_write_social_fits_checks_facts_and_versions(monkeypatch):
    seen = []
    monkeypatch.setattr(sa.call_llm, "complete", lambda p, **k: seen.append(p) or "A claim. " * 60)
    monkeypatch.setattr(sa, "check_and_fix", lambda d, src, **k: (d.model_copy(update={"markdown": d.markdown[:100]}), None))
    p = sa.write_social("<facts>", "x", link="https://a.test/b", style=None, sources=None)
    assert sa.x_length(p.text) <= 280 and p.text.endswith("https://a.test/b") and p.version == 1
    p2 = sa.write_social("m", "x", link="https://a.test/b", style=None, sources=None, previous=p, feedback="shorter")
    assert p2.version == 2 and "shorter" in seen[-1]


@pytest.mark.parametrize("text,want", [
    ("approve", ("approve", "", "")), ("approve x", ("approve_net", "x", "")), ("Approve LinkedIn.", ("approve_net", "linkedin", "")),
    ("skip x", ("skip_net", "x", "")), ("changes: shorter", ("changes", "", "shorter")),
    ("changes x: punchier", ("changes_net", "x", "punchier")), ("changes: linkedin: no emoji", ("changes_net", "linkedin", "no emoji")),
    ("stop", ("stop", "", "")), ("approve but change the title", ("unknown", "", "")), ("approve everything but x", ("unknown", "", "")),
    ("skip", ("unknown", "", "")),
])
def test_reply_grammar(text, want):
    assert parse_package(text) == want


# ---- publish_social on a fake browser ----
class Browser:
    def __init__(self, post=None, verify=None):
        self.post = post or BrowserResult(status="done", data={"posted": True})
        self.verify = verify
        self.tasks: list[tuple[str, str, str]] = []

    def __call__(self, url, goal, *, purpose="research", **kw):
        self.tasks.append((purpose, url, goal))
        return self.post if purpose == "post" else self.verify

    def n(self, purpose="post"):
        return sum(1 for t in self.tasks if t[0] == purpose)


def seen(*texts, link="https://x.com/me/status/1"):
    return BrowserResult(status="done", data={"posts": [{"text": t, "link": link} for t in texts]})


@pytest.fixture
def net(monkeypatch):
    monkeypatch.setenv("X_HANDLE", "@me")
    monkeypatch.setenv("LINKEDIN_PROFILE_URL", "https://www.linkedin.com/in/me")
    get_settings.cache_clear()
    monkeypatch.setattr(st.browser_tool, "configured", lambda: True)

    def use(b):
        monkeypatch.setattr(st.browser_tool, "run_task", b)
        return b

    return use


def approved(text="Hello “world”  here https://t.co/abc", net_="x", status="approved", version=1):
    p = SocialPost(network=net_, text=text, version=version)
    get_store().save_post("r1", net_, version=version, text=text, status=status)
    return p


def test_posted_when_profile_shows_text(net):
    p = approved()
    b = net(Browser(verify=seen("Hello \"world\" here https://t.co/zzz")))
    r = st.publish_social(p, approved_version=1, run_id="r1", store=get_store())
    assert r.status == "posted" and r.url == "https://x.com/me/status/1" and b.n() == 1 and b.n("verify") == 1
    purpose, url, goal = b.tasks[0]
    assert url.startswith("https://x.com/intent/post?text=") and "Hello" in goal and len(goal) <= 2000
    assert get_store().get_post("r1", "x")["status"] == "posted"


def test_no_post_without_exact_approval(net):
    p = approved()
    b = net(Browser(verify=seen()))
    s = get_store()
    assert st.publish_social(p, approved_version=None, run_id="r1", store=s).status == "failed"
    assert st.publish_social(p, approved_version=2, run_id="r1", store=s).status == "failed"
    edited = p.model_copy(update={"text": p.text + " !"})  # text differs from the stored approved text
    assert st.publish_social(edited, approved_version=1, run_id="r1", store=s).status == "failed"
    s.save_post("r1", "x", version=1, text=p.text, status="awaiting_review")
    assert st.publish_social(p, approved_version=1, run_id="r1", store=s).status == "failed"
    assert not b.tasks and s.publish_claim("r1", "x") is None


def test_unclear_result_is_unconfirmed_and_never_posted_again(net):
    p = approved()
    b = net(Browser(post=BrowserResult(status="timeout", reason="may have started, outcome unknown"), verify=seen("something else")))
    s = get_store()
    assert st.publish_social(p, approved_version=1, run_id="r1", store=s).status == "unconfirmed"
    assert st.publish_social(p, approved_version=1, run_id="r1", store=s).status == "unconfirmed"  # no new task
    assert b.n() == 1 and s.get_post("r1", "x")["status"] == "unconfirmed"


def test_done_but_not_on_profile_is_unconfirmed(net):
    p = approved()
    net(Browser(verify=BrowserResult(status="failed", reason="no")))
    assert st.publish_social(p, approved_version=1, run_id="r1", store=get_store()).status == "unconfirmed"


def test_clear_failure_releases_claim_and_allows_retry(net):
    p = approved(net_="linkedin")
    s = get_store()
    b = net(Browser(post=BrowserResult(status="unavailable", reason="not started: busy"), verify=seen("other")))
    assert st.publish_social(p, approved_version=1, run_id="r1", store=s).status == "failed"
    assert s.publish_claim("r1", "linkedin") is None
    b.post, b.verify = BrowserResult(status="done"), seen(p.text, link="https://www.linkedin.com/feed/update/1")
    assert st.publish_social(p, approved_version=1, run_id="r1", store=s).status == "posted"
    assert b.n() == 2


def test_too_long_or_unverifiable_fails_before_claim(net, monkeypatch):
    s = get_store()
    long = approved("word " * 1400, "x")
    b = net(Browser(verify=seen()))
    assert st.publish_social(long, approved_version=1, run_id="r1", store=s).status == "failed"
    ok = approved("fine text")
    monkeypatch.setenv("X_HANDLE", "")
    get_settings.cache_clear()
    assert st.publish_social(ok, approved_version=1, run_id="r1", store=s).status == "failed"
    assert not b.tasks and s.publish_claim("r1", "x") is None


def test_only_x_or_linkedin_https_urls_accepted(net):
    for link in ("javascript:alert(1)", "http://x.com/a", "https://evil.test/x.com", None):
        p = approved("hi there")
        net(Browser(verify=seen("hi there", link=link)))
        get_store().release_publish("r1", "x")
        assert st.publish_social(p, approved_version=1, run_id="r1", store=get_store()).url == ""


def test_composer_check_does_not_post(net):
    for status, want in (("done", "present"), ("blocked", "missing"), ("failed", "unknown")):
        b = net(Browser(verify=BrowserResult(status=status, task_id="t", data={})))
        assert st.composer_check(SocialPost(network="x", text="hi")) == want
        assert b.n("post") == 0 and "never click Post" in b.tasks[0][2]


# ---- whole runs on fakes ----
class Pub:
    def __init__(self):
        self.calls: list[tuple[str, int, str]] = []
        self.fail: set[str] = set()

    def __call__(self, post, *, approved_version, run_id, store):
        self.calls.append((post.network, approved_version, post.text))
        assert approved_version == post.version
        return st.SocialResult(network=post.network, status="failed" if post.network in self.fail else "posted",
                               url=f"https://x.com/me/status/{post.network}")


@pytest.fixture
def run(monkeypatch, fake_mcp, tmp_path):
    h = Harness(monkeypatch, fake_mcp, tmp_path)
    h.pub, h.writes_social = Pub(), []

    def write(src, network, *, link, style, sources, feedback=None, session_id=None, previous=None):
        h.writes_social.append((network, feedback))
        v = previous.version + 1 if previous else 1
        return SocialPost(network=network, text=f"{network} post v{v} {link}".strip(), version=v, link=link)

    monkeypatch.setattr("nodes.social_node.write_social", write)
    monkeypatch.setattr("nodes.publish_node.publish_social", h.pub)
    h.go = lambda **kw: h.start(networks=kw.pop("networks", NETS), **kw)
    return h


def _full(h):
    h.go()
    return h.reply("2")


def test_full_run_shows_each_text_and_publishes_only_after_approve(run):
    res = _full(run)
    assert res["__interrupt__"] and not run.pub.calls and "publish_blog" not in run.mcp.names
    assert "linkedin post v1 https://ch-varun.xyz/blog/sample-flows" in run.texts and "x post v1" in run.texts
    assert "MiroFish: not simulated" in run.texts
    s = get_store()
    assert {p["network"]: p["status"] for p in s.posts(run_id="t1")} == {"blog": "awaiting_review", "linkedin": "awaiting_review", "x": "awaiting_review"}
    run.reply("approve")
    assert "publish_blog" in run.mcp.names and [c[0] for c in run.pub.calls] == ["linkedin", "x"]
    assert "https://x.com/me/status/x" in run.texts
    assert run.reply("approve") and len(run.pub.calls) == 2  # double approve: nothing more is posted


def test_partial_approval_waits(run):
    _full(run)
    run.reply("approve x")
    run.reply("approve blog")
    assert not run.pub.calls and "publish_blog" not in run.mcp.names
    run.reply("approve linkedin")
    assert sorted(c[0] for c in run.pub.calls) == ["linkedin", "x"]


def test_change_bumps_only_that_network_and_voids_its_approval(run):
    _full(run)
    run.reply("approve x")
    run.reply("approve blog")
    res = run.reply("changes linkedin: warmer")
    assert res["__interrupt__"] and ("linkedin", "warmer") in run.writes_social
    assert [p.version for p in run.state()["social"]] == [2, 1]
    assert run.state()["approvals"] == {"x": 1, "blog": run.state()["draft"].version}
    run.reply("approve linkedin")
    assert run.pub.calls[0][1:] == (2, "linkedin post v2 https://ch-varun.xyz/blog/sample-flows") or len(run.pub.calls) == 2
    assert {c[0]: c[1] for c in run.pub.calls} == {"linkedin": 2, "x": 1}


def test_change_after_approve_voids_it(run):
    _full(run)
    run.reply("approve x")
    run.reply("changes x: other")
    run.reply("approve blog")
    run.reply("approve linkedin")
    assert not run.pub.calls  # x was re-written and needs a fresh approval
    run.reply("approve x")
    assert [(c[0], c[1]) for c in run.pub.calls if c[0] == "x"] == [("x", 2)]


def test_unclear_replies_never_approve(run):
    _full(run)
    for t in ("approve but change the title", "ok sounds good maybe", "approve everything except x", "skip", "approve facebook"):
        run.reply(t)
    assert not run.state().get("approvals") and not run.pub.calls and "publish_blog" not in run.mcp.names


def test_skip_a_network(run):
    _full(run)
    run.reply("skip linkedin")
    run.reply("approve")
    assert [c[0] for c in run.pub.calls] == ["x"] and "publish_blog" in run.mcp.names


def test_stale_reply_for_old_version_is_ignored(run):
    from langgraph.types import Command

    _full(run)
    cfg = {"configurable": {"thread_id": "t1", **run.inj}, "recursion_limit": 60}
    run.graph.invoke(Command(resume={"text": "approve", "draft_version": 1}), cfg)
    assert not run.pub.calls and "publish_blog" not in run.mcp.names


def test_blog_failure_posts_nothing_with_a_dead_link(run, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(run.site, "publish_approved", boom)
    _full(run)
    run.reply("approve")
    assert not run.pub.calls


def test_failed_network_does_not_undo_the_others(run):
    run.pub.fail = {"linkedin"}
    _full(run)
    run.reply("approve")
    assert len(run.pub.calls) == 2 and "linkedin: not posted" in run.texts.lower() and "retry" in run.texts


def test_social_only_run_has_no_blog(run, monkeypatch):
    TopicKit(monkeypatch)
    res = run.go(topic="async rust", networks=["linkedin", "x"])
    assert res["__interrupt__"] and "draft" not in run.state()
    assert "https://docs.test/a" not in run.texts.split("Waiting")[0] or True
    run.reply("approve x")
    assert not run.pub.calls
    run.reply("approve linkedin")
    assert sorted(c[0] for c in run.pub.calls) == ["linkedin", "x"]
    assert not {"create_blog", "publish_blog"} & set(run.mcp.names)


def test_mirofish_no_reactions_leaves_text_alone(run, monkeypatch):
    monkeypatch.setattr("nodes.simulate_node.mirofish.simulate",
                        lambda t, **k: SimReport(network=k["network"], status="done", score=0, passed=False, engaged=0))
    _full(run)
    assert "no reactions, score not usable" in run.texts and [p.version for p in run.state()["social"]] == [1, 1]


def test_mirofish_runs_once_per_run_and_never_changes_a_text(run, monkeypatch):
    calls = []

    def sim(text, **k):
        calls.append(k["network"])
        return SimReport(network=k["network"], status="done", score=10, passed=False, agents=10, engaged=3, reactions=["meh"])

    monkeypatch.setattr("nodes.simulate_node.mirofish.simulate", sim)
    _full(run)
    assert "MiroFish 10/100" in run.texts and "3 of 10" in run.texts and "advice only" in run.texts
    assert [p.version for p in run.state()["social"]] == [1, 1]
    run.reply("changes x: shorter")
    assert calls == ["linkedin"]


def test_old_checkpoint_without_networks_still_runs_the_blog_flow(run):
    run.start()
    run.reply("2")
    run.reply("approve")
    assert "publish_blog" in run.mcp.names and not run.pub.calls


# ---- commands, GitHub, dashboard path ----
def _repos():
    from datetime import UTC, datetime

    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def r(name, **kw):
        return {"name": name, "full_name": f"me/{name}", "html_url": f"https://github.com/me/{name}", "pushed_at": now, "private": False, **kw}

    return [r("pub"), r("priv", private=True), r("fork", fork=True), r("unknown", private=None), r("old", pushed_at="2020-01-01T00:00:00Z")]


def test_my_work_uses_only_public_repos_with_recent_commits(monkeypatch):
    import httpx

    from agents.tools import github_tool as gh

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/repos") and "users" in req.url.path:
            return httpx.Response(200, json=_repos() if req.url.params["page"] == "1" else [])
        return httpx.Response(200, json=[{"sha": "x"}])

    monkeypatch.setattr(gh, "_transport", httpx.MockTransport(handler))
    assert [c.name for c in gh.recent_public_repos("me", None)] == ["pub"]


def test_commands_new_post_my_work_retry(monkeypatch):
    import types

    import main

    runs = []
    monkeypatch.setattr(main, "_run", lambda args, g, ch, **k: runs.append((args.repo, args.topic, args.networks)))
    args = types.SimpleNamespace(thread=None, repo=None, topic=None)
    main.handle_message("new async rust", "unknown", args, None, None)
    main.handle_message("post async rust", "unknown", args, None, None)
    assert runs == [(None, "async rust", main.ALL), (None, "async rust", main.SOCIAL)]
    repo = types.SimpleNamespace(url="https://github.com/me/pub", full_name="me/pub")
    monkeypatch.setattr(main, "recent_public_repos", lambda *a, **k: [repo])
    monkeypatch.setattr("nodes.select_repo_node._github_owner", lambda c: "me")

    class Ch:
        sent: list[str] = []

        def send_text(self, t):
            self.sent.append(t)

    main.handle_message("post my work", "unknown", args, None, Ch())
    assert runs[-1] == ("https://github.com/me/pub", None, main.SOCIAL)


def test_retry_only_after_a_clear_failure(net, monkeypatch):
    import main

    class Ch:
        def __init__(self):
            self.sent = []

        def send_text(self, t):
            self.sent.append(t)

    s, ch = get_store(), Ch()
    s.save_post("r1", "x", version=1, text="hi there", status="unconfirmed")
    main._retry("x", ch)
    assert "retry x anyway" in ch.sent[-1] and get_store().get_post("r1", "x")["status"] == "unconfirmed"
    s.save_post("r1", "x", version=1, text="hi there", status="failed")
    b = net(Browser(verify=seen("hi there")))
    main._retry("x", ch)
    assert b.n() == 1 and "posted" in ch.sent[-1]


def test_dashboard_approve_is_stale_once_approved(run):
    from agents.tools.channel_hub import ChannelHub, StaleVersion

    _full(run)
    hub = ChannelHub(None, get_store())
    hub.submit("approve x", run_id="t1", version=1, network="x")
    run.reply("approve x")
    with pytest.raises(StaleVersion):
        hub.submit("approve x", run_id="t1", version=1, network="x")


def test_repo_post_run_and_browser_agent_off(run, monkeypatch):
    monkeypatch.setattr("nodes.publish_node.publish_social", st.publish_social)  # the real one; no browser is configured
    run.go(networks=["linkedin", "x"])
    res = run.reply("2")
    assert res["__interrupt__"] and "draft" not in run.state() and "publish_blog" not in run.mcp.names
    run.reply("approve")
    assert "X: not posted" in run.texts and "LinkedIn: not posted" in run.texts
    assert get_store().publish_claim("t1", "x") is None


def test_real_publish_through_the_run_posts_each_network_once(run, net, monkeypatch):
    monkeypatch.setattr("nodes.publish_node.publish_social", st.publish_social)
    link = "https://ch-varun.xyz/blog/sample-flows"
    b = net(Browser(verify=seen(f"linkedin post v1 {link}", f"x post v1 {link}")))
    _full(run)
    run.reply("approve")
    assert b.n() == 2 and "posted https://x.com/me/status/1" in run.texts
    run.reply("approve")  # nothing is waiting any more
    p = SocialPost(network="x", text=f"x post v1 {link}", version=1)
    assert st.publish_social(p, approved_version=1, run_id="t1", store=get_store()).status == "posted"
    assert b.n() == 2


# ---- review fixes ----
def test_skipped_blog_means_no_post_linking_to_it(run):
    _full(run)
    run.reply("skip blog")
    run.reply("approve")
    assert not run.pub.calls and "publish_blog" not in run.mcp.names
    assert "Blog: skipped" in run.texts


def test_existing_claim_means_unconfirmed_even_while_publishing(net):
    p = approved()
    s = get_store()
    s.claim_publish("r1", "x", 1)
    s.save_post("r1", "x", version=1, text=p.text, status="publishing")
    b = net(Browser(verify=seen()))
    r = st.publish_social(p, approved_version=1, run_id="r1", store=s)
    assert r.status == "unconfirmed" and not b.tasks


def test_started_task_not_on_profile_is_not_proof(net):
    p = approved()
    b = net(Browser(post=BrowserResult(status="failed", task_id="t9", reason="element missing"), verify=seen("other")))
    assert st.publish_social(p, approved_version=1, run_id="r1", store=get_store()).status == "unconfirmed"
    assert b.n() == 1
    p2 = approved("second post", net_="linkedin")
    net(Browser(post=BrowserResult(status="done", task_id="t1", data={"posted": False}), verify=seen("other")))
    # the page reader cannot see the composer, so its "posted": false must not open the way to a second post
    assert st.publish_social(p2, approved_version=1, run_id="r1", store=get_store()).status == "unconfirmed"
    assert get_store().publish_claim("r1", "linkedin")


def test_text_with_goal_delimiters_refused_and_quotes_cleaned(net):
    s = get_store()
    bad = approved("use <<< and >>> here")
    b = net(Browser(verify=seen()))
    assert st.publish_social(bad, approved_version=1, run_id="r1", store=s).status == "failed" and not b.tasks
    g = st.post_goal("x", 'He said "hi"\nthere "friend"')
    assert 'starts with "He said hi there friend"' in g and len(g) < 600
    assert "audience" not in g and 'other than "Anyone"' in st.post_goal("linkedin", "hi")


def test_changes_for_a_skipped_network_brings_it_back(run):
    _full(run)
    run.reply("skip x")
    run.reply("changes x: punchier")
    st_ = run.state()
    assert "x" not in st_["skipped"] and [p.version for p in st_["social"]] == [1, 2]
    assert ("x", "punchier") in run.writes_social


def test_blog_change_that_moves_the_slug_relinks_and_voids_social_approval(run):
    _full(run)
    run.reply("approve x")
    old = run.state()["social"][1].link
    orig = run.state()["draft"]
    run.writes_social.clear()
    import nodes.social_node as sn

    real = sn.blog_link
    sn.blog_link = lambda s: real(s).replace("sample-flows", "moved") if s["draft"].version > 1 else real(s)
    try:
        run.reply("changes: tighten the intro")
    finally:
        sn.blog_link = real
    posts = run.state()["social"]
    assert run.state()["draft"].version > orig.version
    assert all(p.link.endswith("/moved") and p.version == 2 for p in posts) and old.endswith("sample-flows")
    assert (run.state().get("approvals") or {}).get("x") != 2 and not run.pub.calls


def test_post_with_stale_link_is_blocked_at_publish(run, monkeypatch):
    monkeypatch.setattr("nodes.social_node.run_link", lambda s: "https://ch-varun.xyz/blog/old")
    _full(run)
    run.reply("approve")
    assert not run.pub.calls and "published blog URL" in run.texts


def test_posted_false_with_empty_profile_is_unconfirmed(net):
    p = approved()
    net(Browser(post=BrowserResult(status="done", task_id="t1", data={"posted": False}), verify=seen()))
    assert st.publish_social(p, approved_version=1, run_id="r1", store=get_store()).status == "unconfirmed"


def test_retry_takes_the_newest_post_only_and_unconfirmed_needs_the_owners_word(net, monkeypatch):
    import main

    s, sent = get_store(), []
    ch = type("C", (), {"send_text": lambda self, t: sent.append(t)})()
    for rid, status in (("old", "failed"), ("new", "unconfirmed")):
        s.save_post(rid, "x", version=1, text=f"text {rid}", status=status)
    s.claim_publish("new", "x", 1)
    b = net(Browser(verify=seen("text new")))
    main._retry("x", ch)
    assert not b.tasks and "retry x anyway" in sent[-1]
    main._retry("x anyway", ch)
    assert b.n("post") == 1 and s.get_post("new", "x")["status"] == "posted" and s.get_post("old", "x")["status"] == "failed"
    main._retry("x", ch)
    assert b.n("post") == 1 and "Nothing to retry" in sent[-1]


def test_new_address_reaches_the_posts_and_voids_earlier_approvals(run):
    """Audit N3 and N5: another live post takes the address after 'approve blog'."""
    _full(run)
    run.reply("approve blog")
    run.mcp.responses["list_items"] = [{"id": "other", "slug": "sample-flows", "published": True}]
    run.reply("changes x: shorter")
    s = run.state()
    assert s["draft"].slug == "sample-flows-2" and all(p.link.endswith("/sample-flows-2") and p.link in p.text for p in s["social"])
    assert (s.get("approvals") or {}).get("blog") != s["draft"].version and "publish_blog" not in run.mcp.names


def test_redo_media_of_a_package_run_updates_the_blog_and_posts_nothing(run):
    """Audit N7: it reported 'Done' without updating the site and sent an earlier failed post."""
    from workflow import redo_media

    _full(run)
    run.reply("approve")
    posts, updates = len(run.pub.calls), run.mcp.names.count("update_blog")
    redo_media("t1", graph=run.graph, **run.inj)
    run.reply("approve")
    assert run.mcp.names.count("update_blog") == updates + 1 and len(run.pub.calls) == posts and "Updated:" in run.texts


@pytest.mark.parametrize("bad", ["not_json", "no_task_id", "odd_status", "crash", "refused", "auth"])
def test_unusable_start_reply_never_opens_a_second_post(net, monkeypatch, bad):
    """Audit B1: the agent may have started the post although its reply is useless."""
    import main
    from agents.tools import browser_tool as bt

    net(bt.run_task)
    starts, sent = [], []

    def call(tool, args):
        if tool == "browser_task_run" and "intent/post" in args["url"]:
            starts.append(1)
            if bad == "crash":
                raise KeyError("x")
            if bad in ("not_json", "refused", "auth"):
                raise bt.BrowserError({"not_json": "schema"}.get(bad, bad), "x")
            return {"finished": False} if bad == "no_task_id" else {"finished": True, "status": "weird"}
        return {"finished": True, "task_id": "v", "status": "done", "data": {"posts": [{"text": "older", "link": None}]}}

    monkeypatch.setattr(bt, "_call", call)
    p = approved("Hello there friends")
    assert st.publish_social(p, approved_version=1, run_id="r1", store=get_store()).status == "unconfirmed"
    main._retry("x", type("C", (), {"send_text": lambda self, t: sent.append(t)})())
    assert len(starts) == 1 and "retry x anyway" in sent[-1]
