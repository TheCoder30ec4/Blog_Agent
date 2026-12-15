"""Store, redaction, settings and old-data loading. Offline."""

from __future__ import annotations

import threading

import pytest

from agents.utils.redact import redact
from agents.utils.settings import load_settings
from agents.utils.store import Store, get_store
from contracts import BrowserResult, Draft, MediaItem, SimReport, StyleChoice


def _threads(n, fn):
    ts = [threading.Thread(target=fn, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]


def test_many_threads_write():
    st = get_store()
    _threads(16, lambda i: [st.add_event(f"e{i}-{j}", run_id="r") for j in range(25)])
    assert len(st.events(limit=1000)) == 400
    ids = [e["id"] for e in st.events(limit=1000)]
    assert ids == sorted(ids)
    assert len(st.events(newest=True, limit=5)) == 5
    assert st.events(newest=True, limit=2)[-1]["id"] == ids[-1]
    assert st.events(after_id=ids[-3]) and len(st.events(after_id=ids[-3])) == 2


def test_claim_publish_single_winner_threads(tmp_path):
    st = get_store()
    wins = []
    _threads(20, lambda i: wins.append(st.claim_publish("r1", "x", 1)))
    assert wins.count(True) == 1
    assert st.publish_claim("r1", "x")["version"] == 1
    st.release_publish("r1", "x")
    assert st.claim_publish("r1", "x", 2) is True
    assert st.claim_publish("r1", "linkedin", 1) is True


def test_claim_publish_two_instances_one_file(tmp_path):
    a, b = Store(tmp_path / "s.sqlite"), Store(tmp_path / "s.sqlite")
    wins = []
    _threads(10, lambda i: wins.append((a if i % 2 else b).claim_publish("r", "linkedin", 3)))
    assert wins.count(True) == 1
    a.close()
    b.close()


def test_redaction(monkeypatch):
    monkeypatch.setenv("WHATSAPP_OWNER_NUMBER", "15551234567")
    from agents.utils.settings import get_settings

    get_settings.cache_clear()
    st = get_store()
    st.add_event("sk-test-secret and 15551234567 and cf-secret-test", data={"k": "gh-secret-test"})
    st.add_message("see https://x.test/a?api_key=abc123&b=1 Bearer tok.en-1 jev_ABC_def", direction="in", via="agent")
    st.save_post("r", "x", version=1, text="hi 15551234567", status="draft", sim={"note": "sk-test-secret"})
    e = st.events()[0]
    assert "sk-test-secret" not in e["text"] and "15551234567" not in e["text"] and "cf-secret-test" not in e["text"]
    assert e["data"] == {"k": "***"}
    m = st.messages()[0]["text"]
    assert "abc123" not in m and "tok.en-1" not in m and "jev_ABC_def" not in m and "b=1" in m
    p = st.get_post("r", "x")
    assert "1555" not in p["text"] and p["sim"] == {"note": "***"}
    assert redact("short a1b2c") == "short a1b2c"  # secrets under 6 chars: none configured anyway


def test_recent_media_window():
    st = get_store()
    for i in range(12):
        st.use_media(f"r{i}", f"k{i}", "photo")
        st.use_media(f"r{i}", f"g{i}", "meme", template="drake")
    keys = {m["key"] for m in st.recent_media(posts=3)}
    assert keys == {"k9", "g9", "k10", "g10", "k11", "g11"}
    assert not any(m["run_id"] == "r11" for m in st.recent_media(posts=3, exclude_run="r11"))
    assert len({m["run_id"] for m in st.recent_media()}) == 10
    assert st.recent_media(posts=2)[0]["key"] == "g11"
    assert st.recent_media(posts=2)[0]["template"] == "drake"


def test_recent_styles_window_latest_per_run_wins():
    st = get_store()
    for i in range(7):
        st.use_style(f"r{i}", StyleChoice(format="old", opening="o", cover_style="c"))
        st.use_style(f"r{i}", StyleChoice(format=f"f{i}", opening=f"o{i}", cover_style="c"))
    got = st.recent_styles()
    assert [s.format for s in got] == ["f6", "f5", "f4", "f3", "f2"]
    assert [s.format for s in st.recent_styles(posts=2, exclude_run="r6")] == ["f5", "f4"]


def test_runs_posts_sims_browser_tasks():
    st = get_store()
    st.upsert_run("r", title="T", status="running")
    st.upsert_run("r", stage="writing")
    assert st.run("r")["title"] == "T" and st.run("r")["stage"] == "writing"
    assert st.run("nope") is None and len(st.runs()) == 1
    st.save_post("r", "x", version=1, text="a", status="draft")
    st.save_post("r", "x", version=2, text="b", status="approved")
    assert len(st.posts(run_id="r")) == 1 and st.get_post("r", "x")["version"] == 2
    assert st.posts(status="draft") == []
    st.add_sim("r", SimReport(network="x", status="done", score=70, passed=True))
    assert st.sims(run_id="r")[0]["score"] == 70
    tid = st.add_browser_task("r", "research", "https://dev.to", "find")
    st.finish_browser_task(tid, BrowserResult(status="done", summary="ok", cost_usd=0.1))
    t = st.browser_tasks()[0]
    assert t["status"] == "done" and t["result"]["summary"] == "ok"
    assert BrowserResult(status="done").ok and not BrowserResult(status="blocked").ok


def test_messages_validate_and_prune():
    st = get_store()
    with pytest.raises(ValueError):
        st.add_message("x", direction="sideways", via="agent")
    with pytest.raises(ValueError):
        st.add_message("x", direction="in", via="smoke")
    st.add_message("hi", direction="out", via="dashboard", delivered=False)
    assert st.messages()[0]["delivered"] is False
    st.add_event("old")
    assert st.prune(days=-1) == 1 and st.messages()


def test_models_load_without_new_fields():
    d = Draft.model_validate({"title": "t", "slug": "s", "markdown": "m"})
    assert d.cover_style == ""
    m = MediaItem.model_validate({"kind": "photo", "url": "u"})
    assert m.template == ""
    with pytest.raises(ValueError):
        SimReport(network="x", score=101)


def test_settings_defaults_and_numbers(monkeypatch):
    s = load_settings()
    assert (s.mirofish_bar, s.mirofish_agents, s.mirofish_rounds, s.mirofish_timeout_s) == (50, 10, 3, 900)
    assert (s.dashboard_host, s.dashboard_port, s.app_name, s.mirofish_url) == ("127.0.0.1", 8080, "MarketMe", "")
    assert "dev.to" in s.research_hosts and len(s.research_hosts) == 6
    monkeypatch.setenv("MIROFISH_ROUNDS", "abc")
    monkeypatch.setenv("DASHBOARD_PORT", "70000")
    monkeypatch.setenv("RESEARCH_SITES", " A.com , ,b.org")
    s = load_settings()
    with pytest.raises(ValueError, match="MIROFISH_ROUNDS must be a whole number"):
        _ = s.mirofish_rounds
    with pytest.raises(ValueError, match="DASHBOARD_PORT must be between"):
        _ = s.dashboard_port
    assert s.research_hosts == ("a.com", "b.org")


def test_browser_cf_keys_survive_groq(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key-test")
    s = load_settings()
    assert s.cf_access_client_id == "" and s.cf_access_client_secret == ""
    assert s.browser_cf_access_client_id == "cf-id-test"
    assert s.browser_cf_access_client_secret == "cf-secret-test"
    monkeypatch.setenv("BROWSER_CF_ACCESS_CLIENT_ID", "own-id-test")
    assert load_settings().browser_cf_access_client_id == "own-id-test"
    assert "cf-secret-test" not in repr(s)


def test_redact_survives_broken_settings(monkeypatch, tmp_path):
    from agents.utils.settings import get_settings

    env = tmp_path / "f.env"
    env.write_text("DEVTO_API_KEY=file-secret-value\n")
    monkeypatch.setenv("BLOG_AGENT_ENV", str(env))
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    get_settings.cache_clear()
    with pytest.raises(ValueError):
        get_settings()
    st = get_store()
    st.add_event("a sk-test-secret b file-secret-value c Bearer abc.def")
    t = st.events()[0]["text"]
    assert t == "a *** b *** c Bearer ***"


def test_secret_with_json_special_chars(monkeypatch):
    from agents.utils.settings import get_settings

    sec = 'pa"ss\\wo\nrd'
    monkeypatch.setenv("GITHUB_TOKEN", sec)
    get_settings.cache_clear()
    st = get_store()
    st.add_event("x", data={"v": f"is {sec}!", sec: [sec]})
    st.save_post("r", "x", version=1, text="t", status="d", sim={"n": sec})
    d = st.events()[0]["data"]
    assert d == {"v": "is ***!", "***": ["***"]}
    assert st.get_post("r", "x")["sim"] == {"n": "***"}
