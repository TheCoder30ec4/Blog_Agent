import logging
import multiprocessing
import os
from types import SimpleNamespace

import pytest

import main
from agents.utils.store import Store


def _hold(path, ready, release):
    f = main.acquire_lock(path)
    ready.set()
    release.wait(10)
    f.close()


def test_second_start_refused_and_lock_released_on_crash(tmp_path):
    lock = tmp_path / ".serve.lock"
    ctx = multiprocessing.get_context("fork")
    ready, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold, args=(lock, ready, release))
    p.start()
    assert ready.wait(10)
    with pytest.raises(SystemExit) as e:
        main.acquire_lock(lock)
    assert "Another" in str(e.value)
    p.kill()  # a crash: no cleanup runs, the OS frees the lock
    p.join()
    f = main.acquire_lock(lock)
    assert f.closed is False
    f.close()


def test_session_and_lock_follow_runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOG_AGENT_RUNS_DIR", str(tmp_path / "x"))
    assert main.session_path() == tmp_path / "x" / ".whatsapp" / "session.db"


def test_store_handler_redacts(tmp_path):
    s = Store(tmp_path / "a.sqlite")
    log = logging.getLogger("t.main.handler")
    log.propagate = False
    log.addHandler(main.StoreHandler(s, lambda: "run-1"))
    log.setLevel(logging.INFO)
    log.warning("GET https://x/y?api_key=SECRETVALUE99 failed")
    log.debug("not stored")
    (ev,) = s.events()
    assert ev["level"] == "warn" and ev["run_id"] == "run-1" and "SECRETVALUE99" not in ev["text"]
    s.close()


def test_dashboard_needs_strong_password(tmp_path):
    s = Store(tmp_path / "a.sqlite")
    cfg = SimpleNamespace(dashboard_password="short", dashboard_host="127.0.0.1", dashboard_port=0)
    assert main.start_dashboard(None, s, cfg) is None
    s.close()


def test_tracked_registers_run_and_failure(tmp_path, monkeypatch):
    class G:
        def get_state(self, cfg):
            return SimpleNamespace(next=("seo",), values={"status": "running", "draft": SimpleNamespace(title="T")})

    ch = SimpleNamespace(run_id="")
    with main._tracked(G(), "t1", "topic x", ch):
        assert ch.run_id == "t1"
    r = main.get_store().run("t1")
    assert (r["title"], r["stage"], r["status"]) == ("T", "seo", "running") and ch.run_id == ""
    with pytest.raises(RuntimeError), main._tracked(G(), "t2", "x", ch):
        raise RuntimeError("boom")
    assert main.get_store().run("t2")["status"] == "failed"
    assert os.environ["BLOG_AGENT_RUNS_DIR"]


def test_every_message_gets_an_answer():
    ch = SimpleNamespace(sent=[], send_text=lambda t: ch.sent.append(t))
    for text, action in [("hi", "unknown"), ("approve", "approve"), ("status", "status")]:
        main.handle_message(text, action, None, None, ch)
    assert len(ch.sent) == 3 and "Nothing is waiting" in ch.sent[1]


class _Hub:
    def __init__(self):
        self.sent = []

    def wait_for_reply(self, timeout_s):
        return None

    def send_text(self, t):
        self.sent.append(t)


def test_waiting_runs_found_announced_and_resumed_by_reply(tmp_path, monkeypatch):
    s = Store(tmp_path / "a.sqlite")
    monkeypatch.setattr(main, "find_waiting", lambda g, st: [
        {"run_id": "r-new", "title": "New one", "version": 15, "preview": "https://p.example/x"},
        {"run_id": "r-old", "title": "Old one", "version": 2, "preview": ""}])
    hub = _Hub()
    w = main._announce(None, s, hub)
    assert w.current == "r-new" and "run r-new" in hub.sent[0] and "https://p.example/x" in hub.sent[0]
    assert s.run("r-old")["stage"] == "review" and "resume <run>" in hub.sent[-1]
    got = []
    monkeypatch.setattr(main, "_resume_review", lambda rid, text, args, graph, ch, waiting: got.append((rid, text)) or waiting.items.pop(rid))
    main.handle_message("approve", "approve", None, None, hub, w)
    main.handle_message("resume r-old changes: shorter", "unknown", None, None, hub, w)
    main.handle_message("resume r-gone approve", "unknown", None, None, hub, w)
    assert got == [("r-new", "approve"), ("r-old", "changes: shorter")] and "Usage: resume" in hub.sent[-1]
    s.close()


def test_serve_sends_each_reply_to_its_run(tmp_path, monkeypatch):
    """Through the real hub and serve loop: a button goes to its own run, a plain 'changes:' to the newest."""
    s = Store(tmp_path / "a.sqlite")
    s.save_post("r-old", "blog", version=2, text="t", status="awaiting_review")
    got = []
    monkeypatch.setattr(main, "_resume_review", lambda rid, text, *a: got.append((rid, text)) or a[-1].items.pop(rid))
    monkeypatch.setattr(main, "find_waiting", lambda g, st: [
        {"run_id": r, "title": r, "version": 2, "preview": ""} for r in ("r-new", "r-old")])
    monkeypatch.setattr(main, "acquire_lock", lambda: None)
    monkeypatch.setattr(main, "get_store", lambda: s)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(whatsapp_owner_number=""))
    monkeypatch.setattr(main, "build_graph", lambda *_: None)
    monkeypatch.setattr(main, "sqlite_saver", lambda: None)

    def dash(hub, *_):
        hub.submit("approve")  # sent while starting: must not reach any draft
        real, todo = hub.wait_for_reply, [
            lambda: hub.submit("approve", run_id="r-old", version=2), lambda: hub.submit("changes: the pictures are wrong")]
        order = iter([todo[1], todo[0]])

        def wait(t):
            if t == 0:
                return real(0)
            if (f := next(order, None)) is None:
                raise KeyboardInterrupt
            f()
            return real(0)
        hub.wait_for_reply = wait
    monkeypatch.setattr(main, "start_dashboard", dash)
    with pytest.raises(KeyboardInterrupt):
        main.cmd_serve(None)
    assert got == [("r-new", "changes: the pictures are wrong"), ("r-old", "approve")]
    assert any("ignored 1 message" in m["text"] for m in s.messages())


def test_plain_approve_never_hits_unannounced_run():
    w = main.Waiting([])
    ch = _Hub()
    main.handle_message("approve", "approve", None, None, ch, w)
    assert "Nothing is waiting" in ch.sent[0]


def test_find_waiting_reads_checkpoint_threads(tmp_path, monkeypatch):
    import sqlite3
    con = sqlite3.connect(":memory:")
    con.execute("create table checkpoints(thread_id, checkpoint_id)")
    con.executemany("insert into checkpoints values(?,?)", [("old-run", "1"), ("t-b", "2")])
    graph = SimpleNamespace(checkpointer=SimpleNamespace(conn=con), get_state=lambda cfg: SimpleNamespace(
        values={"draft": SimpleNamespace(title="Legacy")},
        tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value={"kind": "review", "draft_version": 15, "preview_url": "http://x"})])
               if cfg["configurable"]["thread_id"] == "old-run" else SimpleNamespace(interrupts=[])]))
    s = Store(tmp_path / "b.sqlite")
    (w,) = main.find_waiting(graph, s)
    assert (w["run_id"], w["version"], w["title"], w["preview"]) == ("old-run", 15, "Legacy", "")
    s.close()


def test_leftover_approve_never_reaches_the_older_draft(monkeypatch):
    """Audit H1: once another run starts, a plain 'approve' must not publish the draft that waited before it."""
    got = []
    monkeypatch.setattr(main, "drive", lambda g, rid, *a, **k: got.append(rid))
    for first in ("new https://x.dev/a", "post topic", "redo-media t", "retry x", "resume b approve"):
        got.clear()
        w = main.Waiting([{"run_id": r, "title": r, "version": 1, "preview": ""} for r in ("a", "b")])
        for f in ("_run", "_redo", "_retry"):
            monkeypatch.setattr(main, f, lambda *a, **k: None)
        monkeypatch.setattr("workflow.resume_pipeline", lambda *a, **k: {})
        monkeypatch.setattr(main, "_inj", lambda *a, **k: {})
        ch = _Hub()
        args = SimpleNamespace(thread=None, repo=None, topic=None, networks=None)
        main.handle_message(first, "unknown", args, None, ch, w)
        main.handle_message("approve", "approve", args, None, ch, w)
        assert "a" not in got and "Nothing is waiting" in ch.sent[-1], first


def test_timed_out_review_can_be_resumed_by_name(monkeypatch):
    got = []
    monkeypatch.setattr(main, "find_waiting", lambda g, s: [{"run_id": "late", "title": "L", "version": 1, "preview": ""}])
    monkeypatch.setattr(main, "_resume_review", lambda rid, text, *a: got.append((rid, text)))
    main.handle_message("resume late approve", "unknown", None, None, _Hub(), main.Waiting([]))
    assert got == [("late", "approve")]


def test_doubled_retry_runs_once(monkeypatch):
    """Audit N2: the second, already queued 'retry x anyway' must not release the new claim and post again."""
    from agents.tools.whatsapp_tool import parse_reply

    n, ch = [], _Hub()
    q = [parse_reply("retry x anyway")]
    ch.wait_for_reply = lambda t: q.pop() if q else None
    monkeypatch.setattr(main, "_retry", lambda *a: n.append(a))
    main.handle_message("retry x anyway", "unknown", None, None, ch, main.Waiting([]))
    assert len(n) == 1 and not q and "ignored 1" in ch.sent[-1]


def test_announce_sends_the_waiting_post_texts_again(tmp_path, monkeypatch):
    """Audit B2: after a restart the owner must have been sent the exact text that an approve would post."""
    s = Store(tmp_path / "a.sqlite")
    s.save_post("r", "x", version=3, text="exact X text", status="awaiting_review")
    s.save_post("r", "linkedin", version=1, text="already posted", status="posted")
    monkeypatch.setattr(main, "find_waiting", lambda g, st: [{"run_id": "r", "title": "T", "version": 3, "preview": ""}])
    hub = _Hub()
    main._announce(None, s, hub)
    assert any("exact X text" in t and "v3" in t for t in hub.sent) and not any("already posted" in t for t in hub.sent)
