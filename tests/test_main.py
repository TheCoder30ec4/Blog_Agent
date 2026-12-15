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
