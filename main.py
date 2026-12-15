"""MarketMe CLI: whatsapp-login | run | serve | resume | redo-media."""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import re
import sys
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path

from agents.tools.channel_hub import ChannelHub
from dashboard import assistant
from agents.tools.whatsapp_tool import NullChannel, Reply, WhatsAppChannel, parse_reply
from agents.utils.settings import REPO_ROOT, get_settings
from agents.utils.store import get_store
from agents.tools.github_tool import recent_public_repos
from agents.tools.social_tool import publish_social
from contracts import SocialPost
from workflow import build_graph, drain, drive, new_thread_id, redo_media, resume_pipeline, run_pipeline, sqlite_saver



ALL = ["blog", "linkedin", "x"]
SOCIAL = ["linkedin", "x"]
HELP = ("MarketMe online. Send 'new <github url | link | topic>' (blog + LinkedIn + X), 'post <github url | link | topic>' "
        "(LinkedIn + X only), 'post my work', 'retry x|linkedin', 'redo-media <thread>' or 'status'.")


def runs_dir() -> Path:
    return Path(os.environ.get("BLOG_AGENT_RUNS_DIR") or REPO_ROOT / "runs")


def session_path() -> Path:
    return runs_dir() / ".whatsapp" / "session.db"


_SECRET = re.compile(r"(?i)\b((?:api[_-]?)?key=)[^&\s'\")]+|\b(Bearer\s+)[A-Za-z0-9._~+/=-]+")


def redact(text: str) -> str:
    from agents.utils.redact import redact as by_value  # also the bare values of the configured secrets

    return by_value(_SECRET.sub(lambda m: (m.group(1) or m.group(2)) + "***", text))


class RedactFilter(logging.Filter):
    """Scrub api_key=/key= query params and Bearer tokens from every log line."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), None
        return True


class StoreHandler(logging.Handler):
    """Write log records to the store as events (the store redacts them again)."""

    def __init__(self, store, run_id=lambda: "") -> None:
        super().__init__(level=logging.INFO)
        self.store, self.run_id = store, run_id

    def emit(self, record: logging.LogRecord) -> None:
        try:
            lvl = {"WARNING": "warn", "CRITICAL": "error"}.get(record.levelname, record.levelname.lower())
            self.store.add_event(redact(record.getMessage()), kind="log", level=lvl, run_id=self.run_id(),
                                 data={"logger": record.name})
        except Exception:  # noqa: BLE001  logging must never raise
            pass


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO)
    for h in logging.getLogger().handlers:
        h.addFilter(RedactFilter())
    for name in ("httpx", "httpcore"):  # their INFO lines carry full URLs
        logging.getLogger(name).setLevel(logging.WARNING)


class ConsoleChannel(NullChannel):
    """--dry-run: print messages, read replies from stdin. No network, no publish."""

    def send_text(self, text: str) -> None:
        super().send_text(text)
        print(f"[bot] {text}\n")

    def wait_for_reply(self, timeout_s: float) -> Reply | None:
        if timeout_s == 0:  # drain probe: never block on stdin
            return None
        try:
            return parse_reply(input("[you] "))
        except EOFError:
            return None


def _owner() -> str:
    n = get_settings().whatsapp_owner_number
    if not n:
        sys.exit("WHATSAPP_OWNER_NUMBER is not set (see .env.example)")
    return n


def _open_channel() -> WhatsAppChannel:
    ch = WhatsAppChannel(_owner(), session_path())
    ch.login()  # first run prints a QR; later runs reuse the saved session
    return ch


def _inj(channel, dry_run: bool = False) -> dict:
    return {"channel": channel, "dry_run": dry_run, "owner": get_settings().whatsapp_owner_number}


def _report(graph, tid: str) -> None:
    print(f"thread {tid}: {graph.get_state({'configurable': {'thread_id': tid}}).values.get('status')}")


def _sync_run(store, graph, tid: str) -> None:
    """Copy the checkpoint's next node and status into the runs table (the Runs page follows it)."""
    snap = graph.get_state({"configurable": {"thread_id": tid}})
    vals = snap.values or {}
    kw = {"stage": ",".join(snap.next) or "done", "status": str(vals.get("status") or "running")}
    if title := getattr(vals.get("draft"), "title", ""):
        kw["title"] = title
    store.upsert_run(tid, **kw)


@contextmanager
def _tracked(graph, tid: str, source: str, channel):
    """Register the run and keep its stage and status fresh while the body runs. Never raises by itself."""
    try:
        store = get_store()
        store.upsert_run(tid, title=source or tid, source=source, status="running", stage="starting")
    except Exception:  # noqa: BLE001  tracking must not stop a run
        yield
        return
    if hasattr(channel, "run_id"):
        channel.run_id = tid
    stop = threading.Event()

    def poll() -> None:
        while not stop.wait(2):
            try:
                _sync_run(store, graph, tid)
            except Exception:  # noqa: BLE001
                pass

    t = threading.Thread(target=poll, name="run-stage", daemon=True)
    t.start()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        stop.set()
        t.join(3)
        try:
            _sync_run(store, graph, tid)
        except Exception:  # noqa: BLE001
            pass
        if failed:
            store.upsert_run(tid, status="failed")
        if hasattr(channel, "run_id"):
            channel.run_id = ""


def _run(args, graph, channel, *, dry_run: bool = False) -> None:
    tid = args.thread or new_thread_id()
    inj = _inj(channel, dry_run)
    with _tracked(graph, tid, getattr(args, "topic", None) or getattr(args, "repo", None) or "", channel):
        res = run_pipeline(tid, getattr(args, "repo", None), topic=getattr(args, "topic", None), graph=graph,
                           networks=getattr(args, "networks", None), **inj)
        drive(graph, tid, res, **inj)
    _report(graph, tid)


def _redo(thread: str, graph, channel) -> None:
    inj = _inj(channel)
    try:
        res = redo_media(thread, graph=graph, **inj)
    except ValueError as e:
        channel.send_text(f"❌ {e}")
        return
    with _tracked(graph, thread, f"redo-media {thread}", channel):
        drive(graph, thread, res, **inj)
    _report(graph, thread)


def _close(ch) -> None:
    """Release the WhatsApp client so the process can exit, also after a failed run."""
    if hasattr(ch, "close"):
        ch.close()


def close_with_timeout(ch, timeout_s: float = 10) -> bool:
    """Close in a daemon thread; False if it is still blocked after timeout_s (neonize can hang)."""
    t = threading.Thread(target=_close, args=(ch,), daemon=True)
    t.start()
    t.join(timeout_s)
    return not t.is_alive()


def _finish(ch, code: int, timeout_s: float = 10) -> None:
    """End of a one-shot CLI command: close, flush logs, always hard-exit with code (1 if close hung).
    neonize's non-daemon threads keep the interpreter alive after a successful close (30 min hang seen)."""
    if not close_with_timeout(ch, timeout_s):
        logging.getLogger(__name__).warning("WhatsApp close timed out; forcing exit")
        code = 1
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def cmd_login(_args) -> None:
    ch = _open_channel()
    ch.send_text("✅ MarketMe connected to WhatsApp.")
    print("logged in; test message sent")
    ch.close()


def cmd_run(args) -> None:
    ch = ConsoleChannel() if args.dry_run else _open_channel()
    code = 1  # stays 1 if the graph raises (or is interrupted)
    try:
        _run(args, build_graph(sqlite_saver()), ch, dry_run=args.dry_run)
        code = 0
    except Exception:  # noqa: BLE001 — CLI boundary: show the traceback, then exit 1
        traceback.print_exc()
    finally:
        _finish(ch, code)


def cmd_redo(args) -> None:
    ch = _open_channel()
    code = 1  # stays 1 if the graph raises (or is interrupted)
    try:
        _redo(args.thread, build_graph(sqlite_saver()), ch)
        code = 0
    except Exception:  # noqa: BLE001 — CLI boundary: show the traceback, then exit 1
        traceback.print_exc()
    finally:
        _finish(ch, code)


def handle_message(text: str, action: str, args, graph, ch, waiting: Waiting | None = None) -> None:
    """One WhatsApp command in `serve`: new <github url|link|topic> | redo-media <thread> | status."""
    word, _, rest = text.strip().partition(" ")
    word, rest = word.lower(), rest.strip()
    if waiting and _waiting_reply(text.strip(), word, rest, args, graph, ch, waiting):
        return
    if waiting and waiting.current and word in ("new", "start", "post", "redo-media", "retry"):
        ch.send_text(f"The older draft still waits. Answer it with 'resume {waiting.current} <reply>'.")
        waiting.current = ""  # from here a plain "approve" can only mean the new run
    if word in ("new", "start", "post") and not (word == "post" and rest.lower() == "my work"):
        if word == "post" and not rest:
            ch.send_text("Usage: post <github url | link | topic>")
            return
        args.thread, args.repo, args.topic = None, None, rest or None
        args.networks = SOCIAL if word == "post" else ALL
        _run(args, graph, ch)
    elif word == "post":
        _post_my_work(args, graph, ch)
    elif word == "retry":
        _retry(rest.lower(), ch)
        _drop_queued(ch, "while I was posting")  # a doubled "retry" must not post twice
    elif word == "redo-media":
        if rest:
            _redo(rest, graph, ch)
        else:
            ch.send_text("Usage: redo-media <thread>")
    elif action == "status" or word == "status":  # serve loop is single-threaded: no run is active here
        try:
            snap = assistant.snapshot(get_store(), get_settings(), "n/a", runs_dir())
            ch.send_text("Idle, no run in progress.\n" + assistant.plain(snap))
        except Exception:  # noqa: BLE001  status must always answer
            ch.send_text("Idle. Send 'new <github url | link | topic>' to start.")
    else:  # every owner message gets an answer, also one that arrives with no run waiting for it
        ch.send_text("Nothing is waiting for review. " + HELP if action in ("approve", "changes", "stop", "choose")
                     else HELP)


def _post_my_work(args, graph, ch) -> None:
    """Posts (LinkedIn, X) about the owner's PUBLIC repos with commits in the last 7 days, one run each."""
    from nodes.select_repo_node import _github_owner

    try:
        repos = recent_public_repos(_github_owner({}), get_settings().github_token or None)
    except Exception as e:  # noqa: BLE001  the network and the owner lookup can fail in many ways
        ch.send_text(f"❌ Could not list your repos ({type(e).__name__}).")
        return
    if not repos:
        ch.send_text("No public repo of yours has commits in the last 7 days.")
        return
    ch.send_text("Public repos with commits this week: " + ", ".join(r.full_name for r in repos) + ". One review each.")
    for r in repos:
        args.thread, args.repo, args.topic, args.networks = None, r.url, None, SOCIAL
        _run(args, graph, ch)


def _retry(network: str, ch) -> None:
    """Try the newest post again if it failed before anything was clicked. An unconfirmed one needs the owner's word
    ('retry x anyway') that it is not on the profile."""
    network, _, word = network.partition(" ")
    if network not in SOCIAL:
        ch.send_text("Usage: retry x | retry linkedin")
        return
    store = get_store()
    row = next((p for p in store.posts(limit=500) if p["network"] == network), None)  # the newest only, never an older text
    if row and row["status"] == "unconfirmed" and word != "anyway":
        ch.send_text(f"I could not confirm this {network} post: {row['text'][:80]}…\nLook at your profile first. Only if it is NOT "
                     f"there, send 'retry {network} anyway'.")
        return
    if row and row["status"] == "unconfirmed":
        store.release_publish(row["run_id"], network)
        store.save_post(row["run_id"], network, version=row["version"], text=row["text"], status="failed", url="")
    elif not row or row["status"] != "failed":
        ch.send_text(f"Nothing to retry for {network}. (A post that could not be confirmed is never retried: look at your profile.)")
        return
    ch.send_text(f"Trying the {network} post of run {row['run_id']} again (v{row['version']}): {row['text'][:80]}…")
    post = SocialPost(network=network, text=row["text"], version=row["version"])
    res = publish_social(post, approved_version=row["version"], run_id=row["run_id"], store=store)
    ch.send_text(f"{network}: {res.status} {res.url or res.note}".strip())


def acquire_lock(path: Path | None = None):
    """Exclusive flock so two copies never share one WhatsApp session. The OS frees it on any exit or crash."""
    path = path or runs_dir() / ".serve.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")  # noqa: SIM115  held for the life of the process
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        sys.exit(f"Another `serve` already runs on this runs dir ({path.parent}). Two copies would break each "
                 "other's WhatsApp session. Stop it first.")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f


def start_dashboard(hub, store, settings):
    """Dashboard needs a strong password; without one the agent still runs. Returns the handle or None."""
    log = logging.getLogger(__name__)
    if len(settings.dashboard_password) < 16:
        log.error("dashboard NOT started: DASHBOARD_PASSWORD is missing or under 16 characters; the agent keeps running")
        return None
    try:
        from dashboard.server import start

        h = start(hub, store, settings)
        log.info("dashboard listening on %s:%s", settings.dashboard_host, settings.dashboard_port)
        return h
    except Exception as e:  # noqa: BLE001  a dashboard failure must not stop the agent
        log.error("dashboard failed to start: %s: %s", type(e).__name__, e)
        return None


def find_waiting(graph, store) -> list[dict]:
    """Runs paused at a review, newest first: from the store and from the 10 newest checkpoint threads
    (drafts made before the store existed). Each: run_id, title, version, preview."""
    from workflow import _config, _pending_payload

    ids = list(dict.fromkeys(p["run_id"] for p in store.posts(status="awaiting_review")))
    try:
        con = graph.checkpointer.conn
        rows = con.execute("select thread_id, max(checkpoint_id) from checkpoints group by thread_id "
                           "order by 2 desc limit 10").fetchall()
        ids += [r[0] for r in rows if r[0] not in ids]
    except Exception:  # noqa: BLE001  no checkpoint DB or a different saver: the store list alone
        pass
    out = []
    for rid in ids:
        try:
            pay = _pending_payload(graph, _config(rid, {}))
            if pay and pay.get("kind") == "review":
                vals = graph.get_state(_config(rid, {})).values or {}
                title = getattr(vals.get("draft"), "title", "") or (store.run(rid) or {}).get("title") or rid
                prev = str(pay.get("preview_url") or "")
                out.append({"run_id": rid, "title": title, "version": pay.get("draft_version"),
                            "preview": prev if prev.startswith("https://") else ""})
        except Exception:  # noqa: BLE001  one broken checkpoint must not stop serve
            continue
    return out


class Waiting:
    """Drafts waiting for the owner after a restart. The newest is `current`: a plain review reply goes there."""

    def __init__(self, items: list[dict]) -> None:
        self.items = {w["run_id"]: w for w in items}
        self.current = items[0]["run_id"] if items else ""


def _announce(graph, store, hub) -> Waiting:
    """One line per waiting run; they also show in Runs and Overview. Nothing is resumed until the owner replies."""
    w = Waiting(find_waiting(graph, store))
    for item in w.items.values():
        store.upsert_run(item["run_id"], title=item["title"], status="running", stage="review")
        hub.send_text(f"Waiting for you: \"{item['title']}\" draft v{item['version']}, run {item['run_id']}"
                      + (f", preview {item['preview']}" if item["preview"] else "") + ".")
        for p in store.posts(run_id=item["run_id"], status="awaiting_review"):
            if p["network"] in SOCIAL:  # the exact text again: it may never have arrived before the restart
                hub.send_text(f"{p['network']} post v{p['version']} of run {item['run_id']}:\n\n{p['text']}")
    if w.items:
        extra = len(w.items) > 1
        hub.send_text(f"Reply approve / changes: ... / stop for {w.current}" + ("; for the others send 'resume <run> <reply>'." if extra else "."))
    return w


def _drop_queued(ch, when: str) -> None:
    if n := drain(ch):
        ch.send_text(f"I ignored {n} message(s) sent {when}. Please send them again if you still want them.")


def _is_review_text(text: str) -> bool:
    from nodes.social_node import parse_package

    return parse_package(text)[0] != "unknown"


def _resume_review(rid: str, text: str, args, graph, ch, waiting: Waiting) -> None:
    from workflow import resume_pipeline

    w = waiting.items.pop(rid)
    waiting.current = ""  # a leftover "approve" must never reach another draft
    inj = _inj(ch)
    with _tracked(graph, rid, w["title"], ch):
        drive(graph, rid, resume_pipeline(rid, text, graph=graph, **inj), **inj)


def _waiting_reply(text: str, word: str, rest: str, args, graph, ch, waiting: Waiting) -> bool:
    """True when the message was a review reply for a run that was announced as waiting."""
    if word == "resume":
        rid, _, reply = rest.partition(" ")
        if rid not in waiting.items:  # e.g. a review that timed out after the start
            waiting.items.update({w["run_id"]: w for w in find_waiting(graph, get_store())})
        if rid in waiting.items and reply.strip():
            _resume_review(rid, reply.strip(), args, graph, ch, waiting)
        else:
            ch.send_text("Usage: resume <run id from the list> <approve | changes: ... | stop>")
        return True
    if waiting.current and _is_review_text(text):
        _resume_review(waiting.current, text, args, graph, ch, waiting)
        return True
    return False


def cmd_serve(args) -> None:
    from workflow import _reply_text

    lock = acquire_lock()  # noqa: F841  keep a reference
    settings, store = get_settings(), get_store()
    wa = WhatsAppChannel(settings.whatsapp_owner_number, session_path()) if settings.whatsapp_owner_number else None
    hub = ChannelHub(wa, store)
    hub.assistant = lambda q, hist: assistant.answer(q, hist, store, settings, hub.whatsapp_state()["state"], runs_dir())
    logging.getLogger().addHandler(StoreHandler(store, lambda: hub.run_id))
    if wa:
        wa.start()
        wa.watch()
    else:
        logging.getLogger(__name__).warning("WHATSAPP_OWNER_NUMBER is not set: serving the dashboard only")
    dash = start_dashboard(hub, store, settings)
    graph = build_graph(sqlite_saver())
    hub.send_text(HELP)
    try:
        waiting = _announce(graph, store, hub)
        _drop_queued(hub, "while I was starting")  # it can't be an answer to a draft announced just now
        while True:
            r = hub.wait_for_reply(60)
            if r is None:
                continue
            try:
                handle_message(_reply_text(r), r.action, args, graph, hub, waiting)  # keeps the 'changes:' prefix
            except Exception as e:  # noqa: BLE001 — one failed run must not kill the server
                logging.getLogger(__name__).error("run failed: %s: %s", type(e).__name__, e)
                hub.send_text(f"❌ Run failed ({type(e).__name__}). Details are in the logs.")
    finally:
        if dash:
            dash.stop()
        if wa:
            _close(wa)


def cmd_resume(args) -> None:
    ch, graph = _open_channel(), build_graph(sqlite_saver())
    inj = {"channel": ch, "owner": get_settings().whatsapp_owner_number}
    try:
        drain(ch)  # stale messages answer earlier questions
        drive(graph, args.thread, resume_pipeline(args.thread, args.reply, graph=graph, **inj), **inj)
    finally:
        _close(ch)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="blog-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whatsapp-login", help="QR login + test message").set_defaults(fn=cmd_login)
    r = sub.add_parser("run", help="one run with WhatsApp human review")
    r.add_argument("--repo", help="GitHub repo URL (skips ranking)")
    r.add_argument("--topic", help="link or free-text topic: web research instead of a repo (a GitHub URL = repo run)")
    r.add_argument("--thread", help="thread id (default: timestamp)")
    r.add_argument("--dry-run", action="store_true", help="console I/O, never publishes")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("serve", help="WhatsApp: 'new <url|topic>' / 'redo-media <thread>' / 'status'").set_defaults(fn=cmd_serve)
    rs = sub.add_parser("resume", help="continue a paused thread with a reply")
    rs.add_argument("thread")
    rs.add_argument("reply")
    rs.set_defaults(fn=cmd_resume)
    rm = sub.add_parser("redo-media", help="rebuild media of a published thread; update site + Dev.to on approve")
    rm.add_argument("thread")
    rm.set_defaults(fn=cmd_redo)
    args = p.parse_args(argv)
    setup_logging()
    args.fn(args)


if __name__ == "__main__":
    runs_dir().mkdir(parents=True, exist_ok=True)
    main()
