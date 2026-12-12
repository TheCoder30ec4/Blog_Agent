"""Blog agent CLI: whatsapp-login | run | serve | resume | redo-media."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import threading
import traceback
from pathlib import Path

from agents.tools.whatsapp_tool import NullChannel, Reply, WhatsAppChannel, parse_reply
from agents.utils.settings import REPO_ROOT, get_settings
from workflow import build_graph, drain, drive, new_thread_id, redo_media, resume_pipeline, run_pipeline, sqlite_saver

SESSION = REPO_ROOT / "runs" / ".whatsapp" / "session.db"
_SECRET = re.compile(r"(?i)\b((?:api[_-]?)?key=)[^&\s'\")]+|\b(Bearer\s+)[A-Za-z0-9._~+/=-]+")


def redact(text: str) -> str:
    return _SECRET.sub(lambda m: (m.group(1) or m.group(2)) + "***", text)


class RedactFilter(logging.Filter):
    """Scrub api_key=/key= query params and Bearer tokens from every log line."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), None
        return True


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
    ch = WhatsAppChannel(_owner(), SESSION)
    ch.login()  # first run prints a QR; later runs reuse the saved session
    return ch


def _inj(channel, dry_run: bool = False) -> dict:
    return {"channel": channel, "dry_run": dry_run, "owner": get_settings().whatsapp_owner_number}


def _report(graph, tid: str) -> None:
    print(f"thread {tid}: {graph.get_state({'configurable': {'thread_id': tid}}).values.get('status')}")


def _run(args, graph, channel, *, dry_run: bool = False) -> None:
    tid = args.thread or new_thread_id()
    inj = _inj(channel, dry_run)
    res = run_pipeline(tid, getattr(args, "repo", None), topic=getattr(args, "topic", None), graph=graph, **inj)
    drive(graph, tid, res, **inj)
    _report(graph, tid)


def _redo(thread: str, graph, channel) -> None:
    inj = _inj(channel)
    try:
        res = redo_media(thread, graph=graph, **inj)
    except ValueError as e:
        channel.send_text(f"❌ {e}")
        return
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
    ch.send_text("✅ Blog agent connected to WhatsApp.")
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


def handle_message(text: str, action: str, args, graph, ch) -> None:
    """One WhatsApp command in `serve`: new <github url|link|topic> | redo-media <thread> | status."""
    word, _, rest = text.strip().partition(" ")
    word, rest = word.lower(), rest.strip()
    if word in ("new", "start"):
        args.thread, args.repo, args.topic = None, None, rest or None
        _run(args, graph, ch)
    elif word == "redo-media":
        if rest:
            _redo(rest, graph, ch)
        else:
            ch.send_text("Usage: redo-media <thread>")
    elif action == "status" or word == "status":
        ch.send_text("Idle. Send 'new <github url | link | topic>' to start.")


def cmd_serve(args) -> None:
    ch, graph = _open_channel(), build_graph(sqlite_saver())
    ch.send_text("Blog agent online. Send 'new', 'new <github url | link | topic>', 'redo-media <thread>' or 'status'.")
    try:
        while True:
            r = ch.wait_for_reply(60)
            if r is None:
                continue
            try:
                handle_message(r.text, r.action, args, graph, ch)
            except Exception as e:  # noqa: BLE001 — one failed run must not kill the server
                logging.getLogger(__name__).error("run failed: %s: %s", type(e).__name__, e)
                ch.send_text(f"❌ Run failed ({type(e).__name__}). Details are in the logs.")
    finally:
        _close(ch)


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
    Path(REPO_ROOT / "runs").mkdir(exist_ok=True)
    main()
