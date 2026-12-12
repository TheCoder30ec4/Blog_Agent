"""Blog agent CLI: whatsapp-login | run | serve | resume."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agents.tools.whatsapp_tool import NullChannel, Reply, WhatsAppChannel, parse_reply
from agents.utils.settings import REPO_ROOT, get_settings
from workflow import build_graph, drain, drive, new_thread_id, resume_pipeline, run_pipeline, sqlite_saver

SESSION = REPO_ROOT / "runs" / ".whatsapp" / "session.db"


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


def _run(args, graph, channel, *, dry_run: bool = False) -> None:
    tid = args.thread or new_thread_id()
    inj = {"channel": channel, "dry_run": dry_run, "owner": get_settings().whatsapp_owner_number}
    res = run_pipeline(tid, getattr(args, "repo", None), graph=graph, **inj)
    drive(graph, tid, res, **inj)
    print(f"thread {tid}: {graph.get_state({'configurable': {'thread_id': tid}}).values.get('status')}")


def cmd_login(_args) -> None:
    ch = _open_channel()
    ch.send_text("✅ Blog agent connected to WhatsApp.")
    print("logged in; test message sent")
    ch.close()


def cmd_run(args) -> None:
    ch = ConsoleChannel() if args.dry_run else _open_channel()
    _run(args, build_graph(sqlite_saver()), ch, dry_run=args.dry_run)


def cmd_serve(args) -> None:
    ch, graph = _open_channel(), build_graph(sqlite_saver())
    ch.send_text("Blog agent online. Send 'new' (or 'new <github url>') to start.")
    while True:
        r = ch.wait_for_reply(60)
        if r is None:
            continue
        word, _, rest = r.text.strip().partition(" ")
        if r.action == "status":
            ch.send_text("Idle. Send 'new' to start.")
        elif word.lower() in ("new", "start"):
            args.thread, args.repo = None, rest.strip() or None
            _run(args, graph, ch)


def cmd_resume(args) -> None:
    ch, graph = _open_channel(), build_graph(sqlite_saver())
    inj = {"channel": ch, "owner": get_settings().whatsapp_owner_number}
    drain(ch)  # stale messages answer earlier questions
    drive(graph, args.thread, resume_pipeline(args.thread, args.reply, graph=graph, **inj), **inj)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="blog-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("whatsapp-login", help="QR login + test message").set_defaults(fn=cmd_login)
    r = sub.add_parser("run", help="one run with WhatsApp human review")
    r.add_argument("--repo", help="GitHub repo URL (skips ranking)")
    r.add_argument("--thread", help="thread id (default: timestamp)")
    r.add_argument("--dry-run", action="store_true", help="console I/O, never publishes")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("serve", help="wait for 'new'/'start'/'status' on WhatsApp").set_defaults(fn=cmd_serve)
    rs = sub.add_parser("resume", help="continue a paused thread with a reply")
    rs.add_argument("thread")
    rs.add_argument("reply")
    rs.set_defaults(fn=cmd_resume)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    Path(REPO_ROOT / "runs").mkdir(exist_ok=True)
    main()
