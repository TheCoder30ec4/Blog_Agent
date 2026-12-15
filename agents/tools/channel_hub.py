"""One conversation over WhatsApp and the dashboard (implements the Channel protocol).

Every message, both ways, is stored first. WhatsApp is best effort: a drop or an error is logged
and never loses a message or stops a run.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path

from agents.tools.whatsapp_tool import Channel, Reply, parse_reply

log = logging.getLogger(__name__)

MIRROR = "🖥️ "
MAX_TEXT = 4000
AWAITING = "awaiting_review"
COMMANDS = {"new", "start", "post", "retry", "redo-media", "resume"}
# While a draft waits, only a clear question about the system goes to the assistant: anything that can be
# feedback on the draft stays with the review.
_SYSTEM = re.compile(r"\b(status|runs?|failed|failures?|errors?|browser|health|tokens?|links?|mirofish|whatsapp)\b", re.I)
_QUESTION = re.compile(r"\b(what|which|how many|how much|where|show|list|did|any|tell me)\b|^(is|are)\b|\?\s*$", re.I)
_DRAFT = re.compile(r"\b(fix|change|make|add|remove|rewrite|update|use|replace|shorten|draft|intro|title|headline|hook|tone|paragraph|sentence|section|shorter|longer|image|cover|"
                    r"post|version)\b", re.I)
ASK_LIMIT, ASK_WINDOW = 20, 600


_APPROVES = re.compile(r"\s*(resume\s+\S+\s+)?approve", re.I)


class StaleVersion(Exception):
    """The version the owner clicked is not the one awaiting review any more."""


class ChannelHub:
    def __init__(self, whatsapp: Channel | None, store, assistant=None, connect_wait_s: float = 20) -> None:
        self.wa = whatsapp
        self.store = store
        self.assistant = assistant  # fn(question, history) -> str; read only
        self.connect_wait_s = connect_wait_s
        self._out: queue.Queue = queue.Queue(maxsize=200)
        self._sender: threading.Thread | None = None
        self._asks: deque[float] = deque()
        self._missed = False  # a message of ours did not reach WhatsApp and the owner was not told yet
        self._asking = threading.Lock()
        self.run_id = ""  # set by main while a run is active; tags messages
        self._q: queue.Queue[Reply] = queue.Queue()
        self._echo: deque[str] = deque(maxlen=100)  # texts we sent to WhatsApp, to drop their echo
        self._lock = threading.Lock()
        if whatsapp is not None and hasattr(whatsapp, "on_text"):
            whatsapp.on_text = self.from_whatsapp

    # -- state ------------------------------------------------------------
    def whatsapp_state(self) -> dict:
        if self.wa is None:
            return {"state": "off", "qr": None}
        return {"state": getattr(self.wa, "state", "connected"), "qr": getattr(self.wa, "qr", None)}

    def _connected(self) -> bool:
        return self.wa is not None and self.whatsapp_state()["state"] == "connected"

    def reconnect(self) -> None:
        if self.wa is not None and hasattr(self.wa, "reconnect"):
            self.wa.reconnect()

    # -- whatsapp side ----------------------------------------------------
    def _enqueue(self, item: tuple) -> None:
        """Hand a WhatsApp send to the one ordered background sender. Never blocks the caller."""
        if self.wa is None:
            return
        with self._lock:
            if self._sender is None:
                self._sender = threading.Thread(target=self._send_loop, name="wa-sender", daemon=True)
                self._sender.start()
        try:
            self._out.put_nowait(item)
        except queue.Full:  # WhatsApp is down for good: the message stays in the store as not delivered
            self._missed = True

    def _send_loop(self) -> None:
        while True:
            kind, payload, mid = self._out.get()
            try:
                end = time.monotonic() + self.connect_wait_s
                while self.whatsapp_state()["state"] == "connecting" and time.monotonic() < end:
                    time.sleep(0.1)
                sent = self._connected() and self._deliver(kind, payload)
                if not sent:
                    self._missed = True
                elif kind == "notice":
                    self._missed = False
                if sent and mid:
                    self.store._run("UPDATE messages SET delivered=1 WHERE id=?", (mid,))  # noqa: SLF001
            finally:
                self._out.task_done()

    def _deliver(self, kind: str, payload) -> bool:
        try:
            if kind == "doc":
                self.wa.send_document(*payload)
            else:
                with self._lock:
                    self._echo.append(payload.strip())
                self.wa.send_text(payload)
            return True
        except Exception as e:  # noqa: BLE001  WhatsApp must never stop a run
            self.store.add_event(f"whatsapp send failed: {type(e).__name__}", level="warn", kind="whatsapp")
            return False

    def flush(self, timeout_s: float = 5) -> None:
        """Wait until queued WhatsApp sends are done (tests, shutdown). Bounded."""
        end = time.monotonic() + timeout_s
        while self._out.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.02)

    def from_whatsapp(self, text: str) -> None:
        """Owner text from WhatsApp: stored, queued. Our own mirrored text is not a command."""
        text = (text or "").strip()[:MAX_TEXT]
        if not text:
            return
        with self._lock:
            echo = text in self._echo
        if text.startswith(MIRROR.strip()) or echo:
            return
        self.store.add_message(text, direction="in", via="whatsapp", run_id=self.run_id)
        if (self._out.unfinished_tasks or self._missed) and _APPROVES.match(text):
            self._tell_missed("Not approved yet: some of my messages had not reached WhatsApp when you wrote. "
                           "Check the newest draft here or on the dashboard, then approve again.")
            return
        self._route(text)

    def _tell_missed(self, text: str) -> None:
        """Only this notice, once it has really arrived, lets the next WhatsApp approve through."""
        mid = self.store.add_message(text, direction="out", via="agent", run_id=self.run_id, delivered=False)
        self._enqueue(("notice", text, mid))

    # -- Channel protocol -------------------------------------------------
    def send_text(self, text: str) -> None:
        mid = self.store.add_message(text, direction="out", via="agent", run_id=self.run_id, delivered=False)
        self._enqueue(("text", text, mid))

    def send_document(self, path: Path, caption: str) -> None:
        mid = self.store.add_message(caption, direction="out", via="agent", run_id=self.run_id,
                                     document=Path(path).name, delivered=False)
        self._enqueue(("doc", (path, caption), mid))

    def wait_for_reply(self, timeout_s: float) -> Reply | None:
        try:
            return self._q.get(timeout=max(0.0, timeout_s or 0))
        except queue.Empty:
            return None

    # -- dashboard side ---------------------------------------------------
    def awaiting(self, run_id: str = "") -> list[dict]:
        return self.store.posts(run_id=run_id or None, status=AWAITING)

    def submit(self, text: str, *, via: str = "dashboard", run_id: str = "", version: int | None = None,
               network: str | None = None) -> None:
        """network: compare `version` with that network's post only (else with any post awaiting review)."""
        text = (text or "").strip()
        if not text:
            raise ValueError("empty message")
        if len(text) > MAX_TEXT:
            raise ValueError("message too long")
        live = {p["version"] for p in self.awaiting(run_id) if network in (None, p["network"])}
        if version is not None and int(version) not in live:
            raise StaleVersion(f"version {version} is not awaiting review")
        target = text
        if run_id and run_id != self.run_id:  # a button of another run must never answer the current one
            if self.run_id:
                raise StaleVersion(f"run {self.run_id} is in progress; finish or stop it first, then answer {run_id}")
            target = f"resume {run_id} {text}"
        self.store.add_message(text, direction="in", via=via, run_id=run_id or self.run_id)
        self._route(target)  # the reply is queued before the mirror goes out
        self._enqueue(("text", MIRROR + text, 0))

    # -- routing ----------------------------------------------------------
    def route(self, text: str) -> tuple[str, str]:
        """("queue", text) for the run / serve loop, ("ask", question) for the read-only assistant.
        Order: commands and review grammar; 'ask'/'?'/'status'; no draft waiting -> assistant; else system questions."""
        t = " ".join((text or "").split())
        first = t.split(" ", 1)[0].lower()
        if first in COMMANDS:
            return "queue", t
        try:
            from nodes.social_node import parse_package
            grammar = parse_package(t)[0] != "unknown"
        except Exception:  # noqa: BLE001  fall back to the basic grammar
            grammar = False
        r = parse_reply(t)
        if grammar or r.action in ("approve", "changes", "choose", "stop"):
            return "queue", t
        low = t.lower()
        if r.action == "status":
            return "ask", "status"
        if first == "ask" or t.startswith("?"):
            return "ask", t[3:].strip() if first == "ask" else t[1:].strip()
        if not self.awaiting():
            return "ask", t
        if _SYSTEM.search(t) and _QUESTION.search(low) and not _DRAFT.search(low):
            return "ask", t
        return "queue", t

    def _route(self, text: str) -> None:
        kind, body = self.route(text)
        if kind == "queue" or self.assistant is None:
            self._q.put(parse_reply(text))
            return
        threading.Thread(target=self.ask, args=(body,), name="assistant", daemon=True).start()

    def ask(self, question: str) -> None:
        """Answer one question off the run's thread. Never touches the review queue; errors become a message."""
        now = time.monotonic()
        with self._lock:
            while self._asks and now - self._asks[0] > ASK_WINDOW:
                self._asks.popleft()
            limited = len(self._asks) >= ASK_LIMIT
        if limited:
            return self.send_text("Too many questions in a short time; try again in a few minutes.")
        if not self._asking.acquire(blocking=False):
            return self.send_text("Still answering your last question; ask again in a moment.")
        try:
            with self._lock:
                self._asks.append(now)
            hist = self.store.messages(limit=7, newest=True)[:-1]  # the question itself is the last one
            try:
                out = self.assistant(question or "status", hist)
            except Exception as e:  # noqa: BLE001
                log.warning("assistant failed: %s", type(e).__name__)
                out = f"I could not answer that ({type(e).__name__})."
            self.send_text(out)
        finally:
            self._asking.release()
