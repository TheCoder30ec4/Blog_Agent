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
_DRAFT = re.compile(r"\b(draft|intro|title|headline|hook|tone|paragraph|sentence|section|shorter|longer|image|cover|"
                    r"post|version)\b", re.I)
ASK_LIMIT, ASK_WINDOW = 20, 600


class StaleVersion(Exception):
    """The version the owner clicked is not the one awaiting review any more."""


class ChannelHub:
    def __init__(self, whatsapp: Channel | None, store, assistant=None, connect_wait_s: float = 20) -> None:
        self.wa = whatsapp
        self.store = store
        self.assistant = assistant  # fn(question, history) -> str; read only
        self.connect_wait_s = connect_wait_s
        self._asks: deque[float] = deque()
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
    def _wait_connected(self) -> None:
        """A message sent while WhatsApp is still connecting waits for it (bounded), so it is not lost."""
        end = time.monotonic() + self.connect_wait_s
        while (self.wa is not None and self.whatsapp_state()["state"] == "connecting"
               and time.monotonic() < end):
            time.sleep(0.1)

    def _to_whatsapp(self, text: str) -> bool:
        self._wait_connected()
        if not self._connected():
            return False
        try:
            with self._lock:
                self._echo.append(text.strip())
            self.wa.send_text(text)
            return True
        except Exception as e:  # noqa: BLE001  WhatsApp must never stop a run
            self.store.add_event(f"whatsapp send failed: {type(e).__name__}", level="warn", kind="whatsapp")
            return False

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
        self._route(text)

    # -- Channel protocol -------------------------------------------------
    def send_text(self, text: str) -> None:
        self._wait_connected()
        self.store.add_message(text, direction="out", via="agent", run_id=self.run_id,
                               delivered=self._connected())
        self._to_whatsapp(text)

    def send_document(self, path: Path, caption: str) -> None:
        self._wait_connected()
        self.store.add_message(caption, direction="out", via="agent", run_id=self.run_id,
                               document=Path(path).name, delivered=self._connected())
        if self._connected():
            try:
                self.wa.send_document(path, caption)
            except Exception as e:  # noqa: BLE001
                self.store.add_event(f"whatsapp document failed: {type(e).__name__}", level="warn", kind="whatsapp")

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
        self.store.add_message(text, direction="in", via=via, run_id=run_id or self.run_id)
        self._to_whatsapp(MIRROR + text)
        self._route(text)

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
        while self._asks and now - self._asks[0] > ASK_WINDOW:
            self._asks.popleft()
        if len(self._asks) >= ASK_LIMIT:
            return self.send_text("Too many questions in a short time; try again in a few minutes.")
        if not self._asking.acquire(blocking=False):
            return self.send_text("Still answering your last question; ask again in a moment.")
        try:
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
