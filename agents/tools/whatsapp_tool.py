"""WhatsApp channel (neonize, WhatsApp Web multi-device) + offline NullChannel.

Owner-only: messages from any number other than the owner are ignored.
neonize is imported lazily (needs libmagic + a native lib), so importing this
module and building a channel never opens a socket.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

log = logging.getLogger(__name__)

MAX_CHARS = 3500
DEFAULT_SESSION = Path("runs/.whatsapp/session.db")


@dataclass
class Reply:
    action: Literal["approve", "changes", "choose", "status", "stop", "unknown"]
    text: str = ""
    choice: int | None = None


_APPROVE = {"approve", "approved"}  # publishing needs the word itself: "ok" or "yes" may answer something else
_STOP = {"stop", "cancel"}
_CHANGES = re.compile(r"^(?:changes?|fix)\b\s*[:\-]?\s*(.+)$", re.I | re.S)
_CHOOSE = re.compile(r"^(?:#|pick\s+#?|option\s+#?|choose\s+#?|repo\s+#?)?\s*([123])\.?$", re.I)


def parse_reply(text: str) -> Reply:
    t = (text or "").strip()
    low = t.lower().rstrip("!. ")
    if low in _APPROVE:
        return Reply("approve", t)
    if low == "status":
        return Reply("status", t)
    if low in _STOP:
        return Reply("stop", t)
    if m := _CHOOSE.match(low):
        return Reply("choose", t, int(m.group(1)))
    if m := _CHANGES.match(t):
        return Reply("changes", m.group(1).strip())
    return Reply("unknown", t)


class Channel(Protocol):
    def send_text(self, text: str) -> None: ...
    def send_document(self, path: Path, caption: str) -> None: ...
    def wait_for_reply(self, timeout_s: float) -> Reply | None: ...


class NullChannel:
    """Offline channel. `.sent` holds ("text", str) / ("document", (path, caption)).

    Same shape as the conftest `null_channel` fixture; `replies` is the scripted
    queue (also exposed as `scripted_replies`).
    """

    def __init__(self, replies: list[Reply | None] | None = None) -> None:
        self.sent: list[tuple[str, Any]] = []
        self.replies: list[Reply | None] = list(replies or [])

    @property
    def scripted_replies(self) -> list[Reply | None]:
        return self.replies

    def send_text(self, text: str) -> None:
        self.sent.append(("text", text))

    def send_document(self, path: Path, caption: str) -> None:
        self.sent.append(("document", (path, caption)))

    def wait_for_reply(self, timeout_s: float) -> Reply | None:
        return self.replies.pop(0) if self.replies else None


def split_message(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split on newlines where possible; hard-cut overlong lines."""
    chunks: list[str] = []
    cur = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if cur and len(cur) + 1 + len(line) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    chunks.append(cur)
    return [c for c in chunks if c] or [""]


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


class WhatsAppChannel:
    def __init__(
        self,
        owner_number: str,
        session_path: Path = DEFAULT_SESSION,
        status_provider: Callable[[], str] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self.owner = _digits(owner_number)
        if not self.owner:
            raise ValueError("owner_number must contain digits (E.164)")
        self.session_path = Path(session_path)
        self.status_provider = status_provider
        self.on_text = on_text  # set by the hub: gets the raw owner text instead of the reply queue
        self.state = "connecting"  # connecting | qr | connected | disconnected
        self.qr: str | None = None  # latest pairing code, drawn by the dashboard
        self._replies: queue.Queue[Reply] = queue.Queue()
        self._connected = threading.Event()
        self._client: Any = None
        self._thread: threading.Thread | None = None
        self._seen: deque[str] = deque(maxlen=200)  # message-id dedupe

    # -- incoming ---------------------------------------------------------
    def _is_owner(self, src: Any) -> bool:
        if getattr(src, "IsFromMe", False) or getattr(src, "IsGroup", False):
            return False
        chat = getattr(src, "Chat", None)
        server = getattr(chat, "Server", "") or ""
        if server in ("g.us", "broadcast") or getattr(chat, "User", "") == "status":
            return False
        # sender may be a LID; SenderAlt then carries the phone JID
        users = {getattr(getattr(src, n, None), "User", "") for n in ("Sender", "SenderAlt")}
        return self.owner in users

    def _on_message(self, _client: Any, ev: Any) -> None:
        try:
            info = ev.Info
            if not self._is_owner(info.MessageSource):
                return
            mid = getattr(info, "ID", "")
            if mid:
                if mid in self._seen:
                    return
                self._seen.append(mid)
            m = ev.Message
            text = getattr(m, "conversation", "") or getattr(getattr(m, "extendedTextMessage", None), "text", "")
            if not text:
                return
            if self.on_text:
                self.on_text(text)
                return
            reply = parse_reply(text)
            self._replies.put(reply)
            if reply.action == "status" and self.status_provider:
                self.send_text(self.status_provider())
        except Exception:  # never kill the event thread
            log.exception("whatsapp message handler failed")

    def wait_for_reply(self, timeout_s: float) -> Reply | None:
        try:
            return self._replies.get(timeout=timeout_s)
        except queue.Empty:
            return None

    # -- lifecycle --------------------------------------------------------
    def _ensure_client(self) -> Any:
        if self._client is None:
            from neonize.client import NewClient
            from neonize.events import ConnectedEv, DisconnectedEv, MessageEv

            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            c = NewClient(str(self.session_path))
            c.event(ConnectedEv)(self._on_connected)
            c.event(DisconnectedEv)(self._on_disconnected)
            c.qr(self._on_qr)
            c.event(MessageEv)(self._on_message)
            self._client = c
        return self._client

    def _on_connected(self, _c: Any = None, _e: Any = None) -> None:
        self.state, self.qr = "connected", None
        self._connected.set()

    def _on_disconnected(self, _c: Any = None, _e: Any = None) -> None:
        self.state = "disconnected"
        self._connected.clear()

    def _on_qr(self, _c: Any, data: bytes | str) -> None:
        self.qr = data.decode() if isinstance(data, bytes) else str(data)
        self.state = "qr"
        try:  # first run from a terminal: show it there too
            import segno

            segno.make_qr(self.qr).terminal(compact=True)
        except Exception:  # noqa: BLE001  the dashboard draws it anyway
            pass

    def start(self) -> None:
        """Connect in a background thread without waiting. Safe to call again after a drop."""
        if self._thread is not None and self._thread.is_alive():
            return
        c = self._ensure_client()
        if self.state != "qr":
            self.state = "connecting"
        self._thread = threading.Thread(target=self._connect, args=(c,), name="whatsapp", daemon=True)
        self._thread.start()

    def _connect(self, c: Any) -> None:
        try:
            c.connect()
        except Exception:  # noqa: BLE001  never kill the thread silently; reconnect() retries
            log.exception("whatsapp connection ended")
        if self.state != "connected":
            self.state = "disconnected"

    def reconnect(self) -> None:
        """Start a new connection if the old one is gone (called by the watchdog and the dashboard)."""
        if self.state != "connected":
            self.start()

    def watch(self, every_s: float = 30) -> None:
        """Daemon thread: reconnect whenever the link is down."""
        def loop() -> None:
            while True:
                time.sleep(every_s)
                try:
                    self.reconnect()
                except Exception:  # noqa: BLE001
                    log.exception("whatsapp reconnect failed")

        threading.Thread(target=loop, name="whatsapp-watch", daemon=True).start()

    def login(self, timeout_s: float = 180) -> None:
        """Connect in a background thread; neonize prints the QR to the terminal
        on first run. Blocks until connected (or raises TimeoutError)."""
        self.start()
        if not self._connected.wait(timeout_s):
            raise TimeoutError("WhatsApp login not completed (QR not scanned?)")

    def close(self) -> None:
        if self._client is not None:
            self._client.disconnect()

    # -- outgoing ---------------------------------------------------------
    def _jid(self) -> Any:
        from neonize.utils.jid import build_jid

        return build_jid(self.owner)

    def send_text(self, text: str) -> None:
        c = self._ensure_client()
        for part in split_message(text):
            c.send_message(self._jid(), part)

    def send_document(self, path: Path, caption: str) -> None:
        c = self._ensure_client()
        p = Path(path)
        c.send_document(self._jid(), str(p), caption=caption[:MAX_CHARS], filename=p.name)
