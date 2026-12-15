from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agents.tools.whatsapp_tool import (
    NullChannel,
    Reply,
    WhatsAppChannel,
    parse_reply,
    split_message,
)

OWNER = "919876543210"


@pytest.mark.parametrize(
    ("text", "action", "choice", "body"),
    [
        ("approve", "approve", None, None),
        ("  Approve! ", "approve", None, None),
        ("Yes!", "unknown", None, None),
        ("👍", "unknown", None, None),
        ("ok", "unknown", None, None),
        ("changes: shorter intro", "changes", None, "shorter intro"),
        ("change tone down", "changes", None, "tone down"),
        ("Fix: typo in h2", "changes", None, "typo in h2"),
        ("1", "choose", 1, None),
        ("#2", "choose", 2, None),
        ("pick 2", "choose", 2, None),
        ("Option 3", "choose", 3, None),
        ("status", "status", None, None),
        ("STOP", "stop", None, None),
        ("cancel", "stop", None, None),
        ("4", "unknown", None, None),
        ("hello there", "unknown", None, "hello there"),
        ("changes", "unknown", None, None),
    ],
)
def test_parse_reply(text, action, choice, body):
    r = parse_reply(text)
    assert (r.action, r.choice) == (action, choice)
    if body is not None:
        assert r.text == body


def test_null_channel():
    ch = NullChannel([Reply("approve")])
    ch.send_text("hi")
    ch.send_document(Path("a.pdf"), "cap")
    assert ch.sent == [("text", "hi"), ("document", (Path("a.pdf"), "cap"))]
    assert ch.wait_for_reply(0).action == "approve"
    assert ch.wait_for_reply(0) is None
    assert ch.scripted_replies == []


def _jid(user, server="s.whatsapp.net"):
    return NS(User=user, Server=server)


def _ev(text, sender=OWNER, *, me=False, group=False, server="s.whatsapp.net", alt="", mid="x"):
    src = NS(
        IsFromMe=me,
        IsGroup=group,
        Chat=_jid("c", server),
        Sender=_jid(sender, "lid" if alt else "s.whatsapp.net"),
        SenderAlt=_jid(alt),
    )
    return NS(
        Info=NS(MessageSource=src, ID=mid),
        Message=NS(conversation=text, extendedTextMessage=NS(text="")),
    )


@pytest.fixture
def wa(tmp_path):
    ch = WhatsAppChannel(f"+{OWNER}", tmp_path / "s" / "session.db", status_provider=lambda: "busy")
    ch.sent = []
    ch.send_text = ch.sent.append  # no client/network
    return ch


def test_owner_accepted(wa):
    wa._on_message(None, _ev("approve"))
    assert wa.wait_for_reply(0).action == "approve"


def test_owner_via_lid_alt(wa):
    wa._on_message(None, _ev("2", sender="123lid", alt=OWNER))
    assert wa.wait_for_reply(0).choice == 2


@pytest.mark.parametrize(
    "ev",
    [
        _ev("approve", sender="15551234567"),
        _ev("approve", group=True),
        _ev("approve", server="g.us"),
        _ev("approve", server="broadcast"),
        _ev("approve", me=True),
        _ev(""),
    ],
)
def test_others_ignored(wa, ev):
    wa._on_message(None, ev)
    assert wa.wait_for_reply(0) is None


def test_duplicate_id_ignored(wa):
    wa._on_message(None, _ev("ok", mid="a"))
    wa._on_message(None, _ev("ok", mid="a"))
    assert wa.wait_for_reply(0) is not None
    assert wa.wait_for_reply(0) is None


def test_status_auto_reply_and_enqueued(wa):
    wa._on_message(None, _ev("status"))
    assert wa.sent == ["busy"]
    assert wa.wait_for_reply(0).action == "status"


def test_no_client_on_construct(wa):
    assert wa._client is None
    assert not wa.session_path.exists()


def test_split_message():
    text = "\n".join(["a" * 1000] * 8)
    parts = split_message(text)
    assert all(len(p) <= 3500 for p in parts)
    assert len(parts) == 3
    assert "\n".join(parts) == text
    assert [len(p) for p in split_message("b" * 8000)] == [3500, 3500, 1000]


def test_state_qr_and_text_hook(tmp_path):
    seen = []
    ch = WhatsAppChannel(OWNER, tmp_path / "s.db", on_text=seen.append)
    assert ch.state == "connecting" and ch.qr is None
    ch._on_qr(None, b"2@pair-code")
    assert (ch.state, ch.qr) == ("qr", "2@pair-code")
    ch._on_connected()
    assert (ch.state, ch.qr) == ("connected", None)
    ch._on_disconnected()
    assert ch.state == "disconnected"
    info = NS(MessageSource=NS(IsFromMe=False, IsGroup=False, Chat=_jid(OWNER), Sender=_jid(OWNER), SenderAlt=None), ID="1")
    ch._on_message(None, NS(Info=info, Message=NS(conversation="hello", extendedTextMessage=None)))
    assert seen == ["hello"] and ch.wait_for_reply(0) is None


def test_reconnect_only_when_down(tmp_path, monkeypatch):
    ch = WhatsAppChannel(OWNER, tmp_path / "s.db")
    calls = []
    monkeypatch.setattr(ch, "start", lambda: calls.append(1))
    ch.state = "connected"
    ch.reconnect()
    ch.state = "disconnected"
    ch.reconnect()
    assert calls == [1]
