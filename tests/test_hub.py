import pytest

from agents.tools.channel_hub import ChannelHub, StaleVersion
from agents.utils.store import Store


class FakeWA:
    def __init__(self, state="connected", fail=False):
        self.state, self.qr, self.fail, self.sent, self.on_text = state, None, fail, [], None

    def send_text(self, text):
        if self.fail:
            raise RuntimeError("boom")
        self.sent.append(text)

    def send_document(self, path, caption):
        self.sent.append(("doc", caption))


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "h.sqlite")
    yield s
    s.close()


def test_out_is_stored_and_sent(store):
    wa = FakeWA()
    hub = ChannelHub(wa, store)
    hub.send_text("hello")
    assert wa.sent == ["hello"]
    m = store.messages()[0]
    assert (m["direction"], m["via"], m["delivered"]) == ("out", "agent", True)


@pytest.mark.parametrize("wa", [None, FakeWA("disconnected"), FakeWA("qr"), FakeWA(fail=True)])
def test_out_survives_no_whatsapp(store, wa):
    hub = ChannelHub(wa, store)
    hub.send_text("hello")
    hub.send_document(__import__("pathlib").Path("/x/a.pdf"), "cap")
    assert [m["text"] for m in store.messages()] == ["hello", "cap"]
    hub.submit("approve")
    assert hub.wait_for_reply(0).action == "approve"


def test_whatsapp_in_is_stored_and_queued(store):
    wa = FakeWA()
    hub = ChannelHub(wa, store)
    wa.on_text("changes: shorter")
    r = hub.wait_for_reply(0)
    assert (r.action, r.text) == ("changes", "shorter")
    assert store.messages()[0]["via"] == "whatsapp"


def test_dashboard_mirrors_without_echo_loop(store):
    wa = FakeWA()
    hub = ChannelHub(wa, store)
    hub.submit("approve")
    assert wa.sent == ["🖥️ approve"]
    assert hub.wait_for_reply(0).action == "approve"
    wa.on_text("🖥️ approve")  # the mirror coming back
    assert hub.wait_for_reply(0) is None
    assert len(store.messages()) == 1


def test_bot_text_coming_back_is_not_a_command(store):
    wa = FakeWA()
    hub = ChannelHub(wa, store)
    hub.send_text("status")
    wa.on_text("status")
    assert hub.wait_for_reply(0) is None


def test_stale_version(store):
    hub = ChannelHub(None, store)
    with pytest.raises(StaleVersion):
        hub.submit("approve", run_id="r", version=1)
    store.save_post("r", "blog", version=2, text="t", status="awaiting_review")
    with pytest.raises(StaleVersion):
        hub.submit("approve", run_id="r", version=1)
    hub.submit("approve", run_id="r", version=2)
    assert hub.wait_for_reply(0).action == "approve"
    assert len(store.messages()) == 1  # the refused one was not stored


def test_state_and_validation(store):
    assert ChannelHub(None, store).whatsapp_state() == {"state": "off", "qr": None}
    wa = FakeWA("qr")
    wa.qr = "abc"
    assert ChannelHub(wa, store).whatsapp_state() == {"state": "qr", "qr": "abc"}
    with pytest.raises(ValueError):
        ChannelHub(None, store).submit("   ")
