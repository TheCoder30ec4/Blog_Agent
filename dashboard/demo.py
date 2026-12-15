"""Fake-data dashboard for a look in a real browser: `python -m dashboard.demo [port]`. Loopback only."""

from __future__ import annotations

import sys
import tempfile
import time
from types import SimpleNamespace

from agents.tools.channel_hub import ChannelHub
from agents.utils.store import Store
from contracts.state import BrowserResult, SimReport
from dashboard.server import start

PASSWORD = "demo-password-0123456789"


class FakeWA:
    state, qr = "qr", "https://example.invalid/pair/demo-qr-0123456789"
    on_text = None

    def send_text(self, text: str) -> None:
        pass

    def reconnect(self) -> None:
        pass


def seed(store: Store) -> None:
    store.upsert_run("blog-demo-1", title="Async Rust in practice", source="topic", status="awaiting_review", stage="human_review")
    store.upsert_run("blog-demo-0", title="Older post", source="topic", status="published", stage="done")
    store.add_message("new async rust", direction="in", via="dashboard")
    store.add_message("Draft v2 is ready for review.", direction="out", via="agent", run_id="blog-demo-1", delivered=False)
    store.add_message("<img src=x onerror=alert(1)> stays text", direction="in", via="whatsapp")
    store.add_event("run started", run_id="blog-demo-1", stage="research")
    store.add_event("slow source", run_id="blog-demo-1", level="warn")
    store.add_event("fetch failed api_key=fake-sample-value", run_id="blog-demo-1", level="error")
    md = "# Async Rust\n\nIntro with a [link](https://example.com) and <script>alert(1)</script>.\n\n```\nlet x = 1 < 2;\n```\n"
    store.save_post("blog-demo-1", "blog", version=2, text=md, status="awaiting_review", title="Async Rust in practice")
    sim = SimReport(network="linkedin", status="done", score=72, passed=True, agents=10, rounds=3, likes=6, dislikes=1,
                    reposts=2, comments=3, reactions=["Clear and useful", "A bit long"])
    store.save_post("blog-demo-1", "linkedin", version=1, text="New post: async Rust in practice.\nRead it.", status="awaiting_review", sim=sim)
    tid = store.add_browser_task("blog-demo-1", "research", "https://news.ycombinator.com", "Find discussion of async Rust")
    store.finish_browser_task(tid, BrowserResult(status="done", summary="3 threads", data={"threads": 3}, cost_usd=0.012))


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    store = Store(tempfile.mkdtemp(prefix="dash-demo-") + "/agent.sqlite")
    seed(store)
    hub = ChannelHub(FakeWA(), store)
    settings = SimpleNamespace(dashboard_password=PASSWORD, app_name="MarketMe", dashboard_public_url="", dashboard_port=port,
                               dashboard_host="127.0.0.1", browser_mcp_url="", mirofish_url="", llm_provider="GATEWAY")
    start(hub, store, settings, host="127.0.0.1", port=port)
    print(f"demo on http://127.0.0.1:{port}  password: see PASSWORD in dashboard/demo.py  (Ctrl-C to stop)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
