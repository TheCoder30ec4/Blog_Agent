import json
import stat
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from agents.tools.channel_hub import ChannelHub
from agents.utils.store import Store
from contracts.state import BrowserResult
from dashboard import security as sec
from dashboard.app import create_app

PW = "correct-horse-battery-staple"
XSS = '<img src=x onerror=alert(1)><script>alert(1)</script>'
HOST = {"origin": "http://testserver"}


class FakeWA:
    state, qr = "connected", None
    on_text = None

    def __init__(self):
        self.sent = []

    def send_text(self, t):
        self.sent.append(t)

    def reconnect(self):
        self.state = "connecting"


def settings(**kw):
    base = {"dashboard_password": PW, "app_name": "MarketMe", "dashboard_public_url": "", "browser_mcp_url": "",
            "mirofish_url": "", "llm_provider": "GATEWAY"}
    return SimpleNamespace(**{**base, **kw})


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "runs" / "agent.sqlite")
    wa = FakeWA()
    hub = ChannelHub(wa, store)
    app = create_app(hub, store, settings())
    client = TestClient(app)
    yield SimpleNamespace(store=store, wa=wa, hub=hub, client=client, app=app)
    store.close()


@pytest.fixture
def c(env):
    r = env.client.post("/login", data={"password": PW}, headers=HOST, follow_redirects=False)
    assert r.status_code == 303
    return env.client


GETS = ["/", "/api/messages", "/api/runs", "/api/events", "/api/posts", "/api/browser", "/api/health", "/api/overview", "/api/stream?once=1"]
POSTS = ["/api/messages", "/api/posts/r/blog/approve", "/api/whatsapp/reconnect"]


def test_everything_refused_without_session(env):
    for p in GETS:
        r = env.client.get(p, follow_redirects=False)
        assert r.status_code in (303, 401), p
    for p in POSTS:
        assert env.client.post(p, json={}, headers=HOST).status_code == 401, p
    assert env.client.get("/healthz").text == "ok"
    assert env.client.get("/login").status_code == 200
    assert env.client.get("/static/app.css").status_code == 200


def test_headers_and_cookie(env):
    r = env.client.post("/login", data={"password": PW}, headers=HOST, follow_redirects=False)
    ck = r.headers["set-cookie"].lower()
    assert "httponly" in ck and "samesite=strict" in ck and "secure" not in ck
    h = env.client.get("/login").headers
    assert h["referrer-policy"] == "same-origin" and "script-src 'self'" in h["content-security-policy"]
    assert "unsafe-inline" not in h["content-security-policy"]
    https = TestClient(env.app, base_url="https://testserver")
    r = https.post("/login", data={"password": PW}, headers={"origin": "https://testserver"}, follow_redirects=False)
    assert "secure" in r.headers["set-cookie"].lower()
    pub = TestClient(create_app(env.hub, env.store, settings(dashboard_public_url="https://m.example.org")))
    r = pub.post("/login", data={"password": PW}, headers={"origin": "https://m.example.org"}, follow_redirects=False)
    assert r.status_code == 303 and "secure" in r.headers["set-cookie"].lower()


def test_wrong_password_limits(env):
    for _ in range(sec.LIMIT_CLIENT):
        assert env.client.post("/login", data={"password": "nope"}, headers=HOST).status_code == 401
    r = env.client.post("/login", data={"password": PW}, headers=HOST)
    assert r.status_code == 429 and r.headers["retry-after"]
    # rotating X-Forwarded-For does not reset the limit
    r = env.client.post("/login", data={"password": PW}, headers={**HOST, "x-forwarded-for": "9.9.9.9"})
    assert r.status_code == 429


def test_global_limit_ignores_client_claims():
    lim = sec.Limiter()
    for i in range(sec.LIMIT_GLOBAL):
        lim.fail([f"xff:{i}"])
    assert lim.blocked(["xff:fresh"])


def test_cookie_tamper_and_expiry(env, c):
    good = c.cookies.get(sec.COOKIE)
    assert c.get("/api/runs").status_code == 200
    body, sig = good.split(".")
    for bad in (body + "." + sig[:-2] + "aa", "x." + sig, "", body, good + "x"):
        env.client.cookies.clear()
        env.client.cookies.set(sec.COOKIE, bad)
        assert env.client.get("/api/runs").status_code == 401
    key = sec.load_key(env.store.path.parent)
    assert sec.check_token(key, sec.make_token(key, ttl=-1)) is False
    assert sec.check_token(b"other" * 8, good) is False


def test_key_file_mode(env):
    sec.load_key(env.store.path.parent)
    mode = (env.store.path.parent / ".dashboard.key").stat().st_mode
    assert stat.S_IMODE(mode) == 0o600


def test_cross_origin_writes_refused(c):
    for hdr in ({"origin": "http://evil.example"}, {"origin": "null"}, {}):
        assert c.post("/api/messages", json={"text": "hi"}, headers=hdr).status_code == 403
    assert c.post("/api/messages", json={"text": "hi"}, headers=HOST).status_code == 200
    assert c.post("/logout", headers={"origin": "http://evil.example"}).status_code == 403


def test_chat_roundtrip_and_mirror(env, c):
    assert c.post("/api/messages", json={"text": "approve"}, headers=HOST).json() == {"ok": True}
    assert env.wa.sent == ["🖥️ approve"]
    assert env.hub.wait_for_reply(0).action == "approve"
    assert c.get("/api/messages").json()["messages"][0]["via"] == "dashboard"
    assert c.post("/api/messages", json={"text": "  "}, headers=HOST).status_code == 400


def test_works_with_whatsapp_none(tmp_path):
    store = Store(tmp_path / "a.sqlite")
    hub = ChannelHub(None, store)
    cl = TestClient(create_app(hub, store, settings()))
    cl.post("/login", data={"password": PW}, headers=HOST)
    assert cl.post("/api/messages", json={"text": "new topic"}, headers=HOST).status_code == 200
    assert cl.get("/api/health").json()["whatsapp"] == {"state": "off", "qr": None}
    assert cl.post("/api/whatsapp/reconnect", headers=HOST).status_code == 200


def test_stale_approve_refused(env, c):
    env.hub.run_id = "r1"  # the run in progress
    env.store.save_post("r1", "blog", version=3, text="t", status="awaiting_review")
    url = "/api/posts/r1/blog/approve"
    r = c.post(url, json={"version": 2}, headers=HOST)
    assert r.status_code == 409 and r.json()["error"] == "stale"
    assert env.hub.wait_for_reply(0) is None
    assert c.post(url, json={"version": 3}, headers=HOST).status_code == 200
    r = env.hub.wait_for_reply(0)
    assert r.text == "approve blog"  # per-network replies are parsed by the review step, not here
    assert c.post(url, json={}, headers=HOST).status_code == 400
    assert c.post("/api/posts/r1/blog/zap", json={"version": 3}, headers=HOST).status_code == 404


def test_approve_all_and_changes(env, c):
    env.store.save_post("r1", "blog", version=3, text="t", status="awaiting_review")
    env.store.save_post("r1", "x", version=1, text="t", status="awaiting_review")
    base = "/api/posts/r1/all/approve"
    assert c.post(base, json={"version": 1, "versions": {"blog": 2, "x": 1}}, headers=HOST).status_code == 409
    assert c.post(base, json={"version": 1, "versions": {"blog": 3, "x": 1}}, headers=HOST).status_code == 200
    r = c.post("/api/posts/r1/x/changes", json={"version": 1, "text": "shorter"}, headers=HOST)
    assert r.status_code == 200
    assert [m["text"] for m in env.store.messages()] == ["approve", "changes x: shorter"]
    assert c.post("/api/posts/r1/x/changes", json={"version": 1}, headers=HOST).status_code == 400


def test_xss_escaped_everywhere(env, c):
    env.store.add_message(XSS, direction="in", via="whatsapp")
    env.store.add_event(XSS, level="error")
    env.store.save_post("r", "blog", version=1, text=f"# T\n\n{XSS}\n\n[x](javascript:alert(1)) ![i](http://h/i.png)",
                        status="awaiting_review", title=XSS)
    env.store.save_post("r", "x", version=1, text=XSS, status="awaiting_review")
    tid = env.store.add_browser_task("r", "research", "https://e.com", XSS)
    env.store.finish_browser_task(tid, BrowserResult(status="done", summary=XSS, data={"k": XSS}))
    # JSON endpoints carry the raw text (the page sets it with textContent); the only HTML is the sanitised preview
    posts = {p["network"]: p for p in c.get("/api/posts").json()["posts"]}
    html = posts["blog"]["html"]
    assert "<script" not in html and "onerror" not in html and "javascript:" not in html and "<img" not in html
    assert "alert(1)" not in html
    assert posts["x"]["html"] == "" and posts["x"]["text"] == XSS
    js = (sec.Path(__file__).parents[1] / "dashboard/static/app.js").read_text()
    assert js.count(".innerHTML") == 1 and "insertAdjacentHTML" not in js and "document.write" not in js
    assert "<script" not in c.get("/").text.replace('<script src="/static/app.js" defer></script>', "")
    assert json.loads(c.get("/api/messages").text)["messages"][0]["text"] == XSS


def test_sanitiser():
    out = sec.render_markdown("![ok](https://h/i.png) [a](https://x.y/z?a=1&b=2) <b onclick=1>b</b> <iframe src=//e></iframe>")
    assert 'src="https://h/i.png"' in out and 'href="https://x.y/z?a=1&amp;b=2"' in out
    assert "onclick" not in out and "iframe" not in out
    assert "<script" not in sec.sanitize_html("<scr<script>ipt>alert(1)</script>")


def test_secrets_redacted_in_store(env, c):
    env.hub.send_text("call https://x/y?api_key=SECRETVALUE99 Bearer abc.def-ghi")
    env.store.add_event("fetch ?key=SECRETVALUE99")
    body = c.get("/api/messages").text + c.get("/api/events").text
    assert "SECRETVALUE99" not in body and "abc.def-ghi" not in body


def test_health_shows_no_secret_values(env):
    s = settings(browser_mcp_url="https://b.example/secret-path", mirofish_url="https://m.example", llm_provider="GROQ")
    cl = TestClient(create_app(env.hub, env.store, s))
    cl.post("/login", data={"password": PW}, headers=HOST)
    t = cl.get("/api/health").text
    assert PW not in t and "secret-path" not in t and "GROQ" in t and "configured" in t


def test_qr_matrix_when_waiting(env, c):
    env.wa.state, env.wa.qr = "qr", "2@abcdefghijklmnop"
    wa = c.get("/api/health").json()["whatsapp"]
    assert wa["state"] == "qr" and len(wa["qr"]) > 20 and set("".join(wa["qr"])) <= {"0", "1"}


def test_sse_resume_and_heartbeat_shape(env, c):
    a = env.store.add_message("one", direction="in", via="dashboard")
    b = env.store.add_message("two", direction="in", via="dashboard")
    ev = env.store.add_event("log line")

    def read(**kw):
        with c.stream("GET", "/api/stream?once=1", **kw) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            return "".join(r.iter_text())

    full = read()
    assert "one" in full and "two" in full and "log line" in full
    resumed = read(headers={"last-event-id": f"{a}.{ev}"})
    assert "two" in resumed and "one" not in resumed and "log line" not in resumed
    assert f"id: {b}.{ev}" in resumed
    q = c.get(f"/api/stream?once=1&m={b}&e={ev}")
    assert "event: message" not in q.text


def _free_port():
    import socket

    with socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        return k.getsockname()[1]


def test_real_server_pages_and_live_refresh(env):
    """Start uvicorn on a free port; fetch pages like curl; see a live refresh event."""
    import httpx

    from dashboard import app as appmod
    from dashboard.server import start

    port = _free_port()
    appmod.POLL_S = 0.05
    h = start(env.hub, env.store, settings(), host="127.0.0.1", port=port)
    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base, timeout=5, follow_redirects=True) as cl:
            assert cl.get("/healthz").text == "ok"
            assert cl.get("/").status_code == 200 and "Sign in" in cl.get("/").text  # redirected to the form
            assert cl.post("/login", data={"password": PW}, headers={"origin": base}).status_code == 200
            assert "MarketMe" in cl.get("/").text and "/static/app.js" in cl.get("/").text
            env.store.upsert_run("r1", title="t", status="running", stage="a")
            with cl.stream("GET", "/api/stream") as r:
                it = r.iter_lines()
                next(it)  # retry line; the first poll then sets the baseline
                import time

                time.sleep(0.5)
                env.store.upsert_run("r1", stage="b")
                for line in it:
                    if line.startswith("event: refresh"):
                        break
                else:
                    raise AssertionError("no refresh event")
    finally:
        appmod.POLL_S = 1.0
        h.stop()


def test_runs_posts_browser_listing(env, c):
    env.store.upsert_run("r1", title="Hello", status="running", stage="writing")
    assert c.get("/api/runs").json()["runs"][0]["stage"] == "writing"
    assert c.get("/api/events?level=warn").json() == {"events": []}
    assert c.get("/api/browser").json() == {"tasks": []}


def test_overview_tokens_links_and_https(env, c, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setenv("BLOG_AGENT_RUNS_DIR", str(runs))
    today = __import__("datetime").datetime.now(__import__("datetime").UTC).strftime("%Y-%m-%d")
    for folder, body in {
        "blog-1": f'{{"ts":"{today}T01:00:00","model":"m1","ok":true,"usage":{{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}}\n'
                  'not json\n{"ts":"2020-01-01T00:00:00","model":"m2","ok":false}\n',
        "smoke-9": f'{{"ts":"{today}T02:00:00","model":"m1","ok":true,"usage":{{"input_tokens":1,"output_tokens":2}}}}\n',
    }.items():
        (runs / folder).mkdir(parents=True)
        (runs / folder / "llm.jsonl").write_text(body)
    env.store.upsert_run("blog-1", title="One", status="running")
    env.store.save_post("blog-1", "x", version=1, text="t", status="published", title=XSS, url="https://x.com/a/1")
    env.store.save_post("blog-1", "linkedin", version=1, text="t", status="published", title="L", url="javascript:alert(1)")
    env.store.save_post("blog-1", "blog", version=2, text="t", status="awaiting_review")
    env.store.add_browser_task("blog-1", "research", "https://e.com", "g")
    d = c.get("/api/overview").json()
    assert d["tokens"]["today"] == {"input": 11, "output": 7, "calls": 2, "failed": 0}
    assert d["tokens"]["all"]["calls"] == 3 and d["tokens"]["all"]["failed"] == 1
    assert {k for k, _ in d["tokens"]["runs"]} == {"blog-1", "other"}
    assert d["running"] == 1 and d["awaiting"][0]["network"] == "blog" and d["published"]["x"] == 1
    urls = {x["network"]: x["url"] for x in d["links"]}
    assert urls["x"] == "https://x.com/a/1" and urls["linkedin"] == ""  # only https is ever a link


def test_overview_is_first_tab(c):
    assert 'data-tab="overview"' in c.get("/").text
    assert 'location.hash.slice(1) || "overview"' in c.get("/static/app.js").text


def test_sign_out_ends_the_cookie_and_login_body_is_capped(env):
    """Audit: the old cookie stayed valid after sign out, and any size of body was read without sign-in."""
    env.client.post("/login", data={"password": PW}, headers=HOST)
    tok = env.client.cookies.get(sec.COOKIE)
    env.client.post("/logout", headers=HOST)
    env.client.cookies.clear()
    env.client.cookies.set(sec.COOKIE, tok)
    assert env.client.get("/api/runs").status_code == 401
    env.client.cookies.clear()
    assert env.client.post("/login", content=b"password=" + b"a" * 9000, headers=HOST).status_code == 413


def test_right_password_takes_its_attempt_back(env):
    for _ in range(sec.LIMIT_CLIENT + 3):
        assert env.client.post("/login", data={"password": PW}, headers=HOST, follow_redirects=False).status_code == 303
