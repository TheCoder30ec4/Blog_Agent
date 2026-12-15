"""Source tools: repo ranking, PocketFlow runner/parser, media finder. All HTTP mocked, no subprocess for real."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import dotenv
import httpx
import pytest

from agents.tools import github_tool, media_tool, pocketflow_tool
from agents.utils import call_llm as gateway
from agents.utils.settings import get_settings
from contracts import MediaItem

FIXTURE = Path(__file__).parent / "fixtures" / "pocketflow_sample"
PF_CALL_LLM = pocketflow_tool.FLOW_DIR / "utils" / "call_llm.py"


def _iso(days_ago: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _repo(name: str, **kw) -> dict:
    base = {
        "name": name,
        "full_name": f"alice/{name}",
        "html_url": f"https://github.com/alice/{name}",
        "description": "d",
        "stargazers_count": 0,
        "forks_count": 0,
        "pushed_at": _iso(10),
        "language": "Python",
        "open_issues_count": 0,
        "fork": False,
        "archived": False,
        "license": None,
    }
    base.update(kw)
    return base


# ------------------------------------------------------------------ github ranking
def test_rank_repos_order_reasons_exclusion(monkeypatch):
    repos = [
        _repo("alice"),  # profile repo: skipped
        _repo("forked", fork=True, stargazers_count=999),  # skipped
        _repo("oldarch", archived=True, stargazers_count=999),  # skipped
        _repo("Blogged", stargazers_count=800),  # excluded case-insensitively
        _repo("big", stargazers_count=500, forks_count=50, open_issues_count=12, license={"key": "mit"}),
        _repo("mid", stargazers_count=40, forks_count=5),
        _repo("small", stargazers_count=2),
    ]
    deep_calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/users/alice/repos":
            return httpx.Response(200, json=repos if req.url.params["page"] == "1" else [])
        if p.endswith("/community/profile"):
            deep_calls.append(p)
            has = "big" in p or "mid" in p
            return httpx.Response(200, json={"files": {"contributing": {"url": "x"} if has else None}})
        if p.endswith("/readme"):
            return httpx.Response(200, json={"size": 5000}) if "/big/" in p else httpx.Response(404)
        if p == "/search/issues":
            q = req.url.params["q"]
            if "/big" in q:
                n = 3 if "good first issue" in q else 1
            else:
                n = 0
            return httpx.Response(200, json={"total_count": n})
        raise AssertionError(f"unexpected request {req.url}")

    monkeypatch.setattr(github_tool, "_transport", httpx.MockTransport(handler))
    got = github_tool.rank_repos("alice", "tok", exclude_names={"BLOGGED"}, top_n=3)

    assert [c.name for c in got] == ["big", "mid", "small"]
    assert got[0].score > got[1].score > got[2].score
    assert got[0].good_first_issues == 3 and got[0].help_wanted_issues == 1
    assert got[0].has_contributing and got[0].has_license and got[0].readme_chars == 5000
    assert {"500★", "CONTRIBUTING.md", "LICENSE", "3 good-first-issues", "1 help-wanted"} <= set(got[0].reasons)
    assert "CONTRIBUTING.md" not in got[2].reasons
    assert not any("/forked/" in p or "/Blogged/" in p for p in deep_calls)


def test_rank_repos_deep_inspect_capped(monkeypatch):
    repos = [_repo(f"r{i}", stargazers_count=i) for i in range(15)]
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/users/alice/repos":
            return httpx.Response(200, json=repos if req.url.params["page"] == "1" else [])
        if p.endswith("/community/profile"):
            seen.append(p)
            return httpx.Response(200, json={"files": {}})
        if p.endswith("/readme"):
            return httpx.Response(404)
        return httpx.Response(200, json={"total_count": 0})

    monkeypatch.setattr(github_tool, "_transport", httpx.MockTransport(handler))
    got = github_tool.rank_repos("alice", None, top_n=3)
    assert len(seen) == github_tool.DEEP_LIMIT
    assert [c.name for c in got] == ["r14", "r13", "r12"]  # most stars wins on cheap score


def test_rank_repos_rejects_bad_owner():
    with pytest.raises(ValueError):
        github_tool.rank_repos("bad/owner", None)


# ------------------------------------------------------------------ pocketflow parser
def test_load_pocketflow_output_sample():
    res = pocketflow_tool.load_pocketflow_output(FIXTURE)
    assert res.project == "pocketflow_sample"  # dir name; sample is a real Review_Bot run
    assert res.output_dir == str(FIXTURE)
    assert [c.index for c in res.chapters] == [1, 2]
    assert res.chapters[0].title == "Application Entry Point (FastAPI)"
    assert res.chapters[1].path == "02_workflow_execution__langgraph_core_.md"
    assert res.chapters[0].mermaid and res.chapters[0].mermaid[0].startswith("sequenceDiagram")
    index_blocks = pocketflow_tool._mermaid_blocks(res.index_md)
    assert len(index_blocks) == 1
    expected = len(index_blocks) + sum(len(c.mermaid) for c in res.chapters)
    assert len(res.diagram_urls) == expected
    assert res.diagram_urls[0] == pocketflow_tool.mermaid_to_url(index_blocks[0])
    assert all(u.startswith("https://mermaid.ink/img/") for u in res.diagram_urls)


def test_load_pocketflow_output_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        pocketflow_tool.load_pocketflow_output(tmp_path)


def test_mermaid_url_round_trip():
    src = 'flowchart TD\n    A["Ünïcode \'quote\' & ?"] -- "x" --> B\n    B --> C'
    url = pocketflow_tool.mermaid_to_url(src)
    token = url.removeprefix("https://mermaid.ink/img/")
    assert "=" not in token and "+" not in token and "/" not in token
    decoded = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
    assert decoded == src


def test_run_pocketflow_builds_command_and_loads(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        out = Path(cmd[cmd.index("-o") + 1]) / "Review_Bot"
        shutil.copytree(FIXTURE, out)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(pocketflow_tool.subprocess, "run", fake_run)
    monkeypatch.setattr(pocketflow_tool, "_shallow_clone", lambda *a: False)
    res = pocketflow_tool.run_pocketflow(
        "https://github.com/alice/Review_Bot", tmp_path / "pf", max_abstractions=3, language="english"
    )
    cmd = seen["cmd"]
    assert cmd[1].endswith("main.py") and cmd[2:4] == ["--repo", "https://github.com/alice/Review_Bot"]
    assert cmd[cmd.index("--max-abstractions") + 1] == "3"
    assert cmd[cmd.index("--language") + 1] == "english"
    assert seen["kw"]["cwd"] == pocketflow_tool.FLOW_DIR
    assert seen["kw"]["env"]["GITHUB_TOKEN"] == get_settings().github_token
    assert res.project == "Review_Bot" and len(res.chapters) == 2


@pytest.mark.parametrize("bad", ["https://evil.example/x/y", "https://github.com/../..", "-rf"])
def test_run_pocketflow_rejects_bad_url(bad, tmp_path):
    with pytest.raises(ValueError):
        pocketflow_tool.run_pocketflow(bad, tmp_path)


# ------------------------------------------------------------------ media
def _media_handler(req: httpx.Request) -> httpx.Response:
    host = req.url.host
    if host == "api.openverse.org":
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "cat-1",
                        "url": "https://img.example/cat.jpg",
                        "title": "A cat",
                        "creator": "Jane",
                        "license": "by-sa",
                        "license_version": "4.0",
                        "foreign_landing_url": "https://src.example/cat",
                    },
                    {"id": "nolic-1", "url": "https://img.example/nolic.jpg", "title": "x", "license": ""},
                ]
            },
        )
    if req.url.path == "/get_memes":
        return httpx.Response(
            200,
            json={"success": True, "data": {"memes": [
                {"id": "1", "name": "Drake Hotline Bling", "url": "https://i.imgflip.com/drake.jpg"},
                {"id": "2", "name": "Distracted Boyfriend", "url": "https://i.imgflip.com/db.jpg"},
            ]}},
        )
    if host == "api.giphy.com":
        return httpx.Response(200, json={"data": [{"title": "cat dance", "username": "bob",
                                                   "url": "https://giphy.example/cat",
                                                   "images": {"fixed_height": {"url": "https://media.giphy.com/cat.gif"}}}]})
    raise AssertionError(f"unexpected request {req.url}")


def test_find_media_items_have_alt_license_and_skip_gif_without_key(monkeypatch):
    monkeypatch.delenv("GIPHY_API_KEY", raising=False)
    monkeypatch.delenv("IMGFLIP_USER", raising=False)
    monkeypatch.delenv("IMGFLIP_PASS", raising=False)
    get_settings.cache_clear()
    hosts: list[str] = []

    def handler(req):
        hosts.append(req.url.host)
        return _media_handler(req)

    monkeypatch.setattr(media_tool, "_transport", httpx.MockTransport(handler))
    items = media_tool.find_media(["cat", "drake hotline"], per_kind=2)

    kinds = {i.kind for i in items}
    assert kinds == {"photo", "meme"}
    assert "api.giphy.com" not in hosts  # no key -> no GIPHY call at all
    for it in items:
        assert isinstance(it, MediaItem)
        assert it.alt.strip() and it.credit and it.license and it.source and it.url
    photo = next(i for i in items if i.kind == "photo")
    assert photo.license == "CC BY-SA 4.0" and photo.credit == "Jane via Openverse"
    assert all(i.url != "https://img.example/nolic.jpg" for i in items)  # unlicensed hit dropped
    meme = next(i for i in items if i.kind == "meme")
    assert meme.url == "https://i.imgflip.com/drake.jpg" and "Drake" in meme.alt


def test_find_media_gif_with_key_and_provider_failure_is_soft(monkeypatch):
    monkeypatch.setenv("GIPHY_API_KEY", "giphy-test")
    monkeypatch.delenv("IMGFLIP_USER", raising=False)
    get_settings.cache_clear()

    def handler(req):
        if req.url.host == "api.openverse.org":
            return httpx.Response(500)  # provider down: must not raise
        return _media_handler(req)

    monkeypatch.setattr(media_tool, "_transport", httpx.MockTransport(handler))
    items = media_tool.find_media(["cat"], kinds=("photo", "gif"), per_kind=1)
    assert [i.kind for i in items] == ["gif"]
    assert items[0].license == "GIPHY Terms of Service" and items[0].alt == "cat dance"


def test_find_media_rejects_unknown_kind():
    with pytest.raises(ValueError):
        media_tool.find_media(["cat"], kinds=("video",))


# ------------------------------------------------------------------ pocketflow call_llm routing
def test_pocketflow_call_llm_routes_to_gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # module writes logs/ and llm_cache.json relative to cwd
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("BLOG_AGENT_SESSION_ID", "thread-42")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_PROJECT_ID", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = []

    def fake_complete(prompt, *, session_id=None, system=None):
        calls.append((prompt, session_id))
        return "routed-ok"

    monkeypatch.setattr(gateway, "complete", fake_complete)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)  # hermetic: no real .env walk-up
    spec =importlib.util.spec_from_file_location("pf_call_llm_under_test", PF_CALL_LLM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.call_llm("hello", use_cache=True) == "routed-ok"
    assert calls == [("hello", "thread-42")]
    cached = json.loads((tmp_path / "llm_cache.json").read_text())
    assert cached == {"hello": "routed-ok"}  # disk cache kept
    assert mod.call_llm("hello", use_cache=True) == "routed-ok"  # served from cache
    assert len(calls) == 1


def test_pocketflow_signature_link_is_dropped(tmp_path):
    sign = "\n\n---\n\nGenerated by [AI Codebase Knowledge Builder](https://github.com/The-Pocket/Tutorial-Codebase-Knowledge)"
    (tmp_path / "index.md").write_text("# Tutorial: x" + sign)
    (tmp_path / "01_a.md").write_text("# Chapter 1: A\n\nBody." + sign)
    pf = pocketflow_tool.load_pocketflow_output(tmp_path)
    assert "The-Pocket" not in pf.index_md + pf.chapters[0].content and "Body." in pf.chapters[0].content
