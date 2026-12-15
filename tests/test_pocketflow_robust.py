"""Offline tests: PocketFlow robustness for small models / big repos."""

import importlib.util
import subprocess
import sys
import types

import pytest

from agents.tools import pocketflow_tool as pt


@pytest.fixture
def nodes(monkeypatch):
    # stub heavy imports so nodes.py loads without network/LLM
    monkeypatch.setitem(sys.modules, "pocketflow", types.SimpleNamespace(Node=object, BatchNode=object))
    for name, attr in [
        ("utils.crawl_github_files", "crawl_github_files"),
        ("utils.call_llm", "call_llm"),
        ("utils.crawl_local_files", "crawl_local_files"),
    ]:
        m = types.ModuleType(name)
        setattr(m, attr, lambda *a, **k: None)
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location("pf_nodes_under_test", pt.FLOW_DIR / "nodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_truncate(nodes):
    items = [{"name": str(i)} for i in range(86)]
    assert nodes.truncate_abstractions(items, 10) == items[:10]
    assert nodes.truncate_abstractions(items[:3], 10) == items[:3]


def test_repair_order_missing(nodes):
    assert nodes.repair_order([2, 0], 4) == [2, 0, 1, 3]


def test_repair_order_duplicate_and_out_of_range(nodes, caplog):
    with caplog.at_level("WARNING"):
        out = nodes.repair_order(["1 # a", 1, 9, -1, "x", "0 # b"], 3)
    assert out == [1, 0, 2]
    assert caplog.records


def test_repair_order_short_list_case(nodes):
    assert nodes.repair_order(list(range(8)), 6) == list(range(6))


def _capture(monkeypatch, seen):
    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        return subprocess.CompletedProcess(cmd, 1, "", "stop")

    monkeypatch.setattr(pt.subprocess, "run", fake_run)


def test_run_pocketflow_cmd(monkeypatch, tmp_path):
    seen = {}
    _capture(monkeypatch, seen)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(RuntimeError):
        pt.run_pocketflow("https://github.com/o/r", tmp_path)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--max-abstractions") + 1] == "6"
    assert cmd[cmd.index("-s") + 1] == "30000"
    inc = cmd[cmd.index("-i") + 1 : cmd.index("-e")]
    exc = cmd[cmd.index("-e") + 1 : cmd.index("--language")]
    assert "*.py" in inc and "*.rs" in inc
    assert "node_modules/*" in exc and "tests/*" in exc
    assert seen["env"]["LLM_PROVIDER"] == "GATEWAY"


def test_run_pocketflow_keeps_provider(monkeypatch, tmp_path):
    seen = {}
    _capture(monkeypatch, seen)
    monkeypatch.setenv("LLM_PROVIDER", "GEMINI")
    with pytest.raises(RuntimeError):
        pt.run_pocketflow("https://github.com/o/r", tmp_path)
    assert seen["env"]["LLM_PROVIDER"] == "GEMINI"


def test_pocketflow_subprocess_follows_settings_provider(monkeypatch, tmp_path):
    from types import SimpleNamespace

    seen = {}
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(pt, "get_settings", lambda: SimpleNamespace(llm_provider="GROQ", github_token=""))
    monkeypatch.setattr(pt, "_shallow_clone", lambda *a: True)

    def fake_run(cmd, **kw):
        seen.update(kw["env"])
        return SimpleNamespace(returncode=1, stderr="stop", stdout="")

    monkeypatch.setattr(pt.subprocess, "run", fake_run)
    with pytest.raises(Exception, match="stop"):
        pt.run_pocketflow("https://github.com/o/r", tmp_path / "out")
    assert seen["LLM_PROVIDER"] == "GROQ"
