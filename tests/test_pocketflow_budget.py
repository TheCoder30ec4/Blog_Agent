"""Offline tests: PocketFlow file/char budget + shallow-clone cmd."""

import importlib.util
import subprocess
import sys
import types

import pytest

from agents.tools import pocketflow_tool as pt


@pytest.fixture
def pf(monkeypatch):
    monkeypatch.setitem(sys.modules, "pocketflow", types.SimpleNamespace(Node=object, BatchNode=object))
    monkeypatch.setitem(sys.modules, "utils", types.ModuleType("utils"))
    for name, attr in [("utils.crawl_github_files", "crawl_github_files"), ("utils.call_llm", "call_llm")]:
        m = types.ModuleType(name)
        setattr(m, attr, lambda *a, **k: None)
        monkeypatch.setitem(sys.modules, name, m)
    local = importlib.util.spec_from_file_location(
        "utils.crawl_local_files", pt.FLOW_DIR / "utils" / "crawl_local_files.py"
    )
    lm = importlib.util.module_from_spec(local)
    local.loader.exec_module(lm)
    monkeypatch.setitem(sys.modules, "utils.crawl_local_files", lm)
    spec = importlib.util.spec_from_file_location("pf_nodes_budget", pt.FLOW_DIR / "nodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, lm


def test_selection_on_synthetic_tree(pf, tmp_path):
    nodes, crawl = pf
    (tmp_path / "README.md").write_text("# hi\n" * 50)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "d.md").write_text("doc")
    for i in range(2000):
        d = tmp_path / f"pkg{i % 20}" / "src"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"mod{i}.ts").write_text("x" * 5000)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "index.ts").write_text("export {}")
    files = list(
        crawl.crawl_local_files(
            str(tmp_path), include_patterns=pt.INCLUDE, exclude_patterns=pt.EXCLUDE
        )["files"].items()
    )
    assert len(files) > 1900
    assert "docs/d.md" not in dict(files)
    chosen = nodes.select_files(files, 40, 60000)
    paths = [p for p, _ in chosen]
    assert len(chosen) <= 40
    assert sum(len(c) for _, c in chosen) <= 60000
    assert paths[0] == "README.md"
    assert "src/index.ts" in paths
    assert all(len(c) <= 60000 // 8 for _, c in chosen)


def test_exclude_keeps_latest_drops_tests():
    import fnmatch

    def ex(p):
        return any(fnmatch.fnmatch(p, g) for g in pt.EXCLUDE)

    assert not ex("src/latest.py") and not ex("contest/a.py")
    assert ex("test_a.py") and ex("pkg/test_a.py") and ex("a/b_test.go") and ex("x/a.spec.ts")
    assert ex("a/tests/x.py") and ex("a/__tests__/x.ts")


def _run(monkeypatch, tmp_path, clone_ok):
    seen = {}
    monkeypatch.setattr(pt, "_shallow_clone", lambda url, dest, token: clone_ok)

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, "", "stop")

    monkeypatch.setattr(pt.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError):
        pt.run_pocketflow("https://github.com/o/r", tmp_path / "t" / "out")
    return seen["cmd"]


def test_cmd_uses_dir_after_clone(monkeypatch, tmp_path):
    cmd = _run(monkeypatch, tmp_path, True)
    assert cmd[cmd.index("--dir") + 1] == str(tmp_path / "t" / "src")
    assert "--repo" not in cmd
    assert cmd[cmd.index("--max-files") + 1] == "40" and cmd[cmd.index("--max-chars") + 1] == "60000"


def test_cmd_falls_back_to_repo(monkeypatch, tmp_path):
    cmd = _run(monkeypatch, tmp_path, False)
    assert cmd[cmd.index("--repo") + 1] == "https://github.com/o/r" and "--dir" not in cmd


def test_clone_token_not_in_argv(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(pt.subprocess, "run", fake_run)
    assert pt._shallow_clone("https://github.com/o/r", tmp_path / "src", "SECRET")
    assert "SECRET" not in " ".join(seen["cmd"]) and "--depth" in seen["cmd"]
    assert "GIT_CONFIG_VALUE_0" in seen["env"]

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(pt.subprocess, "run", boom)
    assert pt._shallow_clone("https://github.com/o/r", tmp_path / "src", None) is False


def test_readme_always_selected_any_case_and_size(pf, tmp_path):
    nodes, crawl = pf
    (tmp_path / "readme.rst").write_text("R" * 100000)  # over size limit, odd case/ext
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x = 1")
    files = list(
        crawl.crawl_local_files(
            str(tmp_path), include_patterns=pt.INCLUDE, exclude_patterns=pt.EXCLUDE, max_file_size=30000
        )["files"].items()
    )
    assert not any(p.lower().startswith("readme") for p, _ in files)  # crawl dropped it
    chosen = nodes.select_files(files, 40, 60000, nodes.find_root_readme(str(tmp_path)))
    assert chosen[0][0] == "readme.rst" and len(chosen[0][1]) == 60000 // 4


def test_core_code_beats_config_and_stubs(pf):
    nodes, _ = pf
    names = ["vite.config.ts", "src/novnc.d.ts", "tsconfig.json", "yarn.lock", "src/main.tsx", "server/index.ts", "util.ts"]
    paths = [p for p, _ in nodes.select_files([(p, "x") for p in names], 40, 60000)]
    assert set(paths[:2]) == {"src/main.tsx", "server/index.ts"}
    assert paths.index("util.ts") < paths.index("vite.config.ts")
    assert paths.index("util.ts") < paths.index("src/novnc.d.ts")
