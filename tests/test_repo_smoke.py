"""Repo hygiene: secrets and local state must never be tracked."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def test_no_env_files_tracked():
    assert not [f for f in _tracked() if Path(f).name == ".env"]


def test_no_local_state_tracked():
    bad = ("llm_cache.json", "runs/", "/logs/", "/output/")
    assert not [f for f in _tracked() if any(b in f"/{f}" for b in bad)]


def test_env_is_gitignored():
    res = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT)
    assert res.returncode == 0
