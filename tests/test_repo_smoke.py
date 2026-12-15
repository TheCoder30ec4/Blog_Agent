"""Repo hygiene: secrets and local state must never be tracked."""

import re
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


def test_compose_names_every_env_example_var():
    names = {ln.split("=")[0] for ln in (ROOT / ".env.example").read_text().splitlines()
             if ln and not ln.startswith("#") and "=" in ln}
    compose = (ROOT / "compose.yaml").read_text()
    assert not [n for n in sorted(names) if f"{n}:" not in compose]


def test_no_secret_literals_in_image_or_compose():
    fixed = {"BLOG_AGENT_RUNS_DIR", "DASHBOARD_HOST"}  # the only literal env values allowed
    for name in ("Dockerfile", "compose.yaml"):
        text = (ROOT / name).read_text()
        assert not re.search(r"(sk-|ghp_|xox[bp]-|AKIA)[A-Za-z0-9]{8,}", text), name
    for ln in (ROOT / "compose.yaml").read_text().splitlines():
        m = re.match(r"\s+([A-Z_]+): (?!\$\{)(.+)$", ln)
        assert not m or m.group(1) in fixed, ln


def test_dockerignore_covers_secrets_and_runs():
    lines = set((ROOT / ".dockerignore").read_text().split())
    assert {".env*", "runs", ".git", ".venv*", ".claude", "tests"} <= lines
