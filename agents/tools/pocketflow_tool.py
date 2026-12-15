"""Run the vendored PocketFlow tutorial generator and parse its markdown output."""

from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from agents.utils.settings import get_settings
from contracts import Chapter, PocketFlowResult

REPO_ROOT = Path(__file__).resolve().parents[2]
FLOW_DIR = REPO_ROOT / "PocketFlow-Tutorial-Codebase-Knowledge"
MERMAID_INK = "https://mermaid.ink/img/"
# repo segment may not start with "." so the derived project dir can never be "." or ".."
_REPO_RE = re.compile(r"https://github\.com/[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_MERMAID_RE = re.compile(r"```mermaid\n(.*?)```", re.S)
_TITLE_RE = re.compile(r"^#\s+(?:Chapter\s+\d+:\s*)?(.+?)\s*$", re.M)

log = logging.getLogger(__name__)

MAX_FILES = 40
MAX_CHARS = 60000
CLONE_TIMEOUT = 180


def _shallow_clone(url: str, dest: Path, token: str | None) -> bool:
    """Shallow clone; token only via env http header (never URL/logs). False on any failure."""
    shutil.rmtree(dest, ignore_errors=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
            GIT_CONFIG_VALUE_0=f"Authorization: Basic {basic}",
        )
    try:
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", "--filter=blob:limit=200k", url, str(dest)],
            env=env, capture_output=True, text=True, timeout=CLONE_TIMEOUT, check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        log.warning("shallow clone failed (%s); falling back to --repo", type(e).__name__)
        shutil.rmtree(dest, ignore_errors=True)
        return False
    if r.returncode != 0:
        log.warning("shallow clone exited %s; falling back to --repo", r.returncode)
        shutil.rmtree(dest, ignore_errors=True)
        return False
    return True

# Small local models + big repos: keep the crawl tight.
MAX_FILE_SIZE = 30000
INCLUDE = [
    "*.py", "*.rs", "*.ts", "*.tsx", "*.js", "*.jsx", "*.go", "*.java", "*.kt", "*.swift",
    "*.c", "*.cc", "*.cpp", "*.h", "*.hpp", "*.rb", "*.cs", "README.md",
]
EXCLUDE = [
    "tests/*", "*/tests/*", "__tests__/*", "*/__tests__/*", "test_*", "*/test_*", "*_test.*",
    "*.test.*", "*.spec.*", "docs/*", "examples/*", "node_modules/*", "dist/*", "build/*",
    ".github/*", "vendor/*", "*.lock", "assets/images/*", "*.min.js",
]


def run_pocketflow(
    repo_url: str,
    out_dir: Path,
    *,
    max_abstractions: int = 6,
    language: str = "english",
    timeout: int = 3600,
) -> PocketFlowResult:
    """Generate a tutorial for a public GitHub repo via PocketFlow main.py (subprocess)."""
    url = repo_url.strip().rstrip("/")
    if not _REPO_RE.fullmatch(url):
        raise ValueError(f"not a public GitHub repo URL: {repo_url!r}")
    if max_abstractions < 1:
        raise ValueError("max_abstractions must be >= 1")
    if not language.strip() or language.startswith("-"):
        raise ValueError(f"invalid language: {language!r}")
    project = url.rsplit("/", 1)[1].removesuffix(".git")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.setdefault("LLM_PROVIDER", get_settings().llm_provider)
    if token := get_settings().github_token:
        env["GITHUB_TOKEN"] = token
    src = out.parent / "src"
    source = ["--dir", str(src)] if _shallow_clone(url, src, env.get("GITHUB_TOKEN")) else ["--repo", url]
    cmd = [
        sys.executable, str(FLOW_DIR / "main.py"),
        *source,
        "--max-files", str(MAX_FILES),
        "--max-chars", str(MAX_CHARS),
        "-n", project,  # explicit: output dir name must match `project` below
        "-o", str(out),
        "--max-abstractions", str(max_abstractions),
        "-s", str(MAX_FILE_SIZE),
        "-i", *INCLUDE,
        "-e", *EXCLUDE,
        "--language", language,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=FLOW_DIR, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"PocketFlow timed out after {timeout}s") from e
    if proc.returncode != 0:
        raise RuntimeError(f"PocketFlow exited {proc.returncode}: {proc.stderr[-500:]}")
    return load_pocketflow_output(out / project)


def _mermaid_blocks(text: str) -> list[str]:
    return [s.strip() for s in _MERMAID_RE.findall(text) if s.strip()]


def _chapter_title(text: str, path: Path) -> str:
    m = _TITLE_RE.search(text)
    return m.group(1) if m else path.stem


# PocketFlow signs every file with a link to its own repo; writers took it for the project's link
_ATTRIBUTION = re.compile(r"(?im)^(?:---\s*\n+)?.*github\.com/The-Pocket/Tutorial-Codebase-Knowledge.*$")


def load_pocketflow_output(dir: Path) -> PocketFlowResult:
    """Parse index.md + NN_*.md chapters from one PocketFlow project dir."""
    d = Path(dir)
    index_path = d / "index.md"
    if not index_path.is_file():
        raise FileNotFoundError(f"no index.md in {d}")
    index_md = _ATTRIBUTION.sub("", index_path.read_text(encoding="utf-8"))
    chapters = []
    for p in sorted(d.glob("[0-9][0-9]_*.md")):
        text = _ATTRIBUTION.sub("", p.read_text(encoding="utf-8")).rstrip() + "\n"
        chapters.append(
            Chapter(
                index=int(p.name[:2]),
                title=_chapter_title(text, p),
                path=p.name,  # relative to PocketFlowResult.output_dir
                content=text,
                mermaid=_mermaid_blocks(text),
            )
        )
    diagram_urls = [mermaid_to_url(s) for s in _mermaid_blocks(index_md)]
    diagram_urls += [mermaid_to_url(s) for c in chapters for s in c.mermaid]
    return PocketFlowResult(
        project=d.name,
        output_dir=str(d),
        index_md=index_md,
        chapters=chapters,
        diagram_urls=diagram_urls,
    )


def mermaid_to_url(src: str) -> str:
    """mermaid.ink image URL: urlsafe base64 of the diagram source, padding stripped."""
    # ponycave: unpadded base64; mermaid.ink decodes it leniently (Node Buffer). Pad back to decode.
    return MERMAID_INK + base64.urlsafe_b64encode(src.encode("utf-8")).decode("ascii").rstrip("=")
