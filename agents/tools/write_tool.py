"""Write and edit file tools for a DeepAgents workspace."""

from collections.abc import Callable
from pathlib import Path

from .read_tool import _resolve_workspace_path, _workspace_root


def create_write_tools(root_dir: str | Path) -> list[Callable[..., str]]:
    """Return callable write tools scoped to `root_dir`."""
    root = _workspace_root(root_dir)

    def workspace_write_file(path: str, content: str, overwrite: bool = False) -> str:
        """Create a UTF-8 file; set overwrite=True only to replace an existing file."""
        target = _resolve_workspace_path(root, path)
        if target.is_dir():
            raise ValueError(f"Path is a directory: {path}")
        if target.exists() and not overwrite:
            raise ValueError(f"File already exists: {path}. Use edit_file or overwrite=True.")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {target.relative_to(root)}"

    def workspace_edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        """Replace exact text in a UTF-8 file; require one match unless replace_all=True."""
        if not old_text:
            raise ValueError("old_text cannot be empty")

        target = _resolve_workspace_path(root, path)
        if not target.is_file():
            raise ValueError(f"File does not exist: {path}")

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from error

        matches = content.count(old_text)
        if matches == 0:
            raise ValueError(f"Text to replace was not found in: {path}")
        if matches > 1 and not replace_all:
            raise ValueError(f"Text occurs {matches} times in {path}; use replace_all=True or a more specific match.")

        updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        replaced = matches if replace_all else 1
        return f"Replaced {replaced} occurrence(s) in {target.relative_to(root)}"

    return [workspace_write_file, workspace_edit_file]
