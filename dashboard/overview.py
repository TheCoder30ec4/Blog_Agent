"""Overview numbers: tokens from runs/*/llm.jsonl, published links, counts. Read only, no money for tokens."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)
_FILES: dict[str, tuple[int, float, list[tuple]]] = {}  # path -> (size, mtime, rows)
_LEGACY: dict[str, tuple[float, list[dict]]] = {}
NETS = {"blog": "Blog", "devto": "Dev.to", "linkedin": "LinkedIn", "x": "X"}


def _group(folder: str) -> str:
    return "other" if folder == "no-session" or folder.startswith("smoke-") else folder


def _rows(f: Path) -> list[tuple]:
    """(day, model, input, output, ok) per good line. Broken lines skipped. Cached by size and mtime."""
    st = f.stat()
    hit = _FILES.get(str(f))
    if hit and hit[:2] == (st.st_size, st.st_mtime):
        return hit[2]
    out = []
    for ln in f.read_text(errors="replace").splitlines():
        try:
            r = json.loads(ln)
            u = r.get("usage") or {}
            out.append((str(r["ts"])[:10], str(r.get("model") or "unknown")[:60], int(u.get("input_tokens") or 0),
                        int(u.get("output_tokens") or 0), bool(r.get("ok", True))))
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    _FILES[str(f)] = (st.st_size, st.st_mtime, out)
    return out


def tokens(runs_dir: Path, today: str | None = None) -> dict:
    root = runs_dir.resolve()
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    week = {(datetime.fromisoformat(today) - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7)}
    days14 = [(datetime.fromisoformat(today) - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(13, -1, -1)]
    z = lambda: {"input": 0, "output": 0, "calls": 0, "failed": 0}  # noqa: E731
    tot = {"today": z(), "week": z(), "all": z()}
    by_day, by_model, by_run = defaultdict(z), defaultdict(z), defaultdict(z)
    for f in sorted(root.glob("*/llm.jsonl")):
        if f.is_symlink() or root not in f.resolve().parents:
            continue
        try:
            rows = _rows(f)
        except OSError:
            continue
        for day, model, i, o, ok in rows:
            for b in (tot["all"], by_model[model], by_run[_group(f.parent.name)],
                      *([tot["today"]] if day == today else []), *([tot["week"]] if day in week else []),
                      *([by_day[day]] if day in days14 else [])):
                b["input"] += i
                b["output"] += o
                b["calls"] += 1
                b["failed"] += 0 if ok else 1
    top = lambda d: sorted(([k, v] for k, v in d.items()), key=lambda kv: -(kv[1]["input"] + kv[1]["output"]))[:12]  # noqa: E731
    return {**tot, "days": [[d, by_day.get(d, z())] for d in days14], "models": top(by_model), "runs": top(by_run)}


def https(u: object) -> str:
    u = str(u or "")
    return u if u.startswith("https://") and " " not in u and len(u) < 600 else ""


def legacy_links(runs_dir: Path) -> list[dict]:
    """Posts published before the store existed: PublishResult in the last checkpoint of each thread (read only)."""
    db = runs_dir / "checkpoints.sqlite"
    try:
        mt = db.stat().st_mtime
    except OSError:
        return []
    if (hit := _LEGACY.get(str(db))) and hit[0] == mt:
        return hit[1]
    out: list[dict] = []
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
        latest: dict[str, tuple[str, dict]] = {}
        for t in SqliteSaver(con).list(None):  # same walk as agents/variety.py backfill
            tid = t.config["configurable"].get("thread_id", "")
            vals = (t.checkpoint or {}).get("channel_values") or {}
            ts = str(t.checkpoint.get("ts", ""))
            if tid and vals.get("publish") and (tid not in latest or ts > latest[tid][0]):
                latest[tid] = (ts, vals)
        con.close()
        for tid, (ts, v) in latest.items():
            title = getattr(v.get("draft"), "title", "") or tid
            for net, attr in (("blog", "site_url"), ("devto", "devto_url")):
                if u := https(getattr(v["publish"], attr, "")):
                    out.append({"run_id": tid, "network": net, "title": title, "url": u, "date": ts[:10], "confirmed": True})
    except Exception as e:  # noqa: BLE001  old history is a nicety
        log.warning("legacy links skipped: %s", type(e).__name__)
    _LEGACY[str(db)] = (mt, out)
    return out


def links(store, runs_dir: Path) -> list[dict]:
    """Published first, newest first; unconfirmed posts are listed apart and marked."""
    out, seen = [], set()
    for p in store.posts(limit=500):
        st = p["status"]
        if st in ("published", "unconfirmed"):
            net = p["network"]
            u = https(p["url"])
            seen.add((p["run_id"], net))
            out.append({"run_id": p["run_id"], "network": net, "title": p["title"] or p["run_id"], "url": u,
                        "date": str(p["updated"])[:10], "confirmed": st == "published"})
    out += [x for x in legacy_links(runs_dir) if (x["run_id"], x["network"]) not in seen]
    return sorted(out, key=lambda x: (x["confirmed"], x["date"]), reverse=True)


def awaiting(posts: list[dict], runs: list[dict]) -> list[dict]:
    """Posts awaiting review, plus runs paused at a review whose draft is older than the post table."""
    out = [{"run_id": p["run_id"], "network": p["network"], "version": p["version"]}
           for p in posts if p["status"] == "awaiting_review"]
    have = {a["run_id"] for a in out}
    return out + [{"run_id": r["run_id"], "network": "draft", "version": None} for r in runs
                  if r["status"] == "running" and "review" in str(r["stage"]) and r["run_id"] not in have]


def overview(store, runs_dir: Path) -> dict:
    posts = store.posts(limit=500)
    pub: dict[str, int] = defaultdict(int)
    ls = links(store, runs_dir)
    for x in ls:
        if x["confirmed"]:
            pub[x["network"]] += 1
    runs = store.runs(50)
    tasks = store.browser_tasks(500)
    return {
        "tokens": tokens(runs_dir), "links": ls[:200], "published": dict(pub),
        "running": sum(r["status"] == "running" for r in runs),
        "awaiting": awaiting(posts, runs),
        "browser_cost_usd": round(sum(t["cost_usd"] or 0 for t in tasks), 4),
        "runs": [{"run_id": r["run_id"], "title": r["title"], "status": r["status"], "stage": r["stage"],
                  "updated": r["updated"]} for r in runs[:15]],
    }
