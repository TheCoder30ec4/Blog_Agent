"""Thread-safe SQLite store (WAL) shared by the agent, the dashboard and WhatsApp.

Every text and JSON value passes through redact() before it is written.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agents.utils.redact import redact
from agents.utils.settings import REPO_ROOT
from contracts.state import BrowserResult, SimReport, StyleChoice

__all__ = ["Store", "get_store", "reset_store"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, run_id TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL DEFAULT 'log', level TEXT NOT NULL DEFAULT 'info', stage TEXT NOT NULL DEFAULT '',
  text TEXT NOT NULL, data TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, direction TEXT NOT NULL, via TEXT NOT NULL,
  run_id TEXT NOT NULL DEFAULT '', document TEXT NOT NULL DEFAULT '', delivered INTEGER NOT NULL DEFAULT 1,
  text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL DEFAULT '', created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS posts(
  run_id TEXT NOT NULL, network TEXT NOT NULL, version INTEGER NOT NULL, text TEXT NOT NULL,
  status TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', image TEXT NOT NULL DEFAULT '',
  url TEXT NOT NULL DEFAULT '', preview_url TEXT NOT NULL DEFAULT '', sim TEXT, updated TEXT NOT NULL,
  PRIMARY KEY(run_id, network));
CREATE TABLE IF NOT EXISTS publish_claims(
  run_id TEXT NOT NULL, network TEXT NOT NULL, version INTEGER NOT NULL, ts TEXT NOT NULL,
  PRIMARY KEY(run_id, network));
CREATE TABLE IF NOT EXISTS media_used(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, key TEXT NOT NULL, kind TEXT NOT NULL,
  template TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS styles_used(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, format TEXT NOT NULL, opening TEXT NOT NULL,
  cover_style TEXT NOT NULL, ts TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS browser_tasks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL DEFAULT '', purpose TEXT NOT NULL,
  url TEXT NOT NULL, goal TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'running', result TEXT,
  cost_usd REAL NOT NULL DEFAULT 0, started TEXT NOT NULL, finished TEXT);
CREATE TABLE IF NOT EXISTS sims(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, network TEXT NOT NULL, report TEXT NOT NULL,
  ts TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _scrub(o: Any) -> Any:
    """Redact strings and dict keys before json.dumps escapes them (a quote or newline would hide a secret)."""
    if isinstance(o, str):
        return redact(o)
    if isinstance(o, dict):
        return {(redact(k) if isinstance(k, str) else k): _scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub(v) for v in o]
    return o


def _dump(obj: Any) -> str | None:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    return json.dumps(_scrub(obj), default=str, ensure_ascii=False)


def _load(raw: str | None) -> Any:
    return None if raw is None else json.loads(raw)


def default_path() -> Path:
    return Path(os.environ.get("BLOG_AGENT_RUNS_DIR") or REPO_ROOT / "runs") / "agent.sqlite"


class Store:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()  # ponycave: one lock for all calls; fine at this write rate
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout=30000")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._lock:
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _run(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, args)

    def _all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _page(self, table: str, where: list[str], args: list, after_id: int, limit: int, newest: bool):
        """Rows with id > after_id, oldest first; newest=True takes the latest `limit` rows instead."""
        where = [*where, "id > ?"]
        args = [*args, after_id]
        order = "DESC" if newest else "ASC"
        rows = self._all(
            f"SELECT * FROM {table} WHERE {' AND '.join(where)} ORDER BY id {order} LIMIT ?", (*args, int(limit))
        )
        return rows[::-1] if newest else rows

    # events
    def add_event(self, text: str, *, run_id: str = "", kind: str = "log", level: str = "info",
                  stage: str = "", data: Any = None) -> int:
        cur = self._run(
            "INSERT INTO events(ts, run_id, kind, level, stage, text, data) VALUES(?,?,?,?,?,?,?)",
            (_now(), run_id, kind, level, stage, redact(text), _dump(data)),
        )
        return int(cur.lastrowid)

    def events(self, after_id: int = 0, run_id: str | None = None, kind: str | None = None,
               level: str | None = None, limit: int = 200, newest: bool = False) -> list[dict]:
        where, args = [], []
        for col, val in (("run_id", run_id), ("kind", kind), ("level", level)):
            if val is not None:
                where.append(f"{col} = ?")
                args.append(val)
        rows = self._page("events", where, args, after_id, limit, newest)
        return [{**dict(r), "data": _load(r["data"])} for r in rows]

    def prune(self, days: int = 90) -> int:
        """Delete events older than `days`. Nothing else is pruned."""
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="milliseconds")
        return self._run("DELETE FROM events WHERE ts < ?", (cutoff,)).rowcount

    # messages
    def add_message(self, text: str, *, direction: str, via: str, run_id: str = "", document: str = "",
                    delivered: bool = True) -> int:
        if direction not in ("in", "out"):
            raise ValueError(f"direction must be 'in' or 'out', got {direction!r}")
        if via not in ("whatsapp", "dashboard", "agent"):
            raise ValueError(f"via must be whatsapp, dashboard or agent, got {via!r}")
        cur = self._run(
            "INSERT INTO messages(ts, direction, via, run_id, document, delivered, text) VALUES(?,?,?,?,?,?,?)",
            (_now(), direction, via, run_id, redact(document), int(delivered), redact(text)),
        )
        return int(cur.lastrowid)

    def messages(self, after_id: int = 0, limit: int = 200, newest: bool = False) -> list[dict]:
        rows = self._page("messages", ["1=1"], [], after_id, limit, newest)
        return [{**dict(r), "delivered": bool(r["delivered"])} for r in rows]

    # runs
    def upsert_run(self, run_id: str, *, title: str | None = None, source: str | None = None,
                   status: str | None = None, stage: str | None = None) -> None:
        now = _now()
        vals = {"title": title, "source": source, "status": status, "stage": stage}
        given = {k: redact(v) for k, v in vals.items() if v is not None}
        cols = "".join(f"{k}=excluded.{k}, " for k in given)
        self._run(
            f"INSERT INTO runs(run_id, {''.join(k + ', ' for k in given)}created, updated) "
            f"VALUES(?, {'?, ' * len(given)}?, ?) "
            f"ON CONFLICT(run_id) DO UPDATE SET {cols}updated=excluded.updated",
            (run_id, *given.values(), now, now),
        )

    def runs(self, limit: int = 50) -> list[dict]:
        rows = self._all("SELECT * FROM runs ORDER BY updated DESC, rowid DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def run(self, run_id: str) -> dict | None:
        rows = self._all("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return dict(rows[0]) if rows else None

    # posts
    def save_post(self, run_id: str, network: str, *, version: int, text: str, status: str, title: str = "",
                  image: str = "", url: str = "", preview_url: str = "", sim: Any = None) -> None:
        self._run(
            "INSERT INTO posts(run_id, network, version, text, status, title, image, url, preview_url, sim, updated)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id, network) DO UPDATE SET "
            "version=excluded.version, text=excluded.text, status=excluded.status, title=excluded.title, "
            "image=excluded.image, url=excluded.url, preview_url=excluded.preview_url, sim=excluded.sim, "
            "updated=excluded.updated",
            (run_id, network, version, redact(text), status, redact(title), redact(image), redact(url),
             redact(preview_url), _dump(sim), _now()),
        )

    @staticmethod
    def _post(r: sqlite3.Row) -> dict:
        return {**dict(r), "sim": _load(r["sim"])}

    def posts(self, run_id: str | None = None, status: str | None = None, limit: int = 100) -> list[dict]:
        where, args = ["1=1"], []
        for col, val in (("run_id", run_id), ("status", status)):
            if val is not None:
                where.append(f"{col} = ?")
                args.append(val)
        rows = self._all(
            f"SELECT * FROM posts WHERE {' AND '.join(where)} ORDER BY updated DESC, rowid DESC LIMIT ?",
            (*args, limit),
        )
        return [self._post(r) for r in rows]

    def get_post(self, run_id: str, network: str) -> dict | None:
        rows = self._all("SELECT * FROM posts WHERE run_id = ? AND network = ?", (run_id, network))
        return self._post(rows[0]) if rows else None

    # double-post guard: one INSERT on a primary key
    def claim_publish(self, run_id: str, network: str, version: int) -> bool:
        cur = self._run(
            "INSERT OR IGNORE INTO publish_claims(run_id, network, version, ts) VALUES(?,?,?,?)",
            (run_id, network, int(version), _now()),
        )
        return cur.rowcount == 1

    def release_publish(self, run_id: str, network: str) -> None:
        self._run("DELETE FROM publish_claims WHERE run_id = ? AND network = ?", (run_id, network))

    def publish_claim(self, run_id: str, network: str) -> dict | None:
        rows = self._all("SELECT * FROM publish_claims WHERE run_id = ? AND network = ?", (run_id, network))
        return dict(rows[0]) if rows else None

    # variety
    def use_media(self, run_id: str, key: str, kind: str, template: str = "") -> None:
        self._run("INSERT INTO media_used(run_id, key, kind, template, ts) VALUES(?,?,?,?,?)",
                  (run_id, redact(key), kind, template, _now()))

    def _recent_runs(self, table: str, n: int, exclude_run: str | None) -> list[str]:
        rows = self._all(
            f"SELECT run_id FROM {table} WHERE run_id != ? GROUP BY run_id ORDER BY MAX(id) DESC LIMIT ?",
            (exclude_run or "", int(n)),
        )
        return [r["run_id"] for r in rows]

    def recent_media(self, posts: int = 10, exclude_run: str | None = None) -> list[dict]:
        """Media rows (newest first) of the last `posts` distinct runs."""
        ids = self._recent_runs("media_used", posts, exclude_run)
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self._all(
            f"SELECT run_id, key, kind, template FROM media_used WHERE run_id IN ({q}) ORDER BY id DESC", tuple(ids)
        )
        return [dict(r) for r in rows]

    def use_style(self, run_id: str, style: StyleChoice) -> None:
        self._run("INSERT INTO styles_used(run_id, format, opening, cover_style, ts) VALUES(?,?,?,?,?)",
                  (run_id, style.format, style.opening, style.cover_style, _now()))

    def recent_styles(self, posts: int = 5, exclude_run: str | None = None) -> list[StyleChoice]:
        """Latest style of each of the last `posts` runs, newest first."""
        out = []
        for rid in self._recent_runs("styles_used", posts, exclude_run):
            r = self._all(
                "SELECT format, opening, cover_style FROM styles_used WHERE run_id = ? ORDER BY id DESC LIMIT 1",
                (rid,),
            )[0]
            out.append(StyleChoice(**dict(r)))
        return out

    # browser tasks
    def add_browser_task(self, run_id: str, purpose: str, url: str, goal: str) -> int:
        cur = self._run("INSERT INTO browser_tasks(run_id, purpose, url, goal, started) VALUES(?,?,?,?,?)",
                        (run_id, purpose, redact(url), redact(goal), _now()))
        return int(cur.lastrowid)

    def finish_browser_task(self, task_id: int, result: BrowserResult) -> None:
        self._run("UPDATE browser_tasks SET status=?, result=?, cost_usd=?, finished=? WHERE id=?",
                  (result.status, _dump(result), result.cost_usd, _now(), task_id))

    def browser_tasks(self, limit: int = 50) -> list[dict]:
        rows = self._all("SELECT * FROM browser_tasks ORDER BY id DESC LIMIT ?", (limit,))
        return [{**dict(r), "result": _load(r["result"])} for r in rows]

    # sims
    def add_sim(self, run_id: str, report: SimReport) -> None:
        self._run("INSERT INTO sims(run_id, network, report, ts) VALUES(?,?,?,?)",
                  (run_id, report.network, _dump(report), _now()))

    def sims(self, run_id: str | None = None, limit: int = 50) -> list[dict]:
        where, args = "", ()
        if run_id is not None:
            where, args = "WHERE run_id = ?", (run_id,)
        rows = self._all(f"SELECT * FROM sims {where} ORDER BY id DESC LIMIT ?", (*args, limit))
        return [{"id": r["id"], "run_id": r["run_id"], "ts": r["ts"], **_load(r["report"])} for r in rows]


_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    """Cached singleton; re-opened if BLOG_AGENT_RUNS_DIR now points elsewhere."""
    global _store
    with _store_lock:
        if _store is None or _store.path != default_path():
            if _store is not None:
                _store.close()
            _store = Store()
        return _store


def reset_store() -> None:
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = None
