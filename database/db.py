"""SQLite persistence: papers library, runs, audit traces, briefings, settings.

A new connection is opened per operation so the database can be shared safely between
the Streamlit UI thread and the background agent thread. WAL mode allows the UI to read
while the agent writes.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    title_key       TEXT,
    abstract        TEXT,
    authors         TEXT,           -- JSON list
    source          TEXT,
    url             TEXT,
    published       TEXT,
    categories      TEXT,           -- JSON list
    topic           TEXT,
    keyword_score   INTEGER,
    relevance_score INTEGER,
    status          TEXT,           -- screened | below_threshold | analysed | analysed_low
    summary         TEXT,
    analysis        TEXT,           -- JSON PaperAnalysis
    analysis_engine TEXT,
    safety_flags    TEXT,           -- JSON list of injection categories
    is_demo         INTEGER NOT NULL DEFAULT 0,
    analysed_at     TEXT,
    first_seen      TEXT NOT NULL,
    last_seen       TEXT NOT NULL,
    last_run_id     TEXT
);
CREATE INDEX IF NOT EXISTS idx_papers_title_key ON papers(title_key);
CREATE INDEX IF NOT EXISTS idx_papers_topic ON papers(topic);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    mode            TEXT NOT NULL,
    topic           TEXT,
    config          TEXT,
    status          TEXT NOT NULL,  -- running | completed | partial | stopped | failed | interrupted
    end_reason      TEXT,
    analysis_engine TEXT,
    started_at      TEXT NOT NULL,
    ended_at        TEXT,
    heartbeat       TEXT,
    stop_requested  INTEGER NOT NULL DEFAULT 0,
    current_action  TEXT,
    stats           TEXT,
    error           TEXT
);

CREATE TABLE IF NOT EXISTS traces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    ts              TEXT NOT NULL,
    stage           TEXT,
    action          TEXT,
    tool            TEXT,
    input_summary   TEXT,
    output_summary  TEXT,
    decision        TEXT,
    status          TEXT,
    error           TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_run ON traces(run_id, id);

CREATE TABLE IF NOT EXISTS briefings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    topic           TEXT,
    mode            TEXT,
    markdown        TEXT NOT NULL,
    data            TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL
);
"""

PAPER_JSON_FIELDS = ("authors", "categories", "analysis", "safety_flags")
SORTS = {
    "relevance": "COALESCE(relevance_score, keyword_score, 0) DESC, last_seen DESC",
    "newest": "published DESC, last_seen DESC",
    "recently_seen": "last_seen DESC",
    "title": "title COLLATE NOCASE ASC",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _loads(value: str | None, default: Any) -> Any:
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")  # persistent setting; lets the UI read while the agent writes
            conn.executescript(SCHEMA)

    def _thread_conn(self) -> sqlite3.Connection:
        """One connection per thread (sqlite3 connections must not be shared across threads)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL; avoids an fsync per trace row
            self._local.conn = conn
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._thread_conn()
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    # ------------------------------------------------------------------ settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return _loads(row["value"], default) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )

    # ------------------------------------------------------------------ papers
    def find_existing(self, paper_ids: list[str], title_keys: list[str]) -> dict[str, dict]:
        """Return existing library rows matching any of the IDs or title keys.

        The result is keyed by both paper_id and title_key so callers can look up either.
        """
        found: dict[str, dict] = {}
        if not paper_ids and not title_keys:
            return found
        with self.connect() as conn:
            for chunk_field, values in (("paper_id", paper_ids), ("title_key", title_keys)):
                values = [v for v in values if v]
                for i in range(0, len(values), 500):
                    part = values[i:i + 500]
                    q = f"SELECT * FROM papers WHERE {chunk_field} IN ({','.join('?' * len(part))})"
                    for row in conn.execute(q, part):
                        d = self._paper_row(row)
                        found[d["paper_id"]] = d
                        if d.get("title_key"):
                            found[d["title_key"]] = d
        return found

    def upsert_paper(self, record: dict) -> bool:
        """Insert or update a paper. Returns True if it was new to the library.

        On update, existing analysis is preserved unless the record carries a new one,
        and ``first_seen`` is never changed.
        """
        now = utcnow()
        rec = dict(record)
        for f in PAPER_JSON_FIELDS:
            if f in rec and not isinstance(rec[f], str) and rec[f] is not None:
                rec[f] = json.dumps(rec[f])
        rec.setdefault("last_seen", now)
        rec["is_demo"] = int(bool(rec.get("is_demo")))
        with self.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM papers WHERE paper_id=?", (rec["paper_id"],)
            ).fetchone() is not None
            if not exists:
                rec.setdefault("first_seen", now)
                cols = ",".join(rec)
                conn.execute(
                    f"INSERT INTO papers({cols}) VALUES({','.join('?' * len(rec))})", list(rec.values())
                )
                return True
            rec.pop("first_seen", None)
            if rec.get("analysis") in (None, "null"):
                for k in ("analysis", "summary", "analysis_engine", "analysed_at"):
                    rec.pop(k, None)
                # Don't downgrade an analysed paper back to 'screened'.
                row = conn.execute("SELECT status FROM papers WHERE paper_id=?", (rec["paper_id"],)).fetchone()
                if row and row["status"] in ("analysed", "analysed_low"):
                    rec.pop("status", None)
                    rec.pop("relevance_score", None)
                elif rec.get("relevance_score") is None:
                    rec.pop("relevance_score", None)
            sets = ",".join(f"{k}=?" for k in rec if k != "paper_id")
            conn.execute(
                f"UPDATE papers SET {sets} WHERE paper_id=?",
                [v for k, v in rec.items() if k != "paper_id"] + [rec["paper_id"]],
            )
            return False

    def get_paper(self, paper_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE paper_id=?", (paper_id,)).fetchone()
        return self._paper_row(row) if row else None

    def search_papers(self, query: str = "", *, topic: str | None = None, mode: str | None = None,
                      min_score: int = 0, statuses: list[str] | None = None,
                      sort: str = "relevance", limit: int = 500) -> list[dict]:
        clauses, params = [], []
        if query:
            clauses.append("(title LIKE ? OR abstract LIKE ? OR summary LIKE ? OR authors LIKE ?)")
            like = f"%{query}%"
            params += [like] * 4
        if topic:
            clauses.append("topic = ?")
            params.append(topic)
        if mode == "demo":
            clauses.append("is_demo = 1")
        elif mode == "live":
            clauses.append("is_demo = 0")
        if min_score:
            clauses.append("COALESCE(relevance_score, keyword_score, 0) >= ?")
            params.append(min_score)
        if statuses:
            clauses.append(f"status IN ({','.join('?' * len(statuses))})")
            params += statuses
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        order = SORTS.get(sort, SORTS["relevance"])
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM papers {where} ORDER BY {order} LIMIT ?", params + [int(limit)]
            ).fetchall()
        return [self._paper_row(r) for r in rows]

    def list_topics(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT topic FROM papers WHERE topic IS NOT NULL ORDER BY topic"
            ).fetchall()
        return [r["topic"] for r in rows]

    def count_papers(self, mode: str | None = None) -> dict[str, int]:
        where = {"demo": "WHERE is_demo=1", "live": "WHERE is_demo=0"}.get(mode or "", "")
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS total, "
                f"SUM(CASE WHEN status IN ('analysed','analysed_low') THEN 1 ELSE 0 END) AS analysed, "
                f"SUM(CASE WHEN status='analysed' THEN 1 ELSE 0 END) AS relevant "
                f"FROM papers {where}"
            ).fetchone()
        return {k: int(row[k] or 0) for k in ("total", "analysed", "relevant")}

    def delete_demo_data(self) -> int:
        """Operator action (not available to the agent): clear sample papers."""
        with self.connect() as conn:
            return conn.execute("DELETE FROM papers WHERE is_demo=1").rowcount

    @staticmethod
    def _paper_row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["authors"] = _loads(d.get("authors"), [])
        d["categories"] = _loads(d.get("categories"), [])
        d["analysis"] = _loads(d.get("analysis"), None)
        d["safety_flags"] = _loads(d.get("safety_flags"), [])
        d["is_demo"] = bool(d.get("is_demo"))
        return d

    # ------------------------------------------------------------------ runs
    def create_run(self, mode: str, topic: str, config: dict, run_id: str | None = None) -> str:
        run_id = run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO runs(run_id, mode, topic, config, status, started_at, heartbeat, current_action) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (run_id, mode, topic, json.dumps(config), "running", now, now, "starting"),
            )
        return run_id

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        if "stats" in fields and not isinstance(fields["stats"], str):
            fields["stats"] = json.dumps(fields["stats"])
        sets = ",".join(f"{k}=?" for k in fields)
        with self.connect() as conn:
            conn.execute(f"UPDATE runs SET {sets} WHERE run_id=?", list(fields.values()) + [run_id])

    def heartbeat(self, run_id: str, current_action: str | None = None) -> None:
        fields: dict[str, Any] = {"heartbeat": utcnow()}
        if current_action is not None:
            fields["current_action"] = current_action[:300]
        self.update_run(run_id, **fields)

    def request_stop(self, run_id: str | None = None) -> int:
        """Set the kill-switch flag for one run, or for every running run."""
        with self.connect() as conn:
            if run_id:
                return conn.execute(
                    "UPDATE runs SET stop_requested=1 WHERE run_id=? AND status='running'", (run_id,)
                ).rowcount
            return conn.execute("UPDATE runs SET stop_requested=1 WHERE status='running'").rowcount

    def is_stop_requested(self, run_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT stop_requested FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return bool(row and row["stop_requested"])

    def get_run(self, run_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return self._run_row(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._run_row(r) for r in rows]

    def get_active_run(self) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE status='running' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return self._run_row(row) if row else None

    def mark_stale_runs(self, max_age_seconds: int = 120) -> int:
        """Runs whose heartbeat stopped (e.g. app restarted mid-run) become 'interrupted'."""
        cutoff = datetime.now(timezone.utc).timestamp() - max_age_seconds
        n = 0
        for run in [r for r in self.list_runs(200) if r["status"] == "running"]:
            hb = datetime.fromisoformat(run["heartbeat"] or run["started_at"]).timestamp()
            if hb < cutoff:
                self.update_run(run["run_id"], status="interrupted", ended_at=utcnow(),
                                end_reason="process ended without completing (no heartbeat)")
                n += 1
        return n

    @staticmethod
    def _run_row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["config"] = _loads(d.get("config"), {})
        d["stats"] = _loads(d.get("stats"), {})
        d["stop_requested"] = bool(d.get("stop_requested"))
        return d

    # ------------------------------------------------------------------ traces
    def add_trace(self, run_id: str, **fields: Any) -> None:
        cols = ["run_id", "ts"] + list(fields)
        with self.connect() as conn:
            conn.execute(
                f"INSERT INTO traces({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                [run_id, fields.pop("ts", None) or utcnow()] + list(fields.values()),
            )

    def get_traces(self, run_id: str, after_id: int = 0) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces WHERE run_id=? AND id>? ORDER BY id", (run_id, after_id)
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ briefings
    def save_briefing(self, run_id: str, topic: str, mode: str, markdown: str, data: dict) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO briefings(run_id, created_at, topic, mode, markdown, data) VALUES(?,?,?,?,?,?)",
                (run_id, utcnow(), topic, mode, markdown, json.dumps(data)),
            )
            return int(cur.lastrowid)

    def list_briefings(self, limit: int = 100) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM briefings ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = _loads(d.get("data"), {})
            out.append(d)
        return out
