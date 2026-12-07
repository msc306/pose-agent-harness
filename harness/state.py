"""Saved state of runs in SQLite. Every write is a checkpoint the loop can resume from."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    task          TEXT NOT NULL,
    status        TEXT NOT NULL,          -- running | waiting_approval | completed | stopped | failed
    stop_reason   TEXT,
    outcome       TEXT,                   -- JSON result of the terminal tool
    model         TEXT,
    steps         INTEGER NOT NULL DEFAULT 0,
    seconds       REAL NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    invalid_calls INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    run_id  TEXT NOT NULL,
    seq     INTEGER NOT NULL,
    message TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS actions (
    run_id     TEXT NOT NULL,
    key        TEXT NOT NULL,             -- hash of tool name and arguments
    tool       TEXT NOT NULL,
    args       TEXT NOT NULL,
    status     TEXT NOT NULL,             -- pending_approval | approved | denied | started | done | failed
    result     TEXT,
    cost_usd   REAL NOT NULL DEFAULT 0,
    note       TEXT,                      -- reason given with an approval decision
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, key)
);
"""

FINAL_STATUSES = ("completed", "stopped", "failed")


@dataclass
class Run:
    run_id: str
    task: dict[str, Any]
    status: str
    stop_reason: str | None
    outcome: dict[str, Any] | None
    model: str | None
    steps: int
    seconds: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    invalid_calls: int
    created_at: float
    updated_at: float

    @property
    def final(self) -> bool:
        return self.status in FINAL_STATUSES


@dataclass
class Action:
    run_id: str
    key: str
    tool: str
    args: dict[str, Any]
    status: str
    result: dict[str, Any] | None
    cost_usd: float
    note: str | None
    created_at: float
    updated_at: float


class StateStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # --- runs -------------------------------------------------------------

    def create_run(self, run_id: str, task: dict[str, Any], model: str | None, messages: list[dict[str, Any]]) -> None:
        now = time.time()
        with self._db:
            self._db.execute("BEGIN")
            self._db.execute(
                "INSERT INTO runs (run_id, task, status, model, created_at, updated_at) VALUES (?, ?, 'running', ?, ?, ?)",
                (run_id, json.dumps(task, ensure_ascii=False), model, now, now),
            )
            for seq, message in enumerate(messages):
                self._db.execute("INSERT INTO messages (run_id, seq, message) VALUES (?, ?, ?)", (run_id, seq, json.dumps(message, ensure_ascii=False)))

    def get_run(self, run_id: str) -> Run | None:
        row = self._db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._run(row) if row else None

    def list_runs(self) -> list[Run]:
        return [self._run(row) for row in self._db.execute("SELECT * FROM runs ORDER BY created_at DESC")]

    def update_run(self, run_id: str, **fields: Any) -> None:
        if "outcome" in fields and fields["outcome"] is not None:
            fields["outcome"] = json.dumps(fields["outcome"], ensure_ascii=False)
        fields["updated_at"] = time.time()
        columns = ", ".join(f"{name} = ?" for name in fields)
        self._db.execute(f"UPDATE runs SET {columns} WHERE run_id = ?", (*fields.values(), run_id))

    def add_usage(self, run_id: str, *, steps: int = 0, cost_usd: float = 0.0, prompt_tokens: int = 0, completion_tokens: int = 0, seconds: float = 0.0, invalid_calls: int = 0) -> None:
        self._db.execute(
            "UPDATE runs SET steps = steps + ?, cost_usd = cost_usd + ?, prompt_tokens = prompt_tokens + ?, completion_tokens = completion_tokens + ?,"
            " seconds = seconds + ?, invalid_calls = invalid_calls + ?, updated_at = ? WHERE run_id = ?",
            (steps, cost_usd, prompt_tokens, completion_tokens, seconds, invalid_calls, time.time(), run_id),
        )

    @staticmethod
    def _run(row: sqlite3.Row) -> Run:
        return Run(
            run_id=row["run_id"], task=json.loads(row["task"]), status=row["status"], stop_reason=row["stop_reason"],
            outcome=json.loads(row["outcome"]) if row["outcome"] else None, model=row["model"], steps=row["steps"],
            seconds=row["seconds"], cost_usd=row["cost_usd"], prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"], invalid_calls=row["invalid_calls"],
            created_at=row["created_at"], updated_at=row["updated_at"],
        )

    # --- messages ---------------------------------------------------------

    def messages(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT message FROM messages WHERE run_id = ? ORDER BY seq", (run_id,))
        return [json.loads(row["message"]) for row in rows]

    def add_message(self, run_id: str, message: dict[str, Any]) -> None:
        self._db.execute(
            "INSERT INTO messages (run_id, seq, message) SELECT ?, COALESCE(MAX(seq), -1) + 1, ? FROM messages WHERE run_id = ?",
            (run_id, json.dumps(message, ensure_ascii=False), run_id),
        )

    # --- actions (tool calls) ---------------------------------------------

    def get_action(self, run_id: str, key: str) -> Action | None:
        row = self._db.execute("SELECT * FROM actions WHERE run_id = ? AND key = ?", (run_id, key)).fetchone()
        return self._action(row) if row else None

    def list_actions(self, run_id: str, status: str | None = None) -> list[Action]:
        sql, params = "SELECT * FROM actions WHERE run_id = ?", [run_id]
        if status:
            sql, params = sql + " AND status = ?", [run_id, status]
        return [self._action(row) for row in self._db.execute(sql + " ORDER BY created_at", params)]

    def count_executions(self, run_id: str, tool: str) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) AS n FROM actions WHERE run_id = ? AND tool = ? AND status IN ('started', 'done', 'failed')", (run_id, tool)
        ).fetchone()
        return int(row["n"])

    def put_action(self, run_id: str, key: str, tool: str, args: dict[str, Any], status: str) -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO actions (run_id, key, tool, args, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (run_id, key) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at",
            (run_id, key, tool, json.dumps(args, ensure_ascii=False), status, now, now),
        )

    def set_action(self, run_id: str, key: str, status: str, *, result: dict[str, Any] | None = None, cost_usd: float | None = None, note: str | None = None) -> None:
        fields: dict[str, Any] = {"status": status, "updated_at": time.time()}
        if result is not None:
            fields["result"] = json.dumps(result, ensure_ascii=False)
        if cost_usd is not None:
            fields["cost_usd"] = cost_usd
        if note is not None:
            fields["note"] = note
        columns = ", ".join(f"{name} = ?" for name in fields)
        self._db.execute(f"UPDATE actions SET {columns} WHERE run_id = ? AND key = ?", (*fields.values(), run_id, key))

    def decide(self, run_id: str, key: str, approved: bool, note: str = "") -> bool:
        """Record a human decision for a waiting action. Returns False if nothing was waiting."""
        cur = self._db.execute(
            "UPDATE actions SET status = ?, note = ?, updated_at = ? WHERE run_id = ? AND key = ? AND status = 'pending_approval'",
            ("approved" if approved else "denied", note, time.time(), run_id, key),
        )
        return cur.rowcount == 1

    @staticmethod
    def _action(row: sqlite3.Row) -> Action:
        return Action(
            run_id=row["run_id"], key=row["key"], tool=row["tool"], args=json.loads(row["args"]), status=row["status"],
            result=json.loads(row["result"]) if row["result"] else None, cost_usd=row["cost_usd"], note=row["note"],
            created_at=row["created_at"], updated_at=row["updated_at"],
        )
