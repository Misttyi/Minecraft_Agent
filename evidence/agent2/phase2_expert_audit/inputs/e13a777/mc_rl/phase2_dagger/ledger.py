"""SQLite budget ledger with pre-charge and settle semantics.

The ledger is intentionally separate from the frozen Phase 1 ledgers.  It is
opened with WAL off and committed atomically so a crash leaves either the
pre-charged row or a settled row, never an inconsistent intermediate state.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from mc_rl.phase2_dagger.constants import (
    COLLECTION_BUDGET,
    EVAL_BUDGET,
    GLOBAL_TRAINING_BUDGET,
    RUN,
)


def _now():
    return datetime.now(timezone.utc).isoformat()


class Ledger:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else RUN / "budget.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), isolation_level=None)
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self._create()

    def _create(self):
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS launches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                seed INTEGER NOT NULL,
                role TEXT NOT NULL,
                status TEXT NOT NULL,
                ticks INTEGER NOT NULL DEFAULT 0,
                macros INTEGER NOT NULL DEFAULT 0,
                wall_seconds REAL NOT NULL DEFAULT 0,
                error TEXT,
                created TEXT NOT NULL,
                updated TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                launch_id INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                round TEXT NOT NULL,
                tick INTEGER NOT NULL,
                macro TEXT NOT NULL,
                source TEXT NOT NULL,
                expert INTEGER NOT NULL DEFAULT 0,
                query INTEGER NOT NULL DEFAULT 0
            );
            """
        )

    def close(self):
        self.db.close()

    def precharge(self, kind, seed, role):
        cur = self.db.execute(
            "INSERT INTO launches(kind, seed, role, status, created, updated) "
            "VALUES(?,?,?,?,?,?)",
            (kind, seed, role, "precharged", _now(), _now()),
        )
        return cur.lastrowid

    def settle(self, launch_id, *, ticks, macros, wall_seconds, error=None,
               status="completed"):
        self.db.execute(
            "UPDATE launches SET ticks=?, macros=?, wall_seconds=?, error=?, status=?, "
            "updated=? WHERE id=?",
            (ticks, macros, wall_seconds, error, status, _now(), launch_id),
        )

    def record_decision(self, launch_id, seed, round_id, tick, macro, source,
                        expert=False, query=False):
        self.db.execute(
            "INSERT INTO decisions(launch_id, seed, round, tick, macro, source, expert, query) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (launch_id, seed, round_id, int(tick), macro, source,
             int(bool(expert)), int(bool(query))),
        )

    def totals(self, kind=None):
        where = "" if kind is None else " WHERE kind = ?"
        args = () if kind is None else (kind,)
        launches = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(ticks),0), COALESCE(SUM(macros),0), "
            "COALESCE(SUM(wall_seconds),0) FROM launches" + where, args).fetchone()
        decision_where = ""
        decision_args = ()
        if kind is not None:
            decision_where = (" WHERE launch_id IN (SELECT id FROM launches WHERE kind = ?)")
            decision_args = (kind,)
        decisions = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(expert),0), COALESCE(SUM(query),0) "
            "FROM decisions" + decision_where, decision_args).fetchone()
        return dict(launches=launches[0], ticks=launches[1], macros=launches[2],
                    wall_seconds=launches[3], decisions=decisions[0],
                    expert_decisions=decisions[1], queries=decisions[2])

    def summary(self):
        return dict(
            collection=self.totals("collect"),
            evaluation=self.totals("eval"),
            collection_cap=COLLECTION_BUDGET,
            evaluation_cap=EVAL_BUDGET,
            global_training_cap=GLOBAL_TRAINING_BUDGET,
        )

    def write_summary(self):
        path = self.path.with_name("budget_summary.json")
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.summary(), indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        tmp.replace(path)
        return path
