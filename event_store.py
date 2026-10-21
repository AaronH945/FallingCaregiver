
from __future__ import annotations
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).with_name("events.db")

class EventStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self):
        con = sqlite3.connect(DB_PATH, check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self):
        with self._connect() as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    probability REAL NOT NULL,
                    raw_label TEXT,
                    risk TEXT,
                    note TEXT
                )
            """)
            con.commit()

    def add(
        self,
        session_id: str,
        category: str,
        probability: float,
        raw_label: str = "",
        risk: str = "LOW",
        note: str = ""
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as con:
            cur = con.execute(
                """INSERT INTO events
                   (session_id, created_at, category, probability, raw_label, risk, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    now,
                    category,
                    probability,
                    raw_label,
                    risk,
                    note
                ),
            )
            con.commit()
            return int(cur.lastrowid)

    def list(self, session_id: Optional[str] = None, limit: int = 100):
        with self._connect() as con:
            if session_id:
                rows = con.execute(
                    "SELECT * FROM events WHERE session_id=? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()

        return [dict(r) for r in rows]
