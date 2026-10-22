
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
                    note TEXT,
                    event_id TEXT,
                    adl_probability REAL,
                    fall_probability REAL,
                    event_state TEXT,
                    risk_level TEXT,
                    user_message TEXT,
                    intent TEXT,
                    intent_source TEXT,
                    llm_model TEXT,
                    agent_reply TEXT,
                    notification_state TEXT
                )
            """)
            con.commit()

            # Automatic migration for existing database tables
            cur = con.execute("PRAGMA table_info(events)")
            existing_cols = {row["name"] for row in cur.fetchall()}
            
            new_columns = [
                ("event_id", "TEXT"),
                ("adl_probability", "REAL"),
                ("fall_probability", "REAL"),
                ("event_state", "TEXT"),
                ("risk_level", "TEXT"),
                ("user_message", "TEXT"),
                ("intent", "TEXT"),
                ("intent_source", "TEXT"),
                ("llm_model", "TEXT"),
                ("agent_reply", "TEXT"),
                ("notification_state", "TEXT"),
            ]
            for col_name, col_type in new_columns:
                if col_name not in existing_cols:
                    con.execute(f"ALTER TABLE events ADD COLUMN {col_name} {col_type}")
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
                   (session_id, created_at, category, probability, raw_label, risk, note,
                    fall_probability, adl_probability, risk_level, event_state)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    now,
                    category,
                    probability,
                    raw_label,
                    risk,
                    note,
                    probability if category == "FALL" else 0.0,
                    1.0 - probability if category == "FALL" else 1.0,
                    risk,
                    "FALL_DETECTED" if category == "FALL" else "MONITORING"
                ),
            )
            con.commit()
            return int(cur.lastrowid)

    def add_extended(
        self,
        session_id: str,
        event_id: str,
        category: str,
        probability: float,
        raw_label: str = "",
        risk: str = "LOW",
        note: str = "",
        adl_probability: float = 1.0,
        fall_probability: float = 0.0,
        event_state: str = "MONITORING",
        risk_level: str = "LOW",
        user_message: str = "",
        intent: str = "",
        intent_source: str = "RULE",
        llm_model: str = "",
        agent_reply: str = "",
        notification_state: str = "NONE",
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as con:
            cur = con.execute(
                """INSERT INTO events
                   (session_id, created_at, category, probability, raw_label, risk, note,
                    event_id, adl_probability, fall_probability, event_state, risk_level,
                    user_message, intent, intent_source, llm_model, agent_reply, notification_state)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    now,
                    category,
                    probability,
                    raw_label,
                    risk,
                    note,
                    event_id,
                    adl_probability,
                    fall_probability,
                    event_state,
                    risk_level,
                    user_message,
                    intent,
                    intent_source,
                    llm_model,
                    agent_reply,
                    notification_state,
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

