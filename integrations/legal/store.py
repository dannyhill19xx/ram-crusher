"""Persistence for the legal appliance (SQLite, single-node, on-prem).

Stores document metadata, their analyses (card/risks/summary/review as JSON), and an audit log —
everything stays in one file inside the customer's contour. Thread-safe (a lock + one connection
opened with check_same_thread=False), which is enough for the single-box pilot.
"""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LegalStore:
    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init()

    def _init(self):
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL, pages INTEGER, uploaded_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS analyses(
                    doc_id INTEGER PRIMARY KEY REFERENCES documents(id),
                    result_json TEXT NOT NULL, analyzed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS audit(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL, action TEXT NOT NULL, detail TEXT);
                """)
            self._conn.commit()

    def add_document(self, source: str, pages: int = 0) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO documents(source, pages, uploaded_at) VALUES(?,?,?)",
                (source, int(pages or 0), _now()))
            self._conn.commit()
            return cur.lastrowid

    def save_analysis(self, doc_id: int, result: dict):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO analyses(doc_id, result_json, analyzed_at) VALUES(?,?,?)",
                (doc_id, json.dumps(result, ensure_ascii=False), _now()))
            self._conn.commit()

    def get_analysis(self, doc_id: int) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json FROM analyses WHERE doc_id=?", (doc_id,)).fetchone()
        return json.loads(row["result_json"]) if row else None

    def list_documents(self) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT d.id, d.source, d.pages, d.uploaded_at,
                          (a.doc_id IS NOT NULL) AS analyzed
                   FROM documents d LEFT JOIN analyses a ON a.doc_id=d.id
                   ORDER BY d.id DESC""").fetchall()
        return [dict(r) for r in rows]

    def log(self, action: str, detail: str = ""):
        with self._lock:
            self._conn.execute("INSERT INTO audit(ts, action, detail) VALUES(?,?,?)",
                               (_now(), action, detail))
            self._conn.commit()

    def audit(self, limit: int = 200) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, action, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
