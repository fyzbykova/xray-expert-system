import json
import sqlite3
from pathlib import Path

class StudyRepository:
    """Доступ к SQLite: сохранение исследований, матриц и заключений."""

    def __init__(self, db_path: str = "studies.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS studies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    probabilities TEXT NOT NULL,
                    distances TEXT NOT NULL,
                    hypotheses TEXT NOT NULL,
                    report TEXT NOT NULL
                )
            """)

    def save(self, probabilities: dict, distances: dict,
             hypotheses: list, report: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO studies (created_at, probabilities, distances, hypotheses, report) "
                "VALUES (datetime('now'), ?, ?, ?, ?)",
                (json.dumps(probabilities, ensure_ascii=False),
                 json.dumps(distances, ensure_ascii=False),
                 json.dumps(hypotheses, ensure_ascii=False),
                 report),
            )
            return cur.lastrowid

    def load(self, study_id: int) -> dict | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT id, created_at, probabilities, distances, hypotheses, report "
                "FROM studies WHERE id = ?", (study_id,)
            ).fetchone()
        if not row:
            return None
        return {
            "id": row[0], "created_at": row[1],
            "probabilities": json.loads(row[2]),
            "distances": json.loads(row[3]),
            "hypotheses": json.loads(row[4]),
            "report": row[5],
        }

    def list_all(self) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, created_at, report FROM studies ORDER BY id DESC"
            ).fetchall()
        return [{"id": r[0], "created_at": r[1], "report": r[2]} for r in rows]