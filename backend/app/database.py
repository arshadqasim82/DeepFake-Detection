import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from app.core.config import DATABASE_PATH, STORAGE_ROOT


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize() -> None:
    with connect() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                report_json TEXT,
                error TEXT
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS analyses_created_idx ON analyses(created_at DESC)"
        )


def create_analysis(analysis_id: UUID, original_name: str, file_path: Path) -> dict[str, Any]:
    now = _now()
    with connect() as connection:
        connection.execute(
            "INSERT INTO analyses (id, original_name, file_path, status, progress, created_at, updated_at) "
            "VALUES (?, ?, ?, 'queued', 0, ?, ?)",
            (str(analysis_id), original_name, str(file_path), now, now),
        )
    return get_analysis(str(analysis_id))


def update_analysis(
    analysis_id: str,
    *,
    status: str | None = None,
    progress: int | None = None,
    report: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    updates = ["updated_at = ?"]
    values: list[Any] = [_now()]
    for column, value in (("status", status), ("progress", progress), ("error", error)):
        if value is not None:
            updates.append(f"{column} = ?")
            values.append(value)
    if report is not None:
        updates.append("report_json = ?")
        values.append(json.dumps(report, separators=(",", ":")))
    values.append(analysis_id)
    with connect() as connection:
        cursor = connection.execute(
            f"UPDATE analyses SET {', '.join(updates)} WHERE id = ?", values
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Analysis {analysis_id} was not found.")


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
        ).fetchone()
    return _decode(row) if row else None


def list_analyses(limit: int = 50) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_decode(row) for row in rows]


def delete_analysis(analysis_id: str) -> bool:
    with connect() as connection:
        cursor = connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        return cursor.rowcount > 0


def recover_interrupted_analyses() -> list[str]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT id FROM analyses WHERE status IN ('queued', 'processing')"
        ).fetchall()
        connection.execute(
            "UPDATE analyses SET status = 'queued', updated_at = ? WHERE status = 'processing'",
            (_now(),),
        )
    return [row["id"] for row in rows]


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    report_json = result.pop("report_json")
    result["report"] = json.loads(report_json) if report_json else None
    return result
