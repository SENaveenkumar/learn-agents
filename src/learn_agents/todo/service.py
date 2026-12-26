"""Todo business logic — shared by FastMCP server and LangChain tools."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from learn_agents.todo.db import DB_PATH, get_connection

StatusFilter = Literal["pending", "completed", "all"]


class TodoError(Exception):
    """Domain / persistence error for todo operations."""


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "description": row["description"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def add_todo(
    title: str,
    description: str = "",
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    title = (title or "").strip()
    if not title:
        raise TodoError("Title is required")
    description = (description or "").strip()
    todo_id = str(uuid.uuid4())
    ts = _now()
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO todos (id, title, description, status, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                (todo_id, title, description, ts, ts),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
    except sqlite3.IntegrityError as exc:
        raise TodoError(f"Could not create todo (duplicate id?): {exc}") from exc
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while adding todo: {exc}") from exc
    assert row is not None
    return _row_to_dict(row)


def list_todos(
    status: StatusFilter = "all",
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    status = (status or "all").strip().lower()  # type: ignore[assignment]
    if status not in {"pending", "completed", "all"}:
        raise TodoError("status must be 'pending', 'completed', or 'all'")
    try:
        with get_connection(db_path) as conn:
            if status == "all":
                rows = conn.execute(
                    "SELECT * FROM todos ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM todos WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while listing todos: {exc}") from exc
    return [_row_to_dict(r) for r in rows]


def get_todo(todo_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    todo_id = (todo_id or "").strip()
    if not todo_id:
        raise TodoError("Todo id is required")
    try:
        with get_connection(db_path) as conn:
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while fetching todo: {exc}") from exc
    if row is None:
        raise TodoError(f"Todo not found: {todo_id}")
    return _row_to_dict(row)


def complete_todo(todo_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    todo_id = (todo_id or "").strip()
    if not todo_id:
        raise TodoError("Todo id is required")
    ts = _now()
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                UPDATE todos
                SET status = 'completed', updated_at = ?
                WHERE id = ?
                """,
                (ts, todo_id),
            )
            if cur.rowcount == 0:
                raise TodoError(f"Todo not found: {todo_id}")
            conn.commit()
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
    except TodoError:
        raise
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while completing todo: {exc}") from exc
    assert row is not None
    return _row_to_dict(row)


def delete_todo(todo_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    todo_id = (todo_id or "").strip()
    if not todo_id:
        raise TodoError("Todo id is required")
    try:
        with get_connection(db_path) as conn:
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
            if row is None:
                raise TodoError(f"Todo not found: {todo_id}")
            deleted = _row_to_dict(row)
            conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
            conn.commit()
            return {"deleted": True, "todo": deleted}
    except TodoError:
        raise
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while deleting todo: {exc}") from exc


def update_todo(
    todo_id: str,
    title: str | None = None,
    description: str | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    todo_id = (todo_id or "").strip()
    if not todo_id:
        raise TodoError("Todo id is required")
    if title is None and description is None:
        raise TodoError("Provide title and/or description to update")

    fields: list[str] = []
    values: list[Any] = []
    if title is not None:
        title = title.strip()
        if not title:
            raise TodoError("Title cannot be empty")
        fields.append("title = ?")
        values.append(title)
    if description is not None:
        fields.append("description = ?")
        values.append(description.strip())
    fields.append("updated_at = ?")
    values.append(_now())
    values.append(todo_id)

    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                f"UPDATE todos SET {', '.join(fields)} WHERE id = ?",
                values,
            )
            if cur.rowcount == 0:
                raise TodoError(f"Todo not found: {todo_id}")
            conn.commit()
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
    except TodoError:
        raise
    except sqlite3.Error as exc:
        raise TodoError(f"Database error while updating todo: {exc}") from exc
    assert row is not None
    return _row_to_dict(row)


def to_json(data: Any) -> str:
    return json.dumps(data, indent=2)


def format_error(exc: Exception) -> str:
    return f"Error: {exc}"


def db_location() -> str:
    return str(DB_PATH)
