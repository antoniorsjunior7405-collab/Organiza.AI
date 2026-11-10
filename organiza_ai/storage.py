"""SQLite persistence for confirmed tasks."""

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator, Sequence
from uuid import uuid4

from organiza_ai.ai_service import TaskDraft
from organiza_ai.config import PROJECT_ROOT

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "tasks.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _database(db_path: Path) -> Iterator[sqlite3.Connection]:
    connection = _connect(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the tasks table if it does not exist."""
    with _database(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '',
                due_date TEXT,
                priority TEXT NOT NULL
                    CHECK (priority IN ('low', 'medium', 'high')),
                completed INTEGER NOT NULL DEFAULT 0
                    CHECK (completed IN (0, 1)),
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_tasks(
    tasks: Sequence[TaskDraft], db_path: Path = DEFAULT_DB_PATH
) -> int:
    """Persist confirmed drafts and return the number of inserted tasks."""
    if not tasks:
        return 0

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [
        (task.title, task.details, task.due_date, task.priority, created_at)
        for task in tasks
    ]
    with _database(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO tasks (title, details, due_date, priority, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def list_tasks(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, object]]:
    """Return tasks ordered by completion, due date, and creation time."""
    with _database(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, title, details, due_date, priority, completed, created_at
            FROM tasks
            ORDER BY completed ASC, due_date IS NULL ASC, due_date ASC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def set_task_completed(
    task_id: int, completed: bool, db_path: Path = DEFAULT_DB_PATH
) -> None:
    """Set a task's completion state."""
    with _database(db_path) as connection:
        cursor = connection.execute(
            "UPDATE tasks SET completed = ? WHERE id = ?",
            (int(completed), task_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"A tarefa {task_id} não existe.")


def delete_task(task_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete one task by its database ID."""
    with _database(db_path) as connection:
        cursor = connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        if cursor.rowcount == 0:
            raise ValueError(f"A tarefa {task_id} não existe.")


def create_task(task: TaskDraft, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Create one task and return its database ID."""
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO tasks (title, details, due_date, priority, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (task.title, task.details, task.due_date, task.priority, created_at),
        )
        task_id = cursor.lastrowid
    if task_id is None:
        raise RuntimeError("O banco não retornou o ID da tarefa criada.")
    return task_id


def update_task(
    task_id: int, task: TaskDraft, db_path: Path = DEFAULT_DB_PATH
) -> None:
    """Replace editable fields of an existing task."""
    with _database(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE tasks
            SET title = ?, details = ?, due_date = ?, priority = ?
            WHERE id = ?
            """,
            (task.title, task.details, task.due_date, task.priority, task_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"A tarefa {task_id} não existe.")


def get_task(task_id: int, db_path: Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Return one task or raise ValueError if it does not exist."""
    with _database(db_path) as connection:
        row = connection.execute(
            """
            SELECT id, title, details, due_date, priority, completed, created_at
            FROM tasks
            WHERE id = ?
            """,
            (task_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"A tarefa {task_id} não existe.")
    return dict(row)


def create_conversation(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Create and return a persistent conversation ID."""
    conversation_id = str(uuid4())
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(db_path) as connection:
        connection.execute(
            """
            INSERT INTO conversations (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, "Nova conversa", now, now),
        )
    return conversation_id


def list_conversations(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, str]]:
    """Return recent conversations, newest first."""
    with _database(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def save_conversation_message(
    conversation_id: str,
    role: str,
    content: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Persist a user or assistant chat message."""
    if role not in {"user", "assistant"}:
        raise ValueError("O papel da mensagem deve ser user ou assistant.")
    if not content.strip():
        raise ValueError("A mensagem não pode estar vazia.")

    now = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO conversation_messages
                (conversation_id, role, content, created_at)
            SELECT id, ?, ?, ?
            FROM conversations
            WHERE id = ?
            """,
            (role, content, now, conversation_id),
        )
        if cursor.rowcount == 0:
            raise ValueError("A conversa não existe.")

        if role == "user":
            title = " ".join(content.split())[:48] or "Nova conversa"
            connection.execute(
                """
                UPDATE conversations
                SET title = CASE
                    WHEN title = 'Nova conversa' THEN ?
                    ELSE title
                END,
                updated_at = ?
                WHERE id = ?
                """,
                (title, now, conversation_id),
            )
        else:
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )


def load_conversation_messages(
    conversation_id: str, db_path: Path = DEFAULT_DB_PATH
) -> list[dict[str, str]]:
    """Load a conversation's visible chat history."""
    with _database(db_path) as connection:
        exists = connection.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        if exists is None:
            raise ValueError("A conversa não existe.")
        rows = connection.execute(
            """
            SELECT role, content
            FROM conversation_messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def get_latest_conversation_id(db_path: Path = DEFAULT_DB_PATH) -> str | None:
    """Return the most recently updated conversation ID, if any."""
    with _database(db_path) as connection:
        row = connection.execute(
            "SELECT id FROM conversations ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
    return str(row["id"]) if row else None


def delete_conversation(
    conversation_id: str, db_path: Path = DEFAULT_DB_PATH
) -> None:
    """Delete a conversation and its chat history, leaving tasks untouched."""
    with _database(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        if cursor.rowcount == 0:
            raise ValueError("A conversa não existe.")
