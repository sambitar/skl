"""Persistence seams for sessions, jobs, and run traces.

The default is in-memory. ``SqliteStore`` uses only the standard library and
survives process restarts; it is suitable for one host process at a time. Job
execution is still per-process, so SQLite persists records but does not turn the
server into a distributed queue.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
from typing import Any, Protocol, Sequence

MAX_MEMORY_TRACES = 1000


class Store(Protocol):
    """What a runtime and server need from a store."""

    def load_session(self, session_id: str) -> list[tuple[str, str]] | None:
        ...

    def save_session(
        self, session_id: str, messages: Sequence[tuple[str, str]]
    ) -> None:
        ...

    def delete_session(self, session_id: str) -> None:
        ...

    def save_job(self, job: dict) -> None:
        ...

    def load_job(self, job_id: str) -> dict | None:
        ...

    def save_trace(self, trace: dict) -> None:
        ...

    def list_traces(self, limit: int = 50) -> list[dict]:
        ...


class MemoryStore:
    """Thread-safe in-memory store. The default."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, list[tuple[str, str]]] = {}
        self._jobs: dict[str, dict] = {}
        self._traces: list[dict] = []

    def load_session(self, session_id: str):
        with self._lock:
            if session_id not in self._sessions:
                return None
            return list(self._sessions[session_id])

    def save_session(self, session_id, messages):
        with self._lock:
            self._sessions[session_id] = [
                (str(role), str(content)) for role, content in messages
            ]

    def delete_session(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)

    def save_job(self, job):
        with self._lock:
            self._jobs[job["id"]] = copy.deepcopy(job)

    def load_job(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    def save_trace(self, trace):
        with self._lock:
            self._traces.append(copy.deepcopy(trace))
            if len(self._traces) > MAX_MEMORY_TRACES:
                del self._traces[: len(self._traces) - MAX_MEMORY_TRACES]

    def list_traces(self, limit=50):
        with self._lock:
            return copy.deepcopy(list(reversed(self._traces))[:limit])


class SqliteStore:
    """SQLite-backed sessions, jobs, and traces."""

    def __init__(self, path: str):
        self.path = str(path)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        with self._lock, self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    messages TEXT NOT NULL,
                    updated REAL NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    session_id TEXT,
                    result TEXT,
                    error TEXT,
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    created REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

    def load_session(self, session_id):
        with self._lock:
            row = self._connection.execute(
                "SELECT messages FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return [tuple(item) for item in json.loads(row[0])]

    def save_session(self, session_id, messages):
        payload = json.dumps(
            [[str(role), str(content)] for role, content in messages],
            ensure_ascii=False,
        )
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO sessions(id, messages, updated) "
                "VALUES (?, ?, ?)",
                (session_id, payload, time.time()),
            )

    def delete_session(self, session_id):
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM sessions WHERE id = ?", (session_id,)
            )

    def save_job(self, job):
        now = time.time()
        payload = {
            "id": job["id"],
            "status": job["status"],
            "session_id": job.get("session_id"),
            "result": job.get("result"),
            "error": job.get("error"),
            "created": job.get("created", now),
            "updated": now,
        }
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO jobs"
                "(id, status, session_id, result, error, created, updated) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    payload["id"],
                    payload["status"],
                    payload["session_id"],
                    json.dumps(payload["result"], ensure_ascii=False),
                    json.dumps(payload["error"], ensure_ascii=False),
                    payload["created"],
                    payload["updated"],
                ),
            )

    def load_job(self, job_id):
        with self._lock:
            row = self._connection.execute(
                "SELECT id, status, session_id, result, error, created, updated "
                "FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "status": row[1],
            "session_id": row[2],
            "result": json.loads(row[3]) if row[3] is not None else None,
            "error": json.loads(row[4]) if row[4] is not None else None,
            "created": row[5],
            "updated": row[6],
        }

    def save_trace(self, trace):
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO traces(id, created, payload) "
                "VALUES (?, ?, ?)",
                (
                    trace.get("id") or _trace_id(),
                    trace.get("created") or time.time(),
                    json.dumps(trace, ensure_ascii=False),
                ),
            )

    def list_traces(self, limit=50):
        limit = max(0, min(int(limit), 10000))
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload FROM traces ORDER BY created DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def close(self):
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "SqliteStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def _trace_id() -> str:
    import uuid

    return uuid.uuid4().hex
