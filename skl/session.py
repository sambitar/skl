"""In-memory conversation sessions.

The host owns the session id; the runtime owns the messages. Persistence is a
host concern for now, and a session is intentionally independent of providers.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Session:
    """An ordered user/assistant conversation."""

    id: str
    max_messages: int = 20
    _messages: list = field(default_factory=list)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    store: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        with self._lock:
            self._trim()

    def history(self) -> list:
        """Return a copy of the recorded (role, content) pairs."""

        with self._lock:
            return list(self._messages)

    def append(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"bad session role: {role!r}")
        with self._lock:
            self._messages.append((role, str(content)))
            self._trim()
            if self.store is not None:
                self.store.save_session(self.id, self._messages)

    def clear(self) -> None:
        with self._lock:
            self._messages.clear()
            if self.store is not None:
                self.store.delete_session(self.id)

    def _trim(self) -> None:
        if self.max_messages <= 0:
            self._messages.clear()
            return
        overflow = len(self._messages) - self.max_messages
        if overflow > 0:
            del self._messages[:overflow]

    def __len__(self) -> int:
        with self._lock:
            return len(self._messages)
