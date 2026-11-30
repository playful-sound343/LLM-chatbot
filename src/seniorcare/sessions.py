"""Short-lived, in-memory conversation history.

Health conversations are sensitive, so nothing is written to disk: sessions expire after a
period of inactivity and vanish on restart. The trade-off is that the API must run as a
single process (or sit behind sticky routing).
"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from .llm import Message


@dataclass
class Session:
    id: str
    history: list[Message] = field(default_factory=list)
    touched: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(
        self,
        ttl_s: int,
        max_sessions: int,
        max_turns: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_s
        self._max_sessions = max_sessions
        self._max_messages = max_turns * 2
        self._clock = clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def __len__(self) -> int:
        return len(self._sessions)

    def _expire(self) -> None:
        cutoff = self._clock() - self._ttl
        while self._sessions:
            oldest = next(iter(self._sessions.values()))
            if oldest.touched > cutoff:
                break
            del self._sessions[oldest.id]

    def get_or_create(self, session_id: str | None) -> Session:
        """Return the live session, or a new one with a server-generated id.

        Client-chosen ids are never adopted, so one user cannot plant or guess another's.
        """
        self._expire()
        session = self._sessions.get(session_id) if session_id else None
        if session is None:
            session = Session(secrets.token_urlsafe(24))
            self._sessions[session.id] = session
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        session.touched = self._clock()
        self._sessions.move_to_end(session.id)
        return session

    def record(self, session: Session, question: str, answer: str) -> None:
        session.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        del session.history[: max(0, len(session.history) - self._max_messages)]

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None
