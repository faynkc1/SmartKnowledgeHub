"""Session manager for multi-turn conversations (v1.5).

In-memory session store with TTL-based expiry. Sessions are single-use —
once expired or ended they are discarded. No persistent storage.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from src.core.settings import ConversationSettings
from src.libs.llm.base_llm import ChatMessage
from src.observability.logger import get_logger

_log = get_logger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""
    user_query: str
    rewritten_query: str
    assistant_answer: str
    timestamp: float = field(default_factory=time.time)


class Session:
    """A multi-turn conversation session identified by session_id."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.turns: list[ConversationTurn] = []
        self.created_at = time.time()
        self.last_active_at = time.time()

    def is_expired(self, timeout_minutes: int) -> bool:
        elapsed = (time.time() - self.last_active_at) / 60.0
        return elapsed > timeout_minutes

    def add_turn(self, user_query: str, rewritten_query: str, assistant_answer: str) -> None:
        self.turns.append(ConversationTurn(
            user_query=user_query,
            rewritten_query=rewritten_query,
            assistant_answer=assistant_answer,
        ))
        self.last_active_at = time.time()

    def get_turn_count(self) -> int:
        return len(self.turns)

    def get_history_text(self, max_turns: int = 10) -> str:
        """Format recent turns as text for the query rewriting prompt."""
        recent = self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns
        lines = []
        for turn in recent:
            lines.append(f"用户：{turn.user_query}")
            lines.append(f"助手：{turn.assistant_answer}")
        return "\n".join(lines)

    def get_history_messages(self, max_turns: int = 10) -> list[ChatMessage]:
        """Return recent turns as ChatMessage list for the LLM context."""
        recent = self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns
        messages = []
        for turn in recent:
            messages.append(ChatMessage(role="user", content=turn.user_query))
            messages.append(ChatMessage(role="assistant", content=turn.assistant_answer))
        return messages


class ConversationManager:
    """Thread-safe in-memory session store with TTL expiry.

    A background daemon thread periodically cleans up expired sessions.
    """

    def __init__(self, settings: ConversationSettings):
        self._settings = settings
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self._active = True
        self._cleaner_thread: threading.Thread | None = None

    # -- Public API -------------------------------------------------------

    def get_or_create_session(self, session_id: str) -> Session:
        """Return existing session if valid, otherwise create a new one."""
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None and not existing.is_expired(self._settings.session_timeout_minutes):
                existing.last_active_at = time.time()
                return existing
            if existing is not None:
                _log.info("Session %s expired, creating new session", session_id[:8])
                del self._sessions[session_id]
            new_session = Session(session_id)
            self._sessions[session_id] = new_session
            return new_session

    def add_turn(self, session_id: str, user_query: str,
                 rewritten_query: str, assistant_answer: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session.add_turn(user_query, rewritten_query, assistant_answer)

    def end_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def get_session(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def cleanup_expired(self) -> int:
        timeout = self._settings.session_timeout_minutes
        with self._lock:
            expired_ids = [
                sid for sid, s in self._sessions.items()
                if s.is_expired(timeout)
            ]
            for sid in expired_ids:
                del self._sessions[sid]
        if expired_ids:
            _log.info("Cleaned up %d expired sessions", len(expired_ids))
        return len(expired_ids)

    # -- Background cleanup -----------------------------------------------

    def start_background_cleanup(self, interval_seconds: int = 60) -> None:
        if self._cleaner_thread is not None and self._cleaner_thread.is_alive():
            return
        self._active = True
        self._cleaner_thread = threading.Thread(
            target=self._cleanup_loop,
            args=(interval_seconds,),
            daemon=True,
            name="session-cleaner",
        )
        self._cleaner_thread.start()
        _log.info("Background session cleanup started (interval=%ds)", interval_seconds)

    def stop_background_cleanup(self) -> None:
        self._active = False
        if self._cleaner_thread is not None:
            self._cleaner_thread.join(timeout=5)

    def _cleanup_loop(self, interval_seconds: int) -> None:
        while self._active:
            time.sleep(interval_seconds)
            if self._active:
                self.cleanup_expired()


def generate_session_id() -> str:
    return uuid.uuid4().hex[:12]
