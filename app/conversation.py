"""Bounded, in-memory conversation context for follow-up question resolution.

Conversation history is used only to understand what the user is referring to.
It is never passed to the generator as evidence. Every factual answer is still
retrieved and verified against the source documents.

Sessions are isolated by ``session_id`` and kept in memory only. A production
multi-instance deployment would need a shared session store; this module keeps
the single-instance behaviour explicit and bounded.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import threading

from app.indexing.bm25_index import tokenize_for_bm25
from app.query_understanding import LEAVE_TYPES, is_contextual_short_question
from app.retrieval.reranker import extract_focus_terms


# Topics specific enough that a short question does not need the previous subject.
_EXPLICIT_TOPIC_TERMS = frozenset(
    set(LEAVE_TYPES)
    | {
        "travel", "trip", "flight", "hotel", "accommodation", "per", "diem",
        "expense", "claim", "receipt", "reimbursement", "laptop", "device",
        "equipment", "gift", "hospitality", "overtime", "remote", "hybrid",
        "office", "pension", "salary", "budget", "training", "certification",
        "sick", "medical", "probation", "notice", "resign", "resignation",
    }
)

_CLARIFY_WITHOUT_CONTEXT = (
    "I need a little more context to answer that. Which policy or topic are you "
    "asking about?"
)
_CLARIFY_UNCLEAR_CONTEXT = (
    "I am not sure which earlier policy detail you are referring to. Please name "
    "the policy or topic so I can retrieve the right evidence."
)


@dataclass(frozen=True)
class ConversationTurn:
    """One completed user/assistant exchange."""

    original_question: str
    resolved_question: str
    answer: str
    answered: bool
    clarification: str = ""
    subject: str = ""
    created_at: str = ""


@dataclass(frozen=True)
class ConversationResolution:
    """The original question and the standalone question used for retrieval."""

    original_question: str
    resolved_question: str
    session_id: str | None
    used_context: bool = False
    needs_clarification: bool = False
    clarification: str = ""
    subject: str = ""


class ConversationSession:
    """Bounded history for a single session."""

    def __init__(self, max_turns: int) -> None:
        self.max_turns = max(1, max_turns)
        self.turns: deque[ConversationTurn] = deque(maxlen=self.max_turns)
        self.last_subject = ""

    def append(self, turn: ConversationTurn) -> None:
        self.turns.append(turn)
        if turn.subject:
            self.last_subject = turn.subject

    def clear(self) -> None:
        self.turns.clear()
        self.last_subject = ""


class ConversationStore:
    """Thread-safe, bounded, per-session conversation store."""

    def __init__(self, max_turns: int = 8, max_sessions: int = 500) -> None:
        self.max_turns = max(1, max_turns)
        self.max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, ConversationSession] = OrderedDict()
        self._lock = threading.RLock()

    def _get_or_create(self, session_id: str) -> ConversationSession:
        session = self._sessions.get(session_id)
        if session is None:
            session = ConversationSession(self.max_turns)
            self._sessions[session_id] = session
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return session

    def get_session(self, session_id: str) -> ConversationSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def history(self, session_id: str) -> tuple[ConversationTurn, ...]:
        with self._lock:
            session = self._sessions.get(session_id)
            return tuple(session.turns) if session else ()

    def clear(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.clear()

    def resolve(self, question: str, session_id: str | None) -> ConversationResolution:
        """Resolve a follow-up into a standalone retrieval question.

        If the reference cannot be resolved from prior turns, request clarification
        rather than guessing.
        """
        cleaned = " ".join(question.strip().split())
        if not session_id:
            return ConversationResolution(
                original_question=cleaned,
                resolved_question=cleaned,
                session_id=None,
            )

        with self._lock:
            session = self._sessions.get(session_id)
            previous_subject = session.last_subject if session else ""

        if not session or not session.turns:
            if _looks_like_unresolved_reference(cleaned):
                return ConversationResolution(
                    original_question=cleaned,
                    resolved_question=cleaned,
                    session_id=session_id,
                    needs_clarification=True,
                    clarification=_CLARIFY_WITHOUT_CONTEXT,
                )
            return ConversationResolution(
                original_question=cleaned,
                resolved_question=cleaned,
                session_id=session_id,
            )

        if not is_contextual_short_question(cleaned) or _has_explicit_topic(cleaned):
            return ConversationResolution(
                original_question=cleaned,
                resolved_question=cleaned,
                session_id=session_id,
                subject=previous_subject,
            )

        if not previous_subject:
            return ConversationResolution(
                original_question=cleaned,
                resolved_question=cleaned,
                session_id=session_id,
                needs_clarification=True,
                clarification=_CLARIFY_UNCLEAR_CONTEXT,
            )

        question_tokens = set(tokenize_for_bm25(cleaned))
        subject_tokens = set(tokenize_for_bm25(previous_subject))
        if subject_tokens and subject_tokens.issubset(question_tokens):
            resolved = cleaned
        else:
            resolved = f"{cleaned} {previous_subject}".strip()

        return ConversationResolution(
            original_question=cleaned,
            resolved_question=resolved,
            session_id=session_id,
            used_context=True,
            subject=previous_subject,
        )

    def record_turn(
        self,
        session_id: str | None,
        *,
        original_question: str,
        resolved_question: str,
        answer: str,
        answered: bool,
        clarification: str = "",
        subject: str = "",
    ) -> None:
        """Record a completed exchange. No-op for stateless requests."""
        if not session_id:
            return
        turn = ConversationTurn(
            original_question=original_question,
            resolved_question=resolved_question,
            answer=answer,
            answered=answered,
            clarification=clarification,
            subject=subject or _derive_subject(resolved_question),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._get_or_create(session_id).append(turn)


def _looks_like_unresolved_reference(question: str) -> bool:
    tokens = set(tokenize_for_bm25(question))
    return bool(tokens & {"it", "its", "that", "this", "those", "these", "they", "them", "same"}) and len(tokens) <= 8


def _has_explicit_topic(question: str) -> bool:
    tokens = set(tokenize_for_bm25(question))
    return bool(tokens & _EXPLICIT_TOPIC_TERMS)


def _derive_subject(resolved_question: str) -> str:
    return " ".join(extract_focus_terms(resolved_question)[:6])
