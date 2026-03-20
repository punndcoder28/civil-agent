"""Conversation history with SQLite persistence and token-budget compaction.

Design
------
- One SQLite database at .civil-agent/sessions.db shared across all sessions.
- Two tables: `sessions` (metadata) and `messages` (content + token count).
- SQLiteChatHistory implements LangChain's BaseChatMessageHistory so it can be
  dropped directly into any LangChain chain or memory wrapper.
- Compaction fires when the total token count for a session exceeds the
  configured threshold.  It uses the LLM to summarise the older messages and
  replaces the full history with [SystemMessage(summary), last HumanMessage].
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Sequence

import tiktoken
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
)

from civil_agent import config

_DB_PATH = config.STATE_DIR / "sessions.db"
_ENCODING = tiktoken.encoding_for_model("gpt-4o-mini")


# ---------------------------------------------------------------------------
# DB bootstrap
# ---------------------------------------------------------------------------

def _get_conn(db_path: Path = _DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db(db_path: Path = _DB_PATH) -> None:
    with _get_conn(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id   TEXT    PRIMARY KEY,
                project_id   TEXT    NOT NULL,
                created_at   REAL    NOT NULL,
                last_active  REAL    NOT NULL,
                is_compacted INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS messages (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id   TEXT    NOT NULL,
                role         TEXT    NOT NULL,
                content      TEXT    NOT NULL,
                token_count  INTEGER NOT NULL DEFAULT 0,
                created_at   REAL    NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, id);
        """)


_init_db()


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def count_tokens(text: str) -> int:
    """Count tokens in a string using the gpt-4o-mini tokeniser."""
    return len(_ENCODING.encode(text))


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

def get_or_create_session(project_id: str, session_id: str | None = None) -> str:
    """
    Return an existing session_id or create a new one.

    If session_id is provided and exists for the given project, it is returned
    as-is.  If it doesn't exist it is created.  If omitted, a new UUID session
    is always created.
    """
    if session_id is None:
        session_id = str(uuid.uuid4())

    now = time.time()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT session_id FROM sessions WHERE session_id = ? AND project_id = ?",
            (session_id, project_id),
        ).fetchone()

        if row is None:
            conn.execute(
                "INSERT INTO sessions (session_id, project_id, created_at, last_active) VALUES (?, ?, ?, ?)",
                (session_id, project_id, now, now),
            )

    return session_id


def list_sessions(project_id: str | None = None) -> list[dict]:
    """
    Return session metadata rows, optionally filtered by project.

    Each row contains: session_id, project_id, message_count, last_active,
    created_at, is_compacted.
    """
    with _get_conn() as conn:
        if project_id:
            rows = conn.execute(
                """SELECT s.session_id, s.project_id, s.created_at,
                          s.last_active, s.is_compacted,
                          COUNT(m.id) AS message_count
                   FROM sessions s
                   LEFT JOIN messages m ON m.session_id = s.session_id
                   WHERE s.project_id = ?
                   GROUP BY s.session_id
                   ORDER BY s.last_active DESC""",
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT s.session_id, s.project_id, s.created_at,
                          s.last_active, s.is_compacted,
                          COUNT(m.id) AS message_count
                   FROM sessions s
                   LEFT JOIN messages m ON m.session_id = s.session_id
                   GROUP BY s.session_id
                   ORDER BY s.last_active DESC""",
            ).fetchall()

    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# SQLiteChatHistory
# ---------------------------------------------------------------------------

class SQLiteChatHistory(BaseChatMessageHistory):
    """
    LangChain-compatible chat history backed by SQLite.

    Usage::

        history = SQLiteChatHistory(session_id="...", project_id="bridge-001")
        history.add_user_message("What is the beam spacing?")
        history.add_ai_message("The primary beam spacing is 2400 mm c/c.")
        print(history.messages)
    """

    def __init__(self, session_id: str, project_id: str) -> None:
        self.session_id = session_id
        self.project_id = project_id
        # Ensure the session row exists
        get_or_create_session(project_id, session_id)

    # ------------------------------------------------------------------
    # BaseChatMessageHistory interface
    # ------------------------------------------------------------------

    @property
    def messages(self) -> list[BaseMessage]:
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
                (self.session_id,),
            ).fetchall()

        result: list[BaseMessage] = []
        for row in rows:
            role, content = row["role"], row["content"]
            if role == "human":
                result.append(HumanMessage(content=content))
            elif role == "ai":
                result.append(AIMessage(content=content))
            elif role == "system":
                result.append(SystemMessage(content=content))
        return result

    def add_message(self, message: BaseMessage) -> None:
        role_map = {
            HumanMessage: "human",
            AIMessage: "ai",
            SystemMessage: "system",
        }
        role = role_map.get(type(message), "system")
        tokens = count_tokens(message.content)
        now = time.time()

        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, token_count, created_at) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, role, message.content, tokens, now),
            )
            conn.execute(
                "UPDATE sessions SET last_active = ? WHERE session_id = ?",
                (now, self.session_id),
            )

    def clear(self) -> None:
        with _get_conn() as conn:
            conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (self.session_id,),
            )

    # ------------------------------------------------------------------
    # Token helpers
    # ------------------------------------------------------------------

    def total_tokens(self) -> int:
        """Sum of token counts across all messages in this session."""
        with _get_conn() as conn:
            result = conn.execute(
                "SELECT COALESCE(SUM(token_count), 0) FROM messages WHERE session_id = ?",
                (self.session_id,),
            ).fetchone()
        return result[0]

    def should_compact(self) -> bool:
        """True when the session's total token count exceeds the configured threshold."""
        return self.total_tokens() > config.COMPACTION_THRESHOLD_TOKENS

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------

    def compact(self, llm) -> bool:
        """
        Summarise older messages and replace history with the summary +
        the last HumanMessage.

        The LLM is used to generate the summary.  This keeps the context
        window manageable while preserving the most recent user intent.

        Returns True if compaction was performed, False if skipped (e.g.
        not enough messages to warrant it).
        """
        msgs = self.messages

        # Need at least one exchange before compacting
        human_indices = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]
        if len(human_indices) < 2:
            return False

        last_human_idx = human_indices[-1]
        last_human_msg = msgs[last_human_idx]
        messages_to_summarise = msgs[:last_human_idx]

        if not messages_to_summarise:
            return False

        # Build the conversation transcript for the LLM to summarise
        transcript = "\n".join(
            f"{m.type.upper()}: {m.content}" for m in messages_to_summarise
        )
        summary_prompt = (
            "You are summarising a technical conversation between a civil engineer "
            "and an AI assistant. Produce a concise summary that preserves all key "
            "technical details, document references, project specifics, and decisions "
            "made so far. Do not include any preamble.\n\n"
            f"CONVERSATION:\n{transcript}"
        )

        response = llm.invoke(summary_prompt)
        summary_text = response.content

        # Replace the full history
        self.clear()
        self.add_message(SystemMessage(
            content=f"[Summary of previous conversation]\n{summary_text}"
        ))
        self.add_message(last_human_msg)

        # Mark session as compacted
        with _get_conn() as conn:
            conn.execute(
                "UPDATE sessions SET is_compacted = 1 WHERE session_id = ?",
                (self.session_id,),
            )

        return True
