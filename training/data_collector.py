# training/data_collector.py
"""
Enhanced training data collector for Rin.

Captures full multi-turn conversations in ChatML format, including
system prompts, all messages in order, brain source, emotional tone,
and response latency.  Writes to training_data/conversations/ as JSONL.

Each JSONL line is a complete conversation snapshot (not just one turn),
so the same conversation grows as turns are added within a session.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional


# ---------------------------------------------------------------------------
# Configuration (can be overridden via env)
# ---------------------------------------------------------------------------
TRAINING_DATA_DIR = os.environ.get(
    "RIN_TRAINING_DATA_DIR", "training_data"
)
CONVERSATIONS_SUBDIR = "conversations"
FEEDBACK_FILE = "feedback.jsonl"

_lock = threading.RLock()


def _conversations_dir() -> Path:
    p = Path(TRAINING_DATA_DIR) / CONVERSATIONS_SUBDIR
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class TrainingMessage:
    """A single message in a training conversation."""
    role: Literal["system", "user", "assistant"]
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass
class TrainingConversation:
    """A full multi-turn conversation for training."""
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    user_id: str = "unknown"
    session_id: str = ""
    messages: List[TrainingMessage] = field(default_factory=list)
    system_prompt: str = ""
    brain_source: str = ""
    created_at: float = field(default_factory=time.time)
    feedback_rating: Optional[int] = None  # -1 = bad, 0 = neutral, 1 = good
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "system_prompt": self.system_prompt,
            "brain_source": self.brain_source,
            "created_at": self.created_at,
            "feedback_rating": self.feedback_rating,
            "messages": [m.to_dict() for m in self.messages],
            "metadata": self.metadata,
        }

    def to_chatml(self) -> str:
        """Export as ChatML formatted string."""
        parts: List[str] = []
        if self.system_prompt:
            parts.append(f"<|im_start|>system\n{self.system_prompt}<|im_end|>")
        for msg in self.messages:
            if msg.role == "system":
                continue
            parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Collector (singleton-ish, one per bot session)
# ---------------------------------------------------------------------------
class TrainingDataCollector:
    """
    Collects conversation data during a Rin session for later fine-tuning.

    Usage:
        collector = TrainingDataCollector(session_id="...")
        conv = collector.start_conversation(user_id="nathan", system_prompt="...")
        collector.add_user_message(conv.conversation_id, "hello")
        collector.add_assistant_message(conv.conversation_id, "hey!", brain_source="local")
        collector.save_conversation(conv.conversation_id)
    """

    def __init__(self, session_id: str = ""):
        self._session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._conversations: Dict[str, TrainingConversation] = {}
        self._active_conversation: Dict[str, str] = {}  # user_id -> conversation_id

    @property
    def session_id(self) -> str:
        return self._session_id

    def start_conversation(
        self,
        user_id: str,
        system_prompt: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TrainingConversation:
        """Start a new conversation for a user (or reuse active one)."""
        with _lock:
            # If there's already an active conversation for this user, return it
            existing_id = self._active_conversation.get(user_id)
            if existing_id and existing_id in self._conversations:
                conv = self._conversations[existing_id]
                # Update system prompt if provided (it may change between turns)
                if system_prompt:
                    conv.system_prompt = system_prompt
                return conv

            conv = TrainingConversation(
                user_id=user_id,
                session_id=self._session_id,
                system_prompt=system_prompt,
                metadata=metadata or {},
            )
            self._conversations[conv.conversation_id] = conv
            self._active_conversation[user_id] = conv.conversation_id
            return conv

    def add_user_message(
        self,
        conversation_id: str,
        content: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with _lock:
            conv = self._conversations.get(conversation_id)
            if not conv:
                return
            conv.messages.append(TrainingMessage(
                role="user",
                content=content,
                metadata=metadata or {},
            ))

    def add_assistant_message(
        self,
        conversation_id: str,
        content: str,
        *,
        brain_source: str = "",
        latency_s: float = 0.0,
        emotional_tone: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with _lock:
            conv = self._conversations.get(conversation_id)
            if not conv:
                return
            meta = metadata or {}
            if brain_source:
                meta["brain_source"] = brain_source
                conv.brain_source = brain_source
            if latency_s > 0:
                meta["latency_s"] = round(latency_s, 3)
            if emotional_tone:
                meta["emotional_tone"] = emotional_tone
            conv.messages.append(TrainingMessage(
                role="assistant",
                content=content,
                metadata=meta,
            ))

    def set_feedback(self, conversation_id: str, rating: int) -> None:
        """Set feedback on a conversation: -1=bad, 0=neutral, 1=good."""
        with _lock:
            conv = self._conversations.get(conversation_id)
            if conv:
                conv.feedback_rating = max(-1, min(1, rating))

    def set_feedback_for_user(self, user_id: str, rating: int) -> None:
        """Rate the active conversation for a user."""
        with _lock:
            cid = self._active_conversation.get(user_id)
            if cid:
                self.set_feedback(cid, rating)

    def save_conversation(self, conversation_id: str) -> Optional[Path]:
        """Save a conversation to disk as JSONL."""
        with _lock:
            conv = self._conversations.get(conversation_id)
            if not conv or not conv.messages:
                return None
            return self._write_conversation(conv)

    def save_all(self) -> List[Path]:
        """Save all active conversations."""
        with _lock:
            paths = []
            for conv in self._conversations.values():
                if conv.messages:
                    p = self._write_conversation(conv)
                    if p:
                        paths.append(p)
            return paths

    def end_conversation(self, user_id: str) -> Optional[Path]:
        """End and save the active conversation for a user, start fresh next time."""
        with _lock:
            cid = self._active_conversation.pop(user_id, None)
            if cid:
                conv = self._conversations.get(cid)
                if conv and conv.messages:
                    return self._write_conversation(conv)
            return None

    def get_active_conversation_id(self, user_id: str) -> Optional[str]:
        with _lock:
            return self._active_conversation.get(user_id)

    def get_last_assistant_message(self, user_id: str) -> Optional[str]:
        """Get the last assistant message for a user's active conversation."""
        with _lock:
            cid = self._active_conversation.get(user_id)
            if not cid:
                return None
            conv = self._conversations.get(cid)
            if not conv:
                return None
            for msg in reversed(conv.messages):
                if msg.role == "assistant":
                    return msg.content
            return None

    def _write_conversation(self, conv: TrainingConversation) -> Optional[Path]:
        """Append conversation to the session's JSONL file."""
        try:
            out_dir = _conversations_dir()
            path = out_dir / f"session_{self._session_id}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(conv.to_dict(), ensure_ascii=False) + "\n")
            return path
        except Exception as e:
            print(f"[TRAINING] Failed to write conversation: {e}")
            return None


# ---------------------------------------------------------------------------
# Module-level singleton for easy import
# ---------------------------------------------------------------------------
_collector: Optional[TrainingDataCollector] = None
_collector_lock = threading.Lock()


def get_collector(session_id: str = "") -> TrainingDataCollector:
    """Get or create the global training data collector."""
    global _collector
    if _collector is not None:
        return _collector
    with _collector_lock:
        if _collector is None:
            _collector = TrainingDataCollector(session_id=session_id)
        return _collector


def reset_collector(session_id: str = "") -> TrainingDataCollector:
    """Reset the global collector (e.g., on new session)."""
    global _collector
    with _collector_lock:
        _collector = TrainingDataCollector(session_id=session_id)
        return _collector
