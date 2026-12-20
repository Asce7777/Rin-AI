# training/feedback.py
"""
User feedback collection for Rin's training pipeline.

Provides:
  - Feedback recording (!good / !bad commands, reaction-based)
  - Preference pair generation (!regen for DPO training data)
  - Persistent feedback storage in training_data/feedback.jsonl

Designed to be wired into discord_bot.py as Discord commands and
reaction listeners.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.data_collector import TRAINING_DATA_DIR


def _feedback_enabled() -> bool:
    """Check the global kill-switch at call time so env changes / tests can flip it."""
    try:
        from config import TRAINING_FEEDBACK_ENABLED
        return bool(TRAINING_FEEDBACK_ENABLED)
    except Exception:
        return True


_lock = threading.RLock()


def _feedback_path() -> Path:
    p = Path(TRAINING_DATA_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p / "feedback.jsonl"


def _dpo_path() -> Path:
    p = Path(TRAINING_DATA_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p / "dpo_pairs.jsonl"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class FeedbackEntry:
    """A single feedback rating on a response."""
    feedback_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    user_id: str = ""
    conversation_id: str = ""
    trace_id: str = ""
    user_text: str = ""
    assistant_text: str = ""
    system_prompt: str = ""
    rating: int = 0  # -1 = bad, 0 = neutral, 1 = good
    source: str = ""  # "command", "reaction", "regen"
    brain_source: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "user_id": self.user_id,
            "conversation_id": self.conversation_id,
            "trace_id": self.trace_id,
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
            "system_prompt": self.system_prompt,
            "rating": self.rating,
            "source": self.source,
            "brain_source": self.brain_source,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class DPOPair:
    """A preference pair for DPO training: chosen (good) vs rejected (bad)."""
    pair_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    user_id: str = ""
    system_prompt: str = ""
    user_text: str = ""
    chosen: str = ""      # the response the user preferred
    rejected: str = ""    # the response the user did NOT prefer
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "user_id": self.user_id,
            "system_prompt": self.system_prompt,
            "user_text": self.user_text,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Feedback manager
# ---------------------------------------------------------------------------
class FeedbackManager:
    """
    Tracks recent responses and stores user feedback.

    Maintains a per-user ring buffer of recent (user_text, assistant_text,
    system_prompt, trace_id) tuples so !good/!bad can retroactively rate
    the last response.
    """

    def __init__(self, max_history: int = 20):
        self._max_history = max(1, int(max_history))
        # user_id -> list of recent turn dicts
        self._recent_turns: Dict[str, List[Dict[str, Any]]] = {}
        # message_id (discord) -> turn dict (for reaction-based feedback)
        self._message_map: Dict[int, Dict[str, Any]] = {}

    def record_turn(
        self,
        user_id: str,
        user_text: str,
        assistant_text: str,
        *,
        system_prompt: str = "",
        trace_id: str = "",
        brain_source: str = "",
        conversation_id: str = "",
        discord_message_id: Optional[int] = None,
    ) -> None:
        """Record a turn for later feedback rating."""
        if not _feedback_enabled():
            return
        with _lock:
            turn = {
                "user_id": user_id,
                "user_text": user_text,
                "assistant_text": assistant_text,
                "system_prompt": system_prompt,
                "trace_id": trace_id,
                "brain_source": brain_source,
                "conversation_id": conversation_id,
                "timestamp": time.time(),
            }
            history = self._recent_turns.setdefault(user_id, [])
            history.append(turn)
            if len(history) > self._max_history:
                history.pop(0)
            if discord_message_id is not None:
                self._message_map[discord_message_id] = turn
                # Keep message map bounded
                if len(self._message_map) > self._max_history * 5:
                    oldest_keys = sorted(self._message_map.keys())[:self._max_history]
                    for k in oldest_keys:
                        self._message_map.pop(k, None)

    def rate_last(self, user_id: str, rating: int, source: str = "command") -> Optional[FeedbackEntry]:
        """Rate the most recent response for a user. Returns the feedback entry or None."""
        with _lock:
            history = self._recent_turns.get(user_id, [])
            if not history:
                return None
            turn = history[-1]
            return self._create_and_save_feedback(turn, rating, source)

    def rate_message(self, message_id: int, rating: int, user_id: str = "") -> Optional[FeedbackEntry]:
        """Rate a specific Discord message by ID (for reaction-based feedback)."""
        with _lock:
            turn = self._message_map.get(message_id)
            if not turn:
                return None
            return self._create_and_save_feedback(turn, rating, "reaction")

    def get_last_turn(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get the last turn for a user (for !regen)."""
        with _lock:
            history = self._recent_turns.get(user_id, [])
            return dict(history[-1]) if history else None

    def forget_user(self, user_id: str) -> None:
        """Discard cached feedback targets when a user switches to private turns."""
        with _lock:
            self._recent_turns.pop(user_id, None)
            self._message_map = {
                mid: turn for mid, turn in self._message_map.items()
                if turn.get("user_id") != user_id
            }

    def save_dpo_pair(
        self,
        user_id: str,
        system_prompt: str,
        user_text: str,
        chosen: str,
        rejected: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DPOPair:
        """Save a DPO preference pair (for !regen)."""
        pair = DPOPair(
            user_id=user_id,
            system_prompt=system_prompt,
            user_text=user_text,
            chosen=chosen,
            rejected=rejected,
            metadata=metadata or {},
        )
        if not _feedback_enabled():
            return pair
        try:
            with _lock, _dpo_path().open("a", encoding="utf-8") as f:
                f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[FEEDBACK] Failed to write DPO pair: {e}")
        return pair

    def _create_and_save_feedback(
        self, turn: Dict[str, Any], rating: int, source: str
    ) -> FeedbackEntry:
        entry = FeedbackEntry(
            user_id=turn.get("user_id", ""),
            conversation_id=turn.get("conversation_id", ""),
            trace_id=turn.get("trace_id", ""),
            user_text=turn.get("user_text", ""),
            assistant_text=turn.get("assistant_text", ""),
            system_prompt=turn.get("system_prompt", ""),
            rating=max(-1, min(1, rating)),
            source=source,
            brain_source=turn.get("brain_source", ""),
        )
        if not _feedback_enabled():
            return entry
        try:
            with _feedback_path().open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[FEEDBACK] Failed to write feedback: {e}")
        return entry


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_manager: Optional[FeedbackManager] = None


def get_feedback_manager() -> FeedbackManager:
    global _manager
    with _lock:
        if _manager is None:
            _manager = FeedbackManager()
        return _manager
