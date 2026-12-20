"""Dynamic mood system for Rin.

Rin has her own persistent mood (valence + energy) that drifts over time and
is influenced by the quality of interactions. This makes her feel like she has
an internal emotional state independent of just mirroring the user.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from runtime.conversation_manager import EmotionalTone


# How fast mood decays toward neutral per minute of idle time
_DECAY_RATE_PER_MIN = 0.02
_NEUTRAL_VALENCE = 0.0
_NEUTRAL_ENERGY = 0.5

# Human-readable causes for notable mood shifts, keyed by interaction tone.
_TONE_REASONS = {
    EmotionalTone.EXCITED:    "the conversation got really fun",
    EmotionalTone.PLAYFUL:    "we've been joking around",
    EmotionalTone.SAD:        "the conversation turned a bit heavy",
    EmotionalTone.FRUSTRATED: "things got kind of frustrating",
}


@dataclass
class MoodState:
    valence: float = 0.0      # -1.0 (bad mood) to 1.0 (great mood)
    energy: float = 0.5       # 0.0 (sluggish/bored) to 1.0 (hyper/excited)
    last_updated: float = 0.0
    interaction_count: int = 0
    # Why the mood last shifted noticeably ("we've been joking around").
    # Lets prompts ground the mood instead of it being an unexplained dial.
    last_reason: str = ""

    def decay(self) -> None:
        """Drift toward neutral based on elapsed idle time."""
        now = time.time()
        if self.last_updated <= 0:
            self.last_updated = now
            return
        elapsed_min = (now - self.last_updated) / 60.0
        if elapsed_min <= 0:
            return
        decay = _DECAY_RATE_PER_MIN * elapsed_min
        if self.valence > _NEUTRAL_VALENCE:
            self.valence = max(_NEUTRAL_VALENCE, self.valence - decay)
        elif self.valence < _NEUTRAL_VALENCE:
            self.valence = min(_NEUTRAL_VALENCE, self.valence + decay)
        if self.energy > _NEUTRAL_ENERGY:
            self.energy = max(_NEUTRAL_ENERGY, self.energy - decay)
        elif self.energy < _NEUTRAL_ENERGY:
            self.energy = min(_NEUTRAL_ENERGY, self.energy + decay)
        self.last_updated = now
        if self.valence == _NEUTRAL_VALENCE and self.energy == _NEUTRAL_ENERGY:
            self.last_reason = ""

    def update_from_interaction(self, tone: EmotionalTone, *, was_fun: bool = False) -> None:
        """Shift mood based on the emotional tone of an interaction."""
        self.decay()
        self.interaction_count += 1
        self.last_updated = time.time()

        _TONE_SHIFTS = {
            EmotionalTone.EXCITED:    (+0.15, +0.20),
            EmotionalTone.PLAYFUL:    (+0.10, +0.10),
            EmotionalTone.CURIOUS:    (+0.05, +0.05),
            EmotionalTone.NEUTRAL:    (+0.02, +0.00),
            EmotionalTone.SERIOUS:    (-0.02, -0.05),
            EmotionalTone.SAD:        (-0.10, -0.10),
            EmotionalTone.FRUSTRATED: (-0.08, -0.05),
        }
        dv, de = _TONE_SHIFTS.get(tone, (0.0, 0.0))
        if was_fun:
            dv += 0.05
            de += 0.05
        self.valence = max(-1.0, min(1.0, self.valence + dv))
        self.energy = max(0.0, min(1.0, self.energy + de))

        # Only meaningful shifts overwrite the reason — a NEUTRAL turn
        # shouldn't erase "we've been joking around".
        if abs(dv) >= 0.08:
            self.last_reason = _TONE_REASONS.get(tone, "")

    def get_mood_label(self) -> str:
        """Human-readable mood label."""
        if self.energy < 0.25:
            if self.valence < -0.3:
                return "tired and grumpy"
            if self.valence > 0.3:
                return "calm and content"
            return "bored"
        if self.energy > 0.75:
            if self.valence > 0.3:
                return "hyped and cheerful"
            if self.valence < -0.3:
                return "agitated"
            return "energetic"
        if self.valence > 0.3:
            return "cheerful"
        if self.valence < -0.3:
            return "a bit down"
        return "neutral"

    def get_mood_instruction(self) -> str:
        """Return an LLM prompt hint for the current mood."""
        self.decay()
        label = self.get_mood_label()
        if label == "neutral":
            return ""
        because = f", because {self.last_reason}" if self.last_reason else ""
        return (
            f"(Rin's current mood: {label}{because}. "
            "Let this subtly influence your tone — don't announce it. "
            "The user's current needs take priority; never aim irritation at them.)"
        )

    def to_dict(self) -> dict:
        return {
            "valence": round(self.valence, 4),
            "energy": round(self.energy, 4),
            "last_updated": self.last_updated,
            "interaction_count": self.interaction_count,
            "last_reason": self.last_reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MoodState":
        return cls(
            valence=float(d.get("valence", 0.0)),
            energy=float(d.get("energy", 0.5)),
            last_updated=float(d.get("last_updated", 0.0)),
            interaction_count=int(d.get("interaction_count", 0)),
            last_reason=str(d.get("last_reason", "")),
        )


# ---------------------------------------------------------------------------
# Persistence helpers (SQLite)
# ---------------------------------------------------------------------------

def _ensure_reason_column(db_conn) -> None:
    """Add the ``reason`` column to pre-existing mood_state tables."""
    try:
        db_conn.execute("ALTER TABLE mood_state ADD COLUMN reason TEXT DEFAULT ''")
        db_conn.commit()
    except Exception:
        pass  # column already exists


def load_mood(db_conn) -> MoodState:
    """Load mood from SQLite. Returns default if not found."""
    try:
        _ensure_reason_column(db_conn)
        row = db_conn.execute("SELECT * FROM mood_state WHERE id='__rin__'").fetchone()
        if row:
            try:
                reason = str(row["reason"] or "")
            except Exception:
                reason = ""
            return MoodState(
                valence=float(row["valence"]),
                energy=float(row["energy"]),
                last_updated=float(row["last_updated"]),
                interaction_count=int(row["interaction_count"]),
                last_reason=reason,
            )
    except Exception as e:
        print(f"[MOOD] load failed (using default mood): {e}")
    return MoodState(last_updated=time.time())


def save_mood(db_conn, mood: MoodState) -> None:
    """Save mood to SQLite."""
    try:
        _ensure_reason_column(db_conn)
        db_conn.execute(
            """INSERT OR REPLACE INTO mood_state (id, valence, energy, last_updated, interaction_count, reason)
               VALUES ('__rin__', ?, ?, ?, ?, ?)""",
            (mood.valence, mood.energy, mood.last_updated, mood.interaction_count, mood.last_reason),
        )
        db_conn.commit()
    except Exception as e:
        print(f"[MOOD] save failed: {e}")
