"""Dynamic mood system for Rin.

Rin has her own persistent mood (valence + energy) that drifts over time and
is influenced by the quality of interactions. This makes her feel like she has
an internal emotional state independent of just mirroring the user.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from runtime.conversation_manager import EmotionalTone


# How fast mood decays toward neutral per minute of idle time
_DECAY_RATE_PER_MIN = 0.02
_NEUTRAL_VALENCE = 0.0
_NEUTRAL_ENERGY = 0.5


@dataclass
class MoodState:
    valence: float = 0.0      # -1.0 (bad mood) to 1.0 (great mood)
    energy: float = 0.5       # 0.0 (sluggish/bored) to 1.0 (hyper/excited)
    last_updated: float = 0.0
    interaction_count: int = 0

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
        label = self.get_mood_label()
        if label == "neutral":
            return ""
        return f"(Rin's current mood: {label}. Let this subtly influence your tone — don't announce it.)"

    def to_dict(self) -> dict:
        return {
            "valence": round(self.valence, 4),
            "energy": round(self.energy, 4),
            "last_updated": self.last_updated,
            "interaction_count": self.interaction_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MoodState":
        return cls(
            valence=float(d.get("valence", 0.0)),
            energy=float(d.get("energy", 0.5)),
            last_updated=float(d.get("last_updated", 0.0)),
            interaction_count=int(d.get("interaction_count", 0)),
        )


# ---------------------------------------------------------------------------
# Persistence helpers (SQLite)
# ---------------------------------------------------------------------------

def load_mood(db_conn) -> MoodState:
    """Load mood from SQLite. Returns default if not found."""
    try:
        row = db_conn.execute("SELECT * FROM mood_state WHERE id='__rin__'").fetchone()
        if row:
            return MoodState(
                valence=float(row["valence"]),
                energy=float(row["energy"]),
                last_updated=float(row["last_updated"]),
                interaction_count=int(row["interaction_count"]),
            )
    except Exception:
        pass
    return MoodState(last_updated=time.time())


def save_mood(db_conn, mood: MoodState) -> None:
    """Save mood to SQLite."""
    try:
        db_conn.execute(
            """INSERT OR REPLACE INTO mood_state (id, valence, energy, last_updated, interaction_count)
               VALUES ('__rin__', ?, ?, ?, ?)""",
            (mood.valence, mood.energy, mood.last_updated, mood.interaction_count),
        )
        db_conn.commit()
    except Exception:
        pass
