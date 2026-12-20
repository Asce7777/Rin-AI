"""Per-user relationship dynamics for Rin.

Tracks the quality and character of Rin's relationship with each user,
influencing how she speaks to them. Someone she's bantered with a lot
gets more teasing; someone she's helped with serious topics gets more warmth.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from runtime.conversation_manager import EmotionalTone


@dataclass
class UserRelationship:
    user_id: str
    familiarity: float = 0.0      # 0-1, how well Rin knows this person
    banter_level: float = 0.0     # 0-1, how playful/teasing the relationship is
    trust_level: float = 0.0      # 0-1, how personal/serious topics they share
    last_interaction: float = 0.0
    total_interactions: int = 0
    dominant_tone: str = "neutral"

    def update_from_interaction(self, tone: EmotionalTone) -> None:
        """Update relationship scores based on interaction tone."""
        self.total_interactions += 1
        self.last_interaction = time.time()

        # Familiarity grows with every interaction (logarithmic slowdown)
        if self.familiarity < 1.0:
            growth = 0.02 / (1.0 + self.familiarity * 5)
            self.familiarity = min(1.0, self.familiarity + growth)

        # Banter grows with playful/excited interactions
        if tone in {EmotionalTone.PLAYFUL, EmotionalTone.EXCITED}:
            self.banter_level = min(1.0, self.banter_level + 0.03)
        elif tone in {EmotionalTone.SERIOUS, EmotionalTone.SAD, EmotionalTone.FRUSTRATED}:
            self.banter_level = max(0.0, self.banter_level - 0.01)

        # Trust grows with serious/sad/curious interactions (deeper topics)
        if tone in {EmotionalTone.SERIOUS, EmotionalTone.SAD, EmotionalTone.CURIOUS}:
            self.trust_level = min(1.0, self.trust_level + 0.02)

        # Most recent tone determines whether historical banter is appropriate now.
        self.dominant_tone = tone.name.lower()

    def get_relationship_instruction(self) -> str:
        """Return an LLM prompt modifier based on the relationship."""
        parts = []

        if self.familiarity < 0.15:
            parts.append("You don't know this person well yet. Be friendly but not overly familiar.")
        elif self.familiarity > 0.6:
            parts.append("You know this person well. Be casual; reference past interactions only when supplied in context.")

        serious_now = self.dominant_tone in {"serious", "sad", "frustrated"}
        if serious_now:
            parts.append("They may need care or practical help. Set teasing aside when they ask for a serious answer; an explicit invitation to dark humor or banter still matters.")
        elif self.banter_level > 0.5:
            parts.append("This person enjoys banter — feel free to tease and joke around more.")
        elif self.banter_level > 0.3:
            parts.append("You and this person have a moderately playful dynamic.")

        if self.trust_level > 0.5:
            parts.append("Use a warm, supportive tone; don't assume personal disclosures that aren't in context.")
        elif self.trust_level > 0.3:
            parts.append("You have a developing trust with this person.")

        if not parts:
            return ""

        return "(RELATIONSHIP: " + " ".join(parts) + ")"

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "familiarity": round(self.familiarity, 4),
            "banter_level": round(self.banter_level, 4),
            "trust_level": round(self.trust_level, 4),
            "last_interaction": self.last_interaction,
            "total_interactions": self.total_interactions,
            "dominant_tone": self.dominant_tone,
        }


# ---------------------------------------------------------------------------
# Persistence helpers (SQLite)
# ---------------------------------------------------------------------------

def load_relationship(db_conn, user_id: str) -> UserRelationship:
    """Load a user's relationship from SQLite. Returns default if not found."""
    try:
        row = db_conn.execute(
            "SELECT * FROM relationships WHERE user_id=?", (user_id,)
        ).fetchone()
        if row:
            return UserRelationship(
                user_id=user_id,
                familiarity=float(row["familiarity"]),
                banter_level=float(row["banter_level"]),
                trust_level=float(row["trust_level"]),
                last_interaction=float(row["last_interaction"]),
                total_interactions=int(row["total_interactions"]),
                dominant_tone=str(row["dominant_tone"]),
            )
    except Exception:
        pass
    return UserRelationship(user_id=user_id, last_interaction=time.time())


def save_relationship(db_conn, rel: UserRelationship) -> None:
    """Save a user's relationship to SQLite."""
    try:
        db_conn.execute(
            """INSERT OR REPLACE INTO relationships
               (user_id, familiarity, banter_level, trust_level,
                last_interaction, total_interactions, dominant_tone)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (rel.user_id, rel.familiarity, rel.banter_level, rel.trust_level,
             rel.last_interaction, rel.total_interactions, rel.dominant_tone),
        )
        db_conn.commit()
    except Exception:
        pass
