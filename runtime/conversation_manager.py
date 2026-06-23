# runtime/conversation_manager.py
"""
Conversation manager: floor control, silence policy, emotional awareness,
backchannel, and natural turn-taking.

Makes Rin feel more natural and conversational.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Literal, Optional, Set


class FloorState(Enum):
    """Who has the conversational floor."""
    USER_HAS_FLOOR = auto()
    RIN_HAS_FLOOR = auto()
    FREE = auto()


class EmotionalTone(Enum):
    """Detected emotional tone of the conversation."""
    NEUTRAL = auto()
    EXCITED = auto()
    FRUSTRATED = auto()
    PLAYFUL = auto()
    SERIOUS = auto()
    SAD = auto()
    CURIOUS = auto()


InterjectionType = Literal["none", "backchannel", "nudge", "continue_topic", "ask_clarify"]


# ---------------------------------------------------------------------------
# Emotional tone detection (lightweight heuristics)
# ---------------------------------------------------------------------------

_EXCITED_PATTERNS = [
    r"\b(omg|wow|amazing|awesome|insane|crazy|sick|fire|hype|let'?s?\s+go|no\s+way|holy)\b",
    r"!{2,}",
    r"\b(lol|lmao|haha|hahaha)\b",
]

_FRUSTRATED_PATTERNS = [
    r"\b(ugh|frustrated|annoying|stupid|broken|hate|sucks|wtf|damn|crap)\b",
    r"\b(doesn'?t\s+work|not\s+working|keeps?\s+(crashing|failing|breaking))\b",
    r"\b(i\s+give\s+up|forget\s+it|never\s+mind)\b",
]

_PLAYFUL_PATTERNS = [
    r"\b(lol|lmao|haha|bruh|bro|dude|yo|nah)\b",
    r"\b(bet|cap|no\s+cap|fr|deadass|lowkey|highkey)\b",
    r"\b(deez|ligma|sus|ratio)\b",
]

_SERIOUS_PATTERNS = [
    r"\b(serious|important|need\s+to|have\s+to|must|critical|urgent|deadline)\b",
    r"\b(help\s+me|i\s+need|please\s+help|stuck|confused)\b",
]

_SAD_PATTERNS = [
    r"\b(sad|depressed|lonely|miss|lost|grief|crying|cried|hurt)\b",
    r"\b(not\s+(ok|okay|fine|great|good)|feeling\s+down|bad\s+day)\b",
]

_CURIOUS_PATTERNS = [
    r"\b(how\s+does|what\s+is|why\s+does|explain|tell\s+me\s+about|curious|wondering|interested)\b",
    r"\?{1,}",
]


def detect_emotional_tone(text: str) -> EmotionalTone:
    """Lightweight heuristic to detect the emotional tone of user text."""
    s = (text or "").lower().strip()
    if not s:
        return EmotionalTone.NEUTRAL

    scores = {
        EmotionalTone.EXCITED: 0,
        EmotionalTone.FRUSTRATED: 0,
        EmotionalTone.PLAYFUL: 0,
        EmotionalTone.SERIOUS: 0,
        EmotionalTone.SAD: 0,
        EmotionalTone.CURIOUS: 0,
    }

    for pat in _EXCITED_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.EXCITED] += 1
    for pat in _FRUSTRATED_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.FRUSTRATED] += 1
    for pat in _PLAYFUL_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.PLAYFUL] += 1
    for pat in _SERIOUS_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.SERIOUS] += 1
    for pat in _SAD_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.SAD] += 1
    for pat in _CURIOUS_PATTERNS:
        if re.search(pat, s, re.IGNORECASE):
            scores[EmotionalTone.CURIOUS] += 1

    if max(scores.values()) == 0:
        return EmotionalTone.NEUTRAL

    return max(scores, key=lambda k: scores[k])


def tone_instruction(tone: EmotionalTone) -> str:
    """Generate a brief tone-matching instruction for the LLM."""
    instructions = {
        EmotionalTone.NEUTRAL: "",
        EmotionalTone.EXCITED: "(The user sounds excited — match their energy, be enthusiastic!)",
        EmotionalTone.FRUSTRATED: "(The user sounds frustrated — be helpful and empathetic, skip the jokes.)",
        EmotionalTone.PLAYFUL: "(The user is being playful — banter back, keep it fun and casual.)",
        EmotionalTone.SERIOUS: "(The user is being serious — be direct and focused, no unnecessary humor.)",
        EmotionalTone.SAD: "(The user seems down — be warm, gentle, and supportive.)",
        EmotionalTone.CURIOUS: "(The user is curious — be informative but keep it conversational.)",
    }
    return instructions.get(tone, "")


# ---------------------------------------------------------------------------
# Conversation context
# ---------------------------------------------------------------------------

@dataclass
class ConversationContext:
    """Per-user or per-session conversation state for natural turn-taking."""
    floor_state: FloorState = FloorState.FREE

    # Rin asked a question and is waiting for an answer
    pending_question: bool = False
    pending_question_at: float = 0.0
    pending_question_text: str = ""

    # Last utterances
    last_user_text: str = ""
    last_rin_text: str = ""

    # Timestamps
    last_user_speech_at: float = 0.0
    last_rin_speech_at: float = 0.0

    # Silence-initiated interjection cooldown
    last_silence_initiated_at: float = 0.0

    # User said "hold on" / "wait" / "let me think"
    user_asked_for_time: bool = False
    user_asked_for_time_at: float = 0.0

    # Emotional tracking
    current_tone: EmotionalTone = EmotionalTone.NEUTRAL
    tone_history: List[EmotionalTone] = field(default_factory=list)
    _max_tone_history: int = 10

    # Turn count for conversation phase awareness
    turn_count: int = 0

    def set_user_spoke(self, text: str) -> None:
        self.last_user_text = (text or "").strip()
        self.last_user_speech_at = time.time()
        self.floor_state = FloorState.USER_HAS_FLOOR
        self.pending_question = False
        self.turn_count += 1

        # Update emotional tone
        tone = detect_emotional_tone(text)
        self.current_tone = tone
        self.tone_history.append(tone)
        if len(self.tone_history) > self._max_tone_history:
            self.tone_history = self.tone_history[-self._max_tone_history:]

        # Detect "hold on" / thinking requests
        if self._is_thinking_request(text):
            self.user_asked_for_time = True
            self.user_asked_for_time_at = time.time()

    def set_rin_spoke(self, text: str, *, is_question: bool = False) -> None:
        self.last_rin_text = (text or "").strip()
        self.last_rin_speech_at = time.time()
        self.floor_state = FloorState.RIN_HAS_FLOOR
        self.pending_question = is_question
        if is_question:
            self.pending_question_at = time.time()
            self.pending_question_text = self.last_rin_text

    def set_rin_finished_speaking(self) -> None:
        if self.floor_state == FloorState.RIN_HAS_FLOOR:
            self.floor_state = FloorState.FREE

    def set_user_took_floor(self) -> None:
        """User interrupted (barge-in)."""
        self.floor_state = FloorState.USER_HAS_FLOOR
        self.last_user_speech_at = time.time()

    def set_free(self) -> None:
        self.floor_state = FloorState.FREE

    def mark_silence_initiated(self) -> None:
        self.last_silence_initiated_at = time.time()

    def reset_pending_question(self) -> None:
        """Clear any awaiting-answer state.

        Called when Rin goes to sleep: a goodnight line that happened to be
        phrased as a question ("sweet dreams, yeah?") must not trigger a
        "Take your time — what do you think?" nudge right after waking.
        """
        self.pending_question = False
        self.pending_question_at = 0.0
        self.pending_question_text = ""

    def get_dominant_tone(self) -> EmotionalTone:
        """Get the dominant emotional tone from recent history."""
        if not self.tone_history:
            return EmotionalTone.NEUTRAL
        # Weight recent tones more heavily
        recent = self.tone_history[-3:] if len(self.tone_history) >= 3 else self.tone_history
        from collections import Counter
        counts = Counter(recent)
        most_common = counts.most_common(1)
        if most_common and most_common[0][0] != EmotionalTone.NEUTRAL:
            return most_common[0][0]
        return self.current_tone

    def get_tone_instruction(self) -> str:
        """Get tone-matching instruction for the current emotional state."""
        return tone_instruction(self.get_dominant_tone())

    @staticmethod
    def _is_thinking_request(text: str) -> bool:
        t = (text or "").lower()
        return bool(
            re.search(
                r"\b(hold\s+on|wait|let\s+me\s+think|give\s+me\s+a\s+sec|one\s+sec|um+|uh+|hmm)\b",
                t,
            )
        )


# ---------------------------------------------------------------------------
# Group conversation context
# ---------------------------------------------------------------------------

@dataclass
class GroupConversationContext:
    """Tracks state for multi-user voice conversations.

    Implements Neuro-sama style group behaviour: Rin stays quiet during
    rapid cross-talk, only speaks when addressed or during natural pauses,
    and enforces a per-response cooldown so she never rapid-fires replies.

    A message buffer accumulates recent utterances from all speakers so
    that when Rin *does* respond, she has full conversational context
    rather than replying to one isolated line.
    """

    # Who is currently in the voice channel
    participants: Set[str] = field(default_factory=set)

    # Who spoke recently: user_id -> last speech timestamp
    active_speakers: Dict[str, float] = field(default_factory=dict)

    # Recent utterances for busyness tracking: list of (user_id, timestamp)
    _recent_utterances: List[tuple] = field(default_factory=list)

    # Timestamp of Rin's last speech (used for reply-chain detection)
    last_rin_speech_at: float = 0.0
    last_rin_addressed_user: str = ""

    # --- Response cooldown (prevents rapid-fire replies) ---
    # Minimum seconds between Rin responses in group mode.
    RESPONSE_COOLDOWN_SEC: float = 2.5
    _last_response_at: float = 0.0

    # --- Message buffer for conversational context ---
    # Accumulates (user_id, text, timestamp) tuples so Rin can see the
    # recent group conversation when she decides to respond.
    _message_buffer: List[tuple] = field(default_factory=list)
    MESSAGE_BUFFER_MAX: int = 15
    MESSAGE_BUFFER_WINDOW_SEC: float = 60.0

    def seed_members(self, user_ids: list[str]) -> None:
        """Pre-populate active speakers from voice channel membership.

        Called on join/rejoin so group mode is detected immediately when
        multiple humans are already in the channel (instead of waiting
        for each person to speak first).
        """
        now = time.time()
        for uid in user_ids:
            self.participants.add(uid)
            if uid not in self.active_speakers:
                self.active_speakers[uid] = now

    def add_participant(self, user_id: str) -> None:
        self.participants.add(user_id)

    def remove_participant(self, user_id: str) -> None:
        self.participants.discard(user_id)
        self.active_speakers.pop(user_id, None)

    def record_speech(self, user_id: str, text: str = "") -> None:
        now = time.time()
        self.active_speakers[user_id] = now
        self._recent_utterances.append((user_id, now))
        self.add_participant(user_id)
        if text:
            self._message_buffer.append((user_id, text, now))
            if len(self._message_buffer) > self.MESSAGE_BUFFER_MAX:
                self._message_buffer = self._message_buffer[-self.MESSAGE_BUFFER_MAX:]

    def record_rin_speech(self, addressed_user: str = "") -> None:
        self.last_rin_speech_at = time.time()
        self._last_response_at = self.last_rin_speech_at
        self.last_rin_addressed_user = addressed_user

    def get_active_speaker_count(self, window_sec: float = 60.0) -> int:
        """Count distinct speakers within the given time window."""
        cutoff = time.time() - window_sec
        return sum(1 for ts in self.active_speakers.values() if ts >= cutoff)

    def is_group_mode(self, threshold: int = 2, window_sec: float = 60.0) -> bool:
        return self.get_active_speaker_count(window_sec) >= threshold

    def group_mode_hint(
        self,
        *,
        threshold: int = 2,
        window_sec: float = 60.0,
    ) -> Optional[str]:
        """Return the LLM-prompt hint for group mode, or None when inactive.

        Centralized here (audit §5) — previously the discord bot built this
        same hint string in two different places. Returning ``None`` makes
        callers' "if hint:" branching trivial.
        """
        if not self.is_group_mode(threshold=threshold, window_sec=window_sec):
            return None
        n_speakers = self.get_active_speaker_count(window_sec)
        return (
            f"GROUP MODE ({n_speakers} speakers active): "
            "Keep responses to 1-2 short sentences max. "
            "You're one of several people talking."
        )

    def get_utterances_in_window(self, window_sec: float = 3.0) -> List[tuple]:
        """Return recent utterances within the window."""
        cutoff = time.time() - window_sec
        self._recent_utterances = [
            (uid, ts) for uid, ts in self._recent_utterances if ts >= cutoff - 60
        ]
        return [(uid, ts) for uid, ts in self._recent_utterances if ts >= cutoff]

    def is_conversation_busy(
        self, max_utterances: int = 2, window_sec: float = 3.0
    ) -> bool:
        """True if multiple different users have spoken recently (rapid cross-talk)."""
        recent = self.get_utterances_in_window(window_sec)
        distinct_users = {uid for uid, _ in recent}
        return len(distinct_users) >= 2 and len(recent) >= max_utterances

    def silence_since_anyone(self) -> float:
        """Seconds since anyone (including Rin) last spoke."""
        if not self.active_speakers:
            return 999.0
        latest_user = max(self.active_speakers.values())
        latest = max(latest_user, self.last_rin_speech_at)
        return time.time() - latest

    def is_on_cooldown(self) -> bool:
        """True if Rin responded too recently (prevents rapid-fire)."""
        if self._last_response_at <= 0:
            return False
        return (time.time() - self._last_response_at) < self.RESPONSE_COOLDOWN_SEC

    def get_buffered_context(self, max_lines: int = 8, window_sec: Optional[float] = None) -> str:
        """Return recent group messages as context for Rin's response.

        This lets Rin see the conversational flow rather than just the
        one utterance that triggered her response. Pass ``window_sec`` to
        widen the lookback (e.g. spontaneous remarks fire after ≥60s of
        silence, beyond the default window).
        """
        cutoff = time.time() - (window_sec if window_sec is not None else self.MESSAGE_BUFFER_WINDOW_SEC)
        recent = [(uid, txt, ts) for uid, txt, ts in self._message_buffer if ts >= cutoff]
        if not recent:
            return ""
        recent = recent[-max_lines:]
        lines = ["RECENT GROUP CHAT (context):"]
        for uid, txt, _ts in recent:
            lines.append(f"  {uid}: {txt}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Address detection
# ---------------------------------------------------------------------------

def is_addressed_to_rin(
    text: str,
    user_id: str,
    group_ctx: GroupConversationContext,
    *,
    address_keywords: Optional[List[str]] = None,
    pending_question: bool = False,
) -> bool:
    """Determine whether the user's utterance is directed at Rin.

    Rules:
    1. Name mention: "Rin", "hey Rin", etc. in STT text
    2. Direct reply after Rin asked a pending question
    3. Rin was the last speaker and addressed this user — likely a reply
    """
    if address_keywords is None:
        from config import DISCORD_ADDRESS_KEYWORDS
        address_keywords = DISCORD_ADDRESS_KEYWORDS

    s = (text or "").lower().strip()

    # Rule 1: explicit address by keyword
    for kw in address_keywords:
        if kw in s:
            return True

    # Rule 2: Rin asked a question and this user is responding
    if pending_question:
        return True

    # Rule 3: Rin just spoke to this user and they're replying within 15s
    if (
        group_ctx.last_rin_addressed_user == user_id
        and group_ctx.last_rin_speech_at
        and (time.time() - group_ctx.last_rin_speech_at) < 15.0
    ):
        return True

    return False


# ---------------------------------------------------------------------------
# Selective engagement logic for group mode
# ---------------------------------------------------------------------------

def should_rin_engage(
    text: str,
    user_id: str,
    group_ctx: GroupConversationContext,
    per_user_ctx: ConversationContext,
    *,
    address_keywords: Optional[List[str]] = None,
    group_threshold: int = 2,
    speaker_window: float = 60.0,
    busy_utterances: int = 2,
    busy_window: float = 3.0,
    silence_before_interject: float = 4.0,
    silence_sec: Optional[float] = None,
) -> bool:
    """Decide whether Rin should respond to this utterance in a group setting.

    Neuro-sama style behaviour:
    - Always respond when not in group mode (1-on-1).
    - In group mode, only respond when directly addressed.
    - Enforce a response cooldown to prevent rapid-fire replies.
    - Stay silent during rapid cross-talk between other users.
    - May interject during natural pauses if nobody is talking.

    ``silence_sec`` should be the silence measured *before* the current
    utterance was recorded via ``record_speech()`` — otherwise the just-
    recorded timestamp makes silence ~0 and the natural-pause branch can
    never fire.
    """
    # Not in group mode -> always engage (1-on-1 behavior)
    if not group_ctx.is_group_mode(group_threshold, speaker_window):
        return True

    # Check if addressed to Rin
    addressed = is_addressed_to_rin(
        text,
        user_id,
        group_ctx,
        address_keywords=address_keywords,
        pending_question=per_user_ctx.pending_question,
    )

    # Even when addressed, enforce cooldown to prevent overloading
    if addressed:
        if group_ctx.is_on_cooldown():
            return False
        return True

    # Never respond when cross-talk is happening (conversation too busy)
    if group_ctx.is_conversation_busy(busy_utterances, busy_window):
        return False

    # Cooldown check for non-addressed interjections
    if group_ctx.is_on_cooldown():
        return False

    # Maybe respond: natural pause has occurred
    silence = silence_sec if silence_sec is not None else group_ctx.silence_since_anyone()
    if silence >= silence_before_interject:
        return True

    # Default: don't respond to avoid overwhelming the conversation
    return False


# Default thresholds
NUDGE_SILENCE_SEC = 3.0
CONTINUE_SILENCE_SEC = 10.0
HOLD_ON_EXTEND_SEC = 12.0
SILENCE_COOLDOWN_SEC = 45.0


def decide_interjection(
    ctx: ConversationContext,
    *,
    nudge_silence_sec: float = NUDGE_SILENCE_SEC,
    continue_silence_sec: float = CONTINUE_SILENCE_SEC,
    hold_on_extend_sec: float = HOLD_ON_EXTEND_SEC,
    cooldown_sec: float = SILENCE_COOLDOWN_SEC,
) -> tuple[InterjectionType, str]:
    """
    Decide whether to interject during silence and how.
    Returns (interjection_type, suggested_line).
    """
    now = time.time()
    if ctx.floor_state == FloorState.RIN_HAS_FLOOR:
        return "none", ""

    if (now - ctx.last_silence_initiated_at) < cooldown_sec:
        return "none", ""

    silence_since_rin = now - ctx.last_rin_speech_at if ctx.last_rin_speech_at else 999.0
    silence_since_user = now - ctx.last_user_speech_at if ctx.last_user_speech_at else 999.0

    # Rin asked a question and it's been quiet -> nudge
    if ctx.pending_question and ctx.last_rin_speech_at:
        threshold = hold_on_extend_sec if ctx.user_asked_for_time else nudge_silence_sec
        if silence_since_rin >= threshold:
            ctx.mark_silence_initiated()
            return "nudge", "Take your time — what do you think?"

    # Exchange complete, long silence -> continue topic
    if ctx.last_user_speech_at and ctx.last_rin_speech_at and ctx.floor_state == FloorState.FREE:
        if silence_since_rin >= continue_silence_sec and silence_since_user >= continue_silence_sec:
            ctx.mark_silence_initiated()
            return "continue_topic", ""

    return "none", ""


_CONTINUE_TOPIC_SYSTEM_PROMPT = """\
You are Rin. The conversation went quiet after a completed exchange. \
Generate ONE short, casual line (max ~15 words) that naturally picks the \
conversation back up — follow up on the last topic, ask a related question, \
or offer a thought about it. Do NOT say "how can I help" — you're a friend, \
not a call center. Do NOT use ACTION lines or tool calls."""


def generate_continue_topic_line(ctx: ConversationContext, call_local) -> str:
    """Generate a topic-continuation line for a long-silence interjection.

    ``decide_interjection()`` signals *when* to continue the topic but has
    no LLM access, so the suggested line comes from here. Returns "" on
    failure so callers can simply skip speaking.
    """
    user_part = (ctx.last_user_text or "").strip()[:300]
    rin_part = (ctx.last_rin_text or "").strip()[:300]
    if not user_part and not rin_part:
        return ""
    convo = f"User last said: {user_part}\nYou last said: {rin_part}"
    try:
        meta: dict = {}
        line = call_local(convo, _CONTINUE_TOPIC_SYSTEM_PROMPT, meta)
        line = (line or "").strip().splitlines()[0].strip() if line else ""
        if line and len(line) < 200 and not line.upper().startswith("ACTION:"):
            return line
    except Exception as e:
        print(f"[CONVERSATION] continue_topic generation failed: {e}")
    return ""


def should_use_backchannel(
    intent_confidence: float,
    *,
    threshold: float = 0.5,
) -> bool:
    """Use a short backchannel reply when we're not sure what the user wants."""
    return intent_confidence < threshold


def is_rin_question(reply: str) -> bool:
    """Heuristic: did Rin just ask a question?"""
    if not isinstance(reply, str) or not reply:
        return False
    r = reply.strip()
    if not r:
        return False
    if r.endswith("?"):
        return True
    rl = r.lower()
    if rl.startswith(("tell me", "what do you", "do you want", "would you", "could you", "can you ")):
        return True
    return False


# ---------------------------------------------------------------------------
# Backchannel response generation
# ---------------------------------------------------------------------------
# Audit REF-4 / §4: previously this module owned a separate
# ``_BACKCHANNEL_SYSTEM_PROMPT`` that lived next to ``runtime/backchannel.py``'s
# own copy. They are now consolidated in ``runtime.backchannel``; this
# alias keeps existing imports working.
from runtime.backchannel import generate_backchannel_prompt  # noqa: E402,F401
