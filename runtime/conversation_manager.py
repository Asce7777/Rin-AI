# runtime/conversation_manager.py
"""
Conversation manager: floor control, silence policy, emotional awareness,
backchannel, and natural turn-taking.

Makes Rin feel more natural and conversational.
"""
from __future__ import annotations

import random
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
]

_FRUSTRATED_PATTERNS = [
    r"\b(ugh|frustrated|annoyed|upset|angry|annoying|stupid|broken|hate|sucks|wtf|damn|crap)\b",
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
    r"\b(stop\s+joking|no\s+jokes|be\s+serious)\b",
]

_SAD_PATTERNS = [
    r"\b(sad|depressed|lonely|grief|grieving|crying|cried|heartbroken)\b",
    r"\b(not\s+(ok|okay|fine|great|good)|feeling\s+down|bad\s+day)\b",
    r"\bi\s+miss\s+(you|him|her|them|my)\b",
    r"\b(?:lost|losing)\s+(?:my|a)\s+(?:friend|parent|father|mother|dad|mom|"
    r"brother|sister|partner|wife|husband|dog|cat)\b",
]

_CURIOUS_PATTERNS = [
    r"\b(how\s+does|what\s+is|why\s+does|explain|tell\s+me\s+about|curious|wondering|interested)\b",
    r"\?{1,}",
]

# Explicit invitations to play should not become a solemn helpdesk exchange
# just because they contain "need", "worst", or a joking complaint about puns.
_PLAY_INVITATION_RE = re.compile(
    r"\b(?:roast\s+(?:me|my\b)|banter(?:\s+with\s+me)?|fight\s+me|"
    r"(?:tell|give)\s+me\s+(?:a|your|another|the)\s+(?:(?:worst|best|terrible|bad|dad)\s+)?(?:joke|pun)|"
    r"(?:i\s+need|let.s\s+hear)\s+your\s+(?:worst|best|terrible|bad)\s+(?:joke|pun)|"
    r"i\s+hate\s+your\s+(?:puns|jokes).*\b(?:lol|lmao|haha))\b",
    re.IGNORECASE,
)
_EXPLICIT_TROUBLE_RE = re.compile(
    r"\b(?:frustrated|annoyed|upset|angry|urgent|critical|deadline|"
    r"stop\s+joking|no\s+jokes|be\s+serious|please\s+help|"
    r"not\s+working|doesn.t\s+work|keeps?\s+(?:crashing|failing|breaking))\b",
    re.IGNORECASE,
)

_DARK_HUMOR_INVITATION_RE = re.compile(
    r"(?:^|[.!?,;:]\s*|\b(?:but|so)\s+)"
    r"(?:(?:hey\s+)?rin[,\s]+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
    r"(?:(?:tell|give)\s+me\s+|i\s+(?:want|need|could\s+use)\s+)"
    r"(?:(?:a|another|your|some|the)\s+)?(?:(?:really|very)\s+)?"
    r"(?:dark(?:est)?|morbid|gallows|bleak|twisted|edgy)\s+(?:humou?r|jokes?)\b",
    re.IGNORECASE,
)
_STOP_JOKING_RE = re.compile(
    r"\b(?:stop\s+joking|no\s+(?:(?:dark|more)\s+)?jokes|be\s+serious|"
    r"(?:don't|do\s+not)\s+(?:joke|roast|tease)|not\s+(?:a\s+joke|joking))\b",
    re.IGNORECASE,
)

# Only mask explicitly denied negative cues. Do not mask "not okay", or
# contrastive constructions such as "not only sad" which still express pain.
_NEGATED_AFFECT_RE = re.compile(
    r"\b(?:not|never|no\s+longer|(?:is|are|was|were|do|does|did)n?'t)\s+"
    r"(?:(?:really|very|that|so|even|feeling|feel)\s+){0,3}"
    r"(?:sad|depressed|lonely|heartbroken|frustrated|annoyed|upset|angry|"
    r"annoying|stupid|broken|hate|hates|sucks)\b",
    re.IGNORECASE,
)


def requests_quiet(text: str) -> bool:
    """Explicit requests for space suppress idle speech until conversation resumes."""
    text = (text or "").casefold().replace("’", "'")
    # "Don't be quiet" and "don't stop talking" invite conversation.
    text = re.sub(r"\b(?:don't|do not)\s+(?:be\s+quiet|stop\s+(?:talking|speaking))\b", "", text)
    return bool(re.search(
        r"(?:^|[.!?,]\s*|\bplease\s+)(?:(?:hey\s+)?rin[,\s]+)?"
        r"(?:(?:can|could|would)\s+you\s+)?(?:please[,\s]+)?"
        r"(?:(?:be|stay|keep)\s+quiet|"
        r"(?:stop|don't|do not)\s+(?:talking|speaking|interrupting(?:\s+me)?|asking(?:\s+me)?\s+questions)|"
        r"give\s+me\s+(?:some\s+)?(?:space|quiet)|let\s+me\s+(?:focus|concentrate)|"
        r"leave\s+me\s+(?:alone|to\s+(?:work|focus)))\b",
        text,
    ))


def same_utterance(left: str, right: str) -> bool:
    """Ignore presentation-only differences when rejecting repeated idle lines."""
    def normalize(text: str) -> str:
        return re.sub(r"\W+", " ", (text or "").casefold().replace("’", "'")).strip()
    return bool(normalize(left)) and normalize(left) == normalize(right)


def detect_emotional_tone(text: str) -> EmotionalTone:
    """Lightweight heuristic to detect the emotional tone of user text."""
    s = (text or "").lower().replace("\u2019", "'").strip()
    if not s:
        return EmotionalTone.NEUTRAL
    s = _NEGATED_AFFECT_RE.sub("", s)
    # An explicit request for gallows humor can be how someone wants to
    # handle a bad day. Laughter alone still doesn't establish that intent.
    if _DARK_HUMOR_INVITATION_RE.search(s) and not _STOP_JOKING_RE.search(s):
        return EmotionalTone.PLAYFUL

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
        return EmotionalTone.PLAYFUL if _PLAY_INVITATION_RE.search(s) else EmotionalTone.NEUTRAL

    if _PLAY_INVITATION_RE.search(s) and not scores[EmotionalTone.SAD] and not _EXPLICIT_TROUBLE_RE.search(s):
        return EmotionalTone.PLAYFUL

    # Laughter and emphatic punctuation often soften a complaint or a painful
    # admission; they must not turn "lol I'm depressed!!" into a hype cue.
    for tone in (EmotionalTone.SAD, EmotionalTone.FRUSTRATED, EmotionalTone.SERIOUS):
        if scores[tone]:
            return tone
    return max(scores, key=lambda k: scores[k])


def tone_instruction(tone: EmotionalTone) -> str:
    """Generate a brief tone-matching instruction for the LLM."""
    instructions = {
        EmotionalTone.NEUTRAL: "",
        EmotionalTone.EXCITED: "(The user sounds excited — match their energy, be enthusiastic!)",
        EmotionalTone.FRUSTRATED: "(The user may be frustrated — address the problem; follow an explicit invitation to sarcasm or dark humor.)",
        EmotionalTone.PLAYFUL: "(The user is being playful — banter back, keep it fun and casual.)",
        EmotionalTone.SERIOUS: "(The user is being serious — be direct and focused, no unnecessary humor.)",
        EmotionalTone.SAD: "(The user seems down — be attentive; invited gallows humor can be supportive too.)",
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

    # Silence-initiated interjection bookkeeping.
    # silence_followups counts unprompted lines during the current lull and
    # resets when the user speaks. Later attempts wait longer; after the cap
    # she lets the silence sit.
    last_silence_initiated_at: float = 0.0
    silence_followups: int = 0
    recent_unprompted_lines: List[str] = field(default_factory=list)
    quiet_requested: bool = False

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

        # A real utterance ends the lull. "Hold on" still buys extra quiet.
        self.silence_followups = 0
        self.quiet_requested = requests_quiet(text)
        if self._is_thinking_request(text):
            self.user_asked_for_time = True
            self.user_asked_for_time_at = time.time()
        else:
            self.user_asked_for_time = False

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

    def note_silence_followup(self) -> None:
        """Count an unprompted line so the next one waits longer."""
        self.silence_followups += 1
        if self.last_rin_text:
            self.recent_unprompted_lines.append(self.last_rin_text)
            self.recent_unprompted_lines = self.recent_unprompted_lines[-6:]
        self.mark_silence_initiated()

    def reset_pending_question(self) -> None:
        """Clear any awaiting-answer state.

        Called when Rin goes to sleep: a goodnight line that happened to be
        phrased as a question ("sweet dreams, yeah?") must not trigger a
        "Take your time — what do you think?" nudge right after waking.
        """
        self.pending_question = False
        self.pending_question_at = 0.0
        self.pending_question_text = ""
        self.silence_followups = 0

    def get_dominant_tone(self) -> EmotionalTone:
        """Get the dominant emotional tone from recent history."""
        if not self.tone_history:
            return self.current_tone
        if self.current_tone in {EmotionalTone.SAD, EmotionalTone.FRUSTRATED, EmotionalTone.SERIOUS}:
            return self.current_tone
        # Weight recent tones more heavily; break ties in favor of the newest
        # turn so a change of subject can also end the previous emotional cue.
        scores: Dict[EmotionalTone, int] = {}
        recent = self.tone_history[-3:]
        for weight, tone in enumerate(recent, start=1):
            scores[tone] = scores.get(tone, 0) + weight
        return max(reversed(recent), key=lambda tone: scores[tone])

    def get_tone_instruction(self) -> str:
        """Get tone-matching instruction for the current emotional state."""
        return tone_instruction(self.get_dominant_tone())

    @staticmethod
    def _is_thinking_request(text: str) -> bool:
        t = (text or "").lower().replace("\u2019", "'").strip()
        return bool(
            re.search(
                r"\b(?:hold\s+on|let\s+me\s+think|give\s+me\s+a\s+(?:sec(?:ond)?|moment)|"
                r"one\s+sec(?:ond)?|wait\s+(?:a\s+)?(?:sec(?:ond)?|moment))\b",
                t,
            )
            or re.fullmatch(r"(?:(?:hey[,\s]+)?rin[,\s]+)?(?:please[,\s]+)?"
                            r"(?:wait|um+|uh+|hmm+)[.!\s]*", t)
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
    last_user_speech_at: float = 0.0
    quiet_requesters: Set[str] = field(default_factory=set)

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
        self.quiet_requesters.discard(user_id)

    def record_speech(self, user_id: str, text: str = "") -> None:
        now = time.time()
        self.last_user_speech_at = now
        self.active_speakers[user_id] = now
        # Bound history even when no caller queries group busyness (e.g. CLI).
        self._recent_utterances = [
            (uid, ts) for uid, ts in self._recent_utterances if ts >= now - 60.0
        ]
        self._recent_utterances.append((user_id, now))
        self.add_participant(user_id)
        if text:
            if requests_quiet(text):
                self.quiet_requesters.add(user_id)
            else:
                self.quiet_requesters.discard(user_id)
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
        latest_user = max(self.active_speakers.values(), default=0.0)
        latest = max(latest_user, self.last_user_speech_at, self.last_rin_speech_at)
        return max(0.0, time.time() - latest) if latest else 999.0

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
        if max_lines <= 0:
            return ""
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
        keyword = kw.strip().lower()
        if keyword and re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", s):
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


# Default thresholds. The first unprompted line waits out a real pause.
# Later ones in the same lull wait longer, then she stops.
NUDGE_SILENCE_SEC = 14.0
CONTINUE_SILENCE_SEC = 22.0
HOLD_ON_EXTEND_SEC = 20.0
MAX_SILENCE_FOLLOWUPS = 3
# Silence required before follow-up 2 and 3, measured from her previous
# unprompted line (the clock restarts when she speaks).
LATER_FOLLOWUP_SILENCE_SEC = (36.0, 65.0)

_SIGNOFF_RE = re.compile(
    r"\b(good\s*night|goodnight|goodbye|bye for now|sleep well|sweet dreams)\b",
    re.IGNORECASE,
)


def _is_signoff(text: str) -> bool:
    return bool(_SIGNOFF_RE.search(text or ""))


def silence_required(
    ctx: ConversationContext,
    *,
    nudge_silence_sec: float = NUDGE_SILENCE_SEC,
    continue_silence_sec: float = CONTINUE_SILENCE_SEC,
    hold_on_extend_sec: float = HOLD_ON_EXTEND_SEC,
) -> Optional[float]:
    """Seconds of mutual quiet needed before the next unprompted line.

    ``None`` means stay quiet (she still has the floor, the lull is used up,
    nobody has actually talked yet, or she just said goodnight).
    """
    if ctx.floor_state == FloorState.RIN_HAS_FLOOR:
        return None
    if ctx.silence_followups >= MAX_SILENCE_FOLLOWUPS:
        return None
    if not ctx.last_rin_speech_at or not ctx.last_user_speech_at:
        return None
    if ctx.quiet_requested or _is_signoff(ctx.last_rin_text) or _is_signoff(ctx.last_user_text):
        return None
    if ctx.silence_followups == 0:
        # A real unanswered question gets a shorter pause than an exchange
        # that already landed. Stock closers are not questions — see
        # is_rin_question — so "what's on your mind?" does not take this path.
        need = nudge_silence_sec if ctx.pending_question else continue_silence_sec
        if ctx.user_asked_for_time:
            need += hold_on_extend_sec
        return need
    gaps = LATER_FOLLOWUP_SILENCE_SEC
    return gaps[min(ctx.silence_followups - 1, len(gaps) - 1)]


def listen_timeout_for_interjection(
    ctx: Optional[ConversationContext],
    *,
    nudge_silence_sec: float = NUDGE_SILENCE_SEC,
    continue_silence_sec: float = CONTINUE_SILENCE_SEC,
    hold_on_extend_sec: float = HOLD_ON_EXTEND_SEC,
    now: Optional[float] = None,
    jitter_sec: float = 0.0,
) -> float:
    """How long to block in the mic before checking the silence policy again.

    ``0`` means wait for the user indefinitely. A small positive value is the
    remaining pause before she may speak. ``jitter_sec`` stretches that wait
    so she doesn't come back on a metronome.
    """
    if ctx is None:
        return 0.0
    need = silence_required(
        ctx,
        nudge_silence_sec=nudge_silence_sec,
        continue_silence_sec=continue_silence_sec,
        hold_on_extend_sec=hold_on_extend_sec,
    )
    if need is None:
        return 0.0
    now = time.time() if now is None else now
    silence = min(now - ctx.last_rin_speech_at, now - ctx.last_user_speech_at)
    remain = need - silence
    if remain < 0.3:
        remain = 0.3
    if jitter_sec > 0:
        remain += random.uniform(0.0, jitter_sec)
    return remain


def decide_interjection(
    ctx: ConversationContext,
    *,
    nudge_silence_sec: float = NUDGE_SILENCE_SEC,
    continue_silence_sec: float = CONTINUE_SILENCE_SEC,
    hold_on_extend_sec: float = HOLD_ON_EXTEND_SEC,
    cooldown_sec: float = 0.0,
    now: Optional[float] = None,
) -> tuple[InterjectionType, str]:
    """Decide whether to interject during silence and how.

    Returns ``(interjection_type, suggested_line)``. The line is filled in by
    :func:`generate_continue_topic_line` — this function only decides timing.
    ``cooldown_sec`` is accepted for older callers and ignored; spacing comes
    from :func:`silence_required` so she can come back more than once.
    Does not mutate ``ctx``. Call :meth:`ConversationContext.note_silence_followup`
    after the line is actually spoken.
    """
    del cooldown_sec  # spacing is per-attempt, not a one-shot lockout
    need = silence_required(
        ctx,
        nudge_silence_sec=nudge_silence_sec,
        continue_silence_sec=continue_silence_sec,
        hold_on_extend_sec=hold_on_extend_sec,
    )
    if need is None:
        return "none", ""
    now = time.time() if now is None else now
    silence_since_rin = now - ctx.last_rin_speech_at
    silence_since_user = now - ctx.last_user_speech_at
    if silence_since_rin < need or silence_since_user < need:
        return "none", ""
    if ctx.pending_question and ctx.silence_followups == 0:
        return "nudge", ""
    return "continue_topic", ""


def _continue_topic_prompt(attempt: int, *, pending_question: bool) -> str:
    if attempt <= 0 and pending_question:
        goal = (
            "They haven't answered yet. ONE short, low-pressure line that "
            "acknowledges the pause. Do not repeat your question."
        )
    elif attempt <= 0:
        goal = (
            "Pick the thread back up with ONE specific follow-up on what you "
            "were just talking about: a small observation, a related thought, "
            "or one concrete question. Not a generic check-in."
        )
    elif attempt == 1:
        goal = (
            "You already spoke once into this silence. Try once more, softer, "
            "and don't repeat yourself. Prefer a statement over a question."
        )
    else:
        goal = (
            "This is your last unprompted line for now. Wind down kindly and "
            "leave the door open. Do not ask a question."
        )
    from brains.prompts import PERSONA_BRIEF
    return (
        f"{PERSONA_BRIEF} You are talking to a friend, and the conversation went quiet.\n"
        f"{goal}\n"
        "ONE short line, casual and specific to the supplied conversation. "
        "A playful opinion, curious question, or fresh angle on a shared joke is welcome when the mood fits. "
        "Use only the supplied history; don't invent facts or shared experiences. "
        "If they seem upset, be gentle. If nothing useful or fun comes to mind, return an empty reply. "
        'Avoid generic closers like "what\'s on your mind", "how can I help", or "anything else". '
        "No ACTION lines. No quotes around the line."
    )


def generate_continue_topic_line(ctx: ConversationContext, call_local, attempt: int = 0) -> str:
    """Generate one unprompted line for the current lull.

    ``attempt`` is how many unprompted lines she has already spoken this lull
    (0 = first). Returns "" when there is no conversation to continue.
    """
    if ctx.quiet_requested or _is_signoff(ctx.last_user_text):
        return ""
    user_part = (ctx.last_user_text or "").strip()[:300]
    rin_part = (ctx.last_rin_text or "").strip()[:300]
    if not user_part and not rin_part:
        return ""
    convo = f"User last said: {user_part}\nYou last said: {rin_part}"
    line = ""
    try:
        meta: dict = {}
        raw = call_local(
            convo,
            _continue_topic_prompt(attempt, pending_question=ctx.pending_question),
            meta,
        )
        line = (raw or "").strip().splitlines()[0].strip() if raw else ""
        line = strip_trailing_stock_closer(line.strip("\"'"))
    except Exception as e:
        print(f"[CONVERSATION] continue_topic generation failed: {e}")
        line = ""
    if (
        not line
        or len(line) >= 200
        or line.upper().startswith("ACTION:")
        or is_stock_closer(line)
        or any(same_utterance(line, previous) for previous in [ctx.last_rin_text, *ctx.recent_unprompted_lines])
    ):
        return ""
    return line


def should_use_backchannel(
    intent_confidence: float,
    *,
    threshold: float = 0.5,
) -> bool:
    """Use a short backchannel reply when we're not sure what the user wants."""
    return intent_confidence < threshold


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Generic hand-backs. A specific question ("what do you think about the
# config?") does not match, because of the extra words before the end.
_STOCK_CLOSER_RE = re.compile(
    r"^(?:(?:so|anyway|well|hey|ok|okay)[, ]+)?"
    r"(?:"
    r"what(?:'s|\s+is)\s+on\s+your\s+mind(?:\s+today|\s+though)?"
    r"|what(?:'re|\s+are)\s+you\s+thinking(?:\s+about)?"
    r"|anything\s+else(?:\s+on\s+your\s+mind)?"
    r"|what\s+else(?:\s+is\s+on\s+your\s+mind)?"
    r"|let\s+me\s+know\s+if\s+you\s+need(?:\s+anything|\s+me)?"
    r"|how\s+can\s+i\s+help(?:\s+you)?"
    r"|what\s+can\s+i\s+(?:help\s+you\s+with|do\s+for\s+you)"
    r"|is\s+there\s+anything\s+else"
    r"|anything\s+you\s+want\s+to\s+talk\s+about"
    r")\s*\??$",
    re.IGNORECASE,
)

_GLUED_CLOSER_RE = re.compile(
    r"(?:\s*[—–-]\s*|\s*,\s*)(?:so\s+)?"
    r"(?:"
    r"what(?:'s|\s+is)\s+on\s+your\s+mind(?:\s+today)?"
    r"|anything\s+else"
    r"|let\s+me\s+know\s+if\s+you\s+need\s+anything"
    r"|how\s+can\s+i\s+help"
    r")\s*\??$",
    re.IGNORECASE,
)


def _normalize_apostrophes(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'").strip()


def is_stock_closer(text: str) -> bool:
    """True when ``text`` is only a generic hand-back, not a real question."""
    s = _normalize_apostrophes(text)
    if not s:
        return False
    # Compare the last sentence, so a lead-in doesn't hide the closer.
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    last = parts[-1] if parts else s
    return bool(_STOCK_CLOSER_RE.match(last))


def strip_trailing_stock_closer(text: str) -> str:
    """Drop a trailing "what's on your mind?" from a reply that already said something.

    A reply that is *only* that line is left alone — silence is worse than
    one generic question. The streaming path drops a lone closer when earlier
    sentences were already spoken.
    """
    raw = _normalize_apostrophes(text)
    if not raw:
        return text or ""
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(raw) if p.strip()]
    if len(parts) >= 2 and _STOCK_CLOSER_RE.match(parts[-1]):
        cut = raw.rfind(parts[-1])
        if cut > 0:
            raw = raw[:cut].rstrip()
    glued = _GLUED_CLOSER_RE.sub("", raw).rstrip(" ,—–-")
    if glued and glued != raw:
        raw = glued.strip()
    return raw


def is_rin_question(reply: str) -> bool:
    """Heuristic: did Rin just ask a question she is actually waiting on?

    Stock closers ("what's on your mind?") are not questions. Treating them
    as one made her poke the user a few seconds later.
    """
    if not isinstance(reply, str) or not reply:
        return False
    r = strip_trailing_stock_closer(reply).strip()
    if not r:
        return False
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(r) if p.strip()]
    last = parts[-1] if parts else r
    if is_stock_closer(last):
        return False
    if last.endswith("?"):
        return True
    rl = last.lower()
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
