from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import uuid
import threading

Route = Literal["LOCAL", "OPENAI", "MIXED"]
DraftSource = Literal["local", "openai", "mixed"]
STTMode = Literal["local", "cloud"]
ChatMode = Literal["auto", "local", "cloud"]
ResponseMode = Literal["voice", "text"]
ActionType = Literal[
    "SET_STT",
    "SET_CHAT",
    "VOICE_ENROLL",
    "MEMORY_TURN",
    "MEMORY_TOGGLE",
    "MEMORY_DELETE",
    "MEMORY_DELETE_FUZZY",
    "MEMORY_LIST",
    "MEMORY_SEARCH",
    "MEMORY_RAG_DEBUG",
    "MEMORY_INDEX_STATE",
    "MEMORY_INDEX_STATE_USER",
    "MEMORY_RAG_REBUILD",
    "MEMORY_LIST_PROVISIONAL",
    "MEMORY_APPROVE",
    "MEMORY_REJECT",
    "MEMORY_APPROVE_ALL",
    "MEMORY_REJECT_ALL",
    "MEMORY_APPROVE_LIST",
    "MEMORY_REJECT_LIST",
    "MEMORY_APPROVE_REJECT_LIST",
    "MEMORY_VACUUM",
    "SYSTEM_STATUS",
    "SLEEP",
    "EXIT",
    "SET_TIMER",
]

def new_trace_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Transcript:
    trace_id: str
    raw_text: str
    normalized_text: str
    confidence: float = 0.0
    language: str = "en"


@dataclass
class IntentResult:
    trace_id: str
    exit: bool = False
    override: bool = False
    action_request: bool = False
    name: str = "chat"
    slots: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0


@dataclass
class RouteDecision:
    trace_id: str
    route: Route
    why: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResponseDraft:
    trace_id: str
    text: str
    source: DraftSource                 # "local" | "openai" | "mixed"
    uncertainty: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeState:
    user_id: str
    stt_mode: STTMode                   # "local" | "cloud"
    chat_mode: ChatMode = "auto"        # "auto" | "local" | "cloud"
    memory_write_enabled: bool = True
    memory_read_enabled: bool = True
    pending_memory_delete: Optional[Dict[str, Any]] = None
    pending_provisional_list: Optional[List[Dict[str, Any]]] = None
    pending_tool_call: Optional[Dict[str, Any]] = None
    pending_rag_rebuild: Optional[Dict[str, Any]] = None
    pending_voice_enroll: Optional[Dict[str, Any]] = None
    recognized_voice_id: Optional[str] = None
    recognized_voice_score: Optional[float] = None
    recognized_voice_threshold: Optional[float] = None
    unknown_voice_count: int = 0
    # Last successful voice match — used for hysteresis so a single
    # borderline frame doesn't drop tool access (and contradict the
    # spoken reply) for a user we've reliably identified seconds ago.
    last_voice_match_at: float = 0.0
    last_voice_match_user_id: Optional[str] = None
    last_web_search_results: Optional[List[Dict[str, Any]]] = None
    last_web_search_query: Optional[str] = None
    last_web_search_at: float = 0.0     # when those results arrived; follow-ups only count for a while
    user_label: Optional[str] = None
    group_mode_hint: Optional[str] = None  # set by voice router when group mode is active
    mood_hint: Optional[str] = None        # set by voice router from Rin's dynamic mood
    activity_context: Optional[str] = None # set by voice router from Discord Rich Presence
    relationship_hint: Optional[str] = None # set by voice router from per-user relationship data
    screen_context: Optional[str] = None    # set by screen awareness background thread
    room_context: Optional[str] = None      # set from the room camera (runtime/room_camera.py) before a local turn
    # Cached emotional tone for this turn — set by main.py / discord_bot.py
    # before calling process_text_turn so _core.py doesn't re-detect.
    # See audit LAT-2.
    current_tone: Optional[str] = None      # EmotionalTone.name or None
    # True when the user barged in over Rin's previous reply — the next
    # turn's prompt asks her to briefly acknowledge the cut-off.
    was_interrupted: bool = False
    response_mode: ResponseMode = "voice"
    # Delivery destination is runtime-owned, never supplied by a model tool call.
    reminder_surface: str = "local"
    turn_private: bool = False
    _turn_lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

@dataclass
class ActionRequest:
    type: ActionType
    payload: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.95
    source: Literal["nlu", "model"] = "nlu"   # helpful for audit/logging


@dataclass
class NLUResult:
    trace_id: str
    actions: List[ActionRequest] = field(default_factory=list)
    residual_text: str = ""                  # what should be sent to the LLM
    is_question: bool = False                # optional: helps local runtime answers
    confidence: float = 0.0
