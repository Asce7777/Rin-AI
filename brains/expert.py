"""Escalation for hard questions (the ``ask_expert`` tool).

The local model decides when a question needs more than it has — careful
reasoning, math, code, an in-depth explanation — and consults the expert:
a top-tier cloud model, falling back to the local model with thinking on.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque, List, Optional, Tuple

EXPERT_SYSTEM_PROMPT = (
    "You are the expert consultant behind Rin, a voice assistant. Rin forwards questions "
    "she can't answer well on her own and relays your answer out loud.\n"
    "Answer accurately and directly, in plain prose a person could say out loud: no markdown, "
    "LaTeX, tables or code blocks unless code was explicitly asked for; write math in words. "
    "Keep it under about 200 words "
    "unless the question truly needs more. Keep numbers and names exact. If the answer depends "
    "on events after your knowledge cutoff, say so briefly."
)

# After a cloud failure the expert stays local for a while, so every question
# doesn't pay for a doomed round trip (an empty account fails the same way
# each time).
_QUOTA_BACKOFF_SEC = 3600.0
_ERROR_BACKOFF_SEC = 300.0

AskFn = Callable[[str], str]


def _is_quota_error(e: Exception) -> bool:
    text = str(e).lower()
    return getattr(e, "status_code", None) == 429 and any(k in text for k in ("quota", "credits", "billing"))


class ExpertCaller:
    """``ask(question, context)`` returns ``(answer, name of the model that answered)``."""

    def __init__(
        self,
        *,
        backend: str,
        cloud_ask: Optional[AskFn] = None,
        cloud_label: str = "",
        local_ask: Optional[AskFn] = None,
        local_label: str = "",
        max_per_hour: int = 30,
    ) -> None:
        self.backend = backend
        self._cloud_ask = cloud_ask if backend in ("auto", "cloud") else None
        self._cloud_label = cloud_label
        self._local_ask = local_ask
        self._local_label = local_label
        self._max_per_hour = max(0, int(max_per_hour))  # 0 = no cap
        self._calls: Deque[float] = deque()
        self._cloud_paused_until = 0.0
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        names = [self._cloud_label] if self._cloud_ask is not None else []
        if self._local_ask is not None and self.backend in ("auto", "local"):
            names.append(self._local_label)
        return ", falling back to ".join(names) or "none"

    def available(self) -> bool:
        """False once the hourly cap is used up."""
        with self._lock:
            cutoff = time.time() - 3600.0
            while self._calls and self._calls[0] < cutoff:
                self._calls.popleft()
            return self._max_per_hour == 0 or len(self._calls) < self._max_per_hour

    def ask(self, question: str, context: str = "", *, local_only: bool = False) -> Tuple[str, str]:
        """Answer ``question``. ``local_only`` (local chat mode) keeps it off the cloud."""
        prompt = f"{context.strip()}\n\nQuestion from Rin: {question.strip()}".strip()
        with self._lock:
            self._calls.append(time.time())
            cloud_paused = time.time() < self._cloud_paused_until
        errors: List[str] = []
        if self._cloud_ask is not None and not local_only and not cloud_paused:
            try:
                return self._cloud_ask(prompt), self._cloud_label
            except Exception as e:
                errors.append(f"{self._cloud_label}: {e}")
                if getattr(e, "cooldown_managed", False):
                    # OpenAI's shared credential-scoped guard owns billing
                    # cooldowns. A second local timer would block a repaired
                    # account/new key even after that guard becomes ready.
                    print(f"[EXPERT] cloud expert unavailable ({e}); using local fallback")
                else:
                    backoff = _QUOTA_BACKOFF_SEC if _is_quota_error(e) else _ERROR_BACKOFF_SEC
                    with self._lock:
                        self._cloud_paused_until = time.time() + backoff
                    print(f"[EXPERT] cloud expert failed ({e}); staying local for {int(backoff // 60)} min")
        if self._local_ask is not None and (self.backend in ("auto", "local") or local_only):
            try:
                return self._local_ask(prompt), self._local_label
            except Exception as e:
                errors.append(f"{self._local_label}: {e}")
        raise RuntimeError("; ".join(errors) or "no expert backend available")


def describe_expert_config() -> str:
    """Short description of the configured expert for status replies ("" when off)."""
    import os
    from config import EXPERT_BACKEND, EXPERT_MODEL, LOCAL_MODEL_NAME

    if EXPERT_BACKEND == "off":
        return ""
    local = f"{LOCAL_MODEL_NAME} with thinking"
    if EXPERT_BACKEND == "local" or not (EXPERT_MODEL and os.environ.get("OPENAI_API_KEY")):
        return local
    if EXPERT_BACKEND == "cloud":
        return EXPERT_MODEL
    return f"{EXPERT_MODEL}, falling back to {local}"


__all__ = ["EXPERT_SYSTEM_PROMPT", "ExpertCaller", "describe_expert_config"]
