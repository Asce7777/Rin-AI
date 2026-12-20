"""Streaming guard for tool turns.

The model writes ``ACTION:...`` and often follows it with a "done!"
line in the same response — before the tool has actually run. Streaming that
line to TTS made Rin announce success up front and then speak the real result
again after the tool finished.
"""
from __future__ import annotations

import re
from typing import Callable, List

# Legacy text protocol, and raw Qwen tool-call markup if the server ever
# leaves it in the content instead of parsing it.
_TOOL_MARKERS = ("ACTION:", "<TOOL_CALL>")
# The marker as a word of its own: "Satisfaction:" and "My reaction:" are ordinary speech,
# and used to be cut off mid-word with the rest of the reply held until the end.
_TOOL_MARKER_RE = re.compile(r"(?<![A-Za-z])ACTION:|<TOOL_CALL>", re.IGNORECASE)


class ToolActionStreamGate:
    """Forward streamed sentences until an ``ACTION:`` line starts.

    Text after that point is held back; the tool result or follow-up brain
    pass is spoken through :meth:`followup` instead.
    """

    def __init__(self, on_sentence: Callable[[str], None]) -> None:
        self._on_sentence = on_sentence
        self._spoken: List[str] = []
        self.held_back = False
        self.followup_spoke = False

    def __call__(self, sentence: str) -> None:
        if self.held_back:
            return
        found = _TOOL_MARKER_RE.search(sentence)
        idx = found.start() if found else -1
        if idx >= 0:
            self.held_back = True
            sentence = sentence[:idx]
        sentence = sentence.strip()
        if not sentence:
            return
        # Same closer filter as the TTS callback. If the gate kept the
        # original line and the reply later had it removed, remainder_of()
        # would fail to align and speak the whole answer again.
        try:
            from runtime.conversation_manager import is_stock_closer, strip_trailing_stock_closer
            sentence = strip_trailing_stock_closer(sentence)
            if not sentence or (is_stock_closer(sentence) and self._spoken):
                return
        except Exception:
            pass
        self._spoken.append(sentence.strip())
        self._on_sentence(sentence)

    def followup(self, sentence: str) -> None:
        self.followup_spoke = True
        self._on_sentence(sentence)

    def remainder_of(self, reply: str) -> str:
        """The part of ``reply`` that hasn't been spoken yet."""
        rest = reply
        for piece in self._spoken:
            i = rest.find(piece)
            if i < 0:
                return reply.strip()
            rest = rest[i + len(piece):]
        return rest.strip()
