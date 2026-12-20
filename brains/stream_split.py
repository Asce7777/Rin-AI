"""Sentence segmentation for streaming LLM output into TTS.

Shared by the Ollama and OpenAI streamers so both cut sentences the same way.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

# A boundary is sentence punctuation followed by whitespace, or a newline.
# Requiring the whitespace keeps "3.50", "Python 3.12" and "youtube.com" whole.
_BOUNDARY_RE = re.compile(r"[.!?…]+[\"')\]”’»]*\s+|\n+")
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx",
}


def _is_false_boundary(piece: str) -> bool:
    """True when ``piece`` ends in an abbreviation, an initial, or a list marker."""
    words = piece.split()
    if not words:
        return False
    last = words[-1].rstrip("\"')]”’»")
    if last.rstrip(".").lower() in _ABBREVIATIONS:
        return True
    if re.fullmatch(r"[A-Z]\.", last):
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", last):
        return True
    return len(words) == 1 and bool(re.fullmatch(r"\d+\.", last))


def pop_sentences(buffer: str) -> Tuple[List[str], str]:
    """Split complete sentences off the front of ``buffer``.

    Returns ``(sentences, remainder)`` where ``remainder`` is the unfinished tail.
    """
    sentences: List[str] = []
    start = 0
    for m in _BOUNDARY_RE.finditer(buffer):
        piece = buffer[start:m.end()].strip()
        if not m.group(0).startswith("\n") and _is_false_boundary(piece):
            continue
        if piece:
            sentences.append(piece)
        start = m.end()
    return sentences, buffer[start:]


def sentence_hold_limits() -> Tuple[int, int]:
    """``(first_min_chars, min_chars)`` from config, or ``(0, 0)`` if unset."""
    try:
        from config import TTS_CHUNK_MODE, TTS_FIRST_SENTENCE_MIN_CHARS, TTS_SENTENCE_MIN_CHARS
        if TTS_CHUNK_MODE == "full":
            return 2**31, 2**31
        if TTS_CHUNK_MODE == "sentence":
            return 0, 0
        return int(TTS_FIRST_SENTENCE_MIN_CHARS), int(TTS_SENTENCE_MIN_CHARS)
    except Exception:
        return 0, 0


def streaming_sentences(
    emit: Callable[[str], None],
    first_min_chars: Optional[int] = None,
    min_chars: Optional[int] = None,
) -> "SentenceStreamer":
    """Build a streamer using the live TTS hold limits when a side is omitted."""
    cfg_first, cfg_min = sentence_hold_limits()
    from config import TTS_CHUNK_MODE
    if TTS_CHUNK_MODE in {"full", "sentence"}:
        first_min_chars, min_chars = cfg_first, cfg_min
    return SentenceStreamer(
        emit,
        cfg_first if first_min_chars is None else first_min_chars,
        cfg_min if min_chars is None else min_chars,
    )


class SentenceStreamer:
    """Feed streamed text; ``emit`` is called once per speakable chunk.

    Short sentences are held and merged so each Azure round-trip is long
    enough to cover the next one. ``first_min_chars`` is the bar for the
    opening chunk (start speaking once we have a real line). ``min_chars``
    applies after that, so a punchline is glued to a short setup instead of
    arriving a beat late.
    """

    def __init__(
        self,
        emit: Callable[[str], None],
        first_min_chars: int = 0,
        min_chars: int = 0,
    ) -> None:
        self._emit = emit
        self._first_min = first_min_chars
        self._min = min_chars
        self._buf = ""
        self._held = ""
        self.count = 0

    def feed(self, text: str) -> None:
        self._buf += text
        ready, self._buf = pop_sentences(self._buf)
        for sentence in ready:
            self._push(sentence)

    def flush(self) -> None:
        tail = " ".join(p for p in (self._held, self._buf.strip()) if p).strip()
        self._held = ""
        self._buf = ""
        if tail:
            self.count += 1
            self._emit(tail)

    def _threshold(self) -> int:
        return self._first_min if self.count == 0 else self._min

    def _push(self, sentence: str) -> None:
        if self._held:
            sentence = f"{self._held} {sentence}"
            self._held = ""
        need = self._threshold()
        if need > 0 and len(sentence) < need:
            self._held = sentence
            return
        self.count += 1
        self._emit(sentence)
