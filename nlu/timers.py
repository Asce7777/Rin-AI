"""Recognize complete, unambiguous timer commands without a model round trip."""
import re
from typing import Optional

from runtime.text_utils import strip_leading_filler

_NUMBERS = {
    "zero": 0,
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "half": 0.5,
}
_PART = re.compile(
    r"(\d+(?:\.\d+)?|" + "|".join(_NUMBERS) + r")\s*[- ]?\s*"
    r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b", re.IGNORECASE,
)
_COMMANDS = (
    re.compile(r"(?:set|start)\s+(?:me\s+)?(?:a\s+)?timer\s+(?:for\s+)?(.+)", re.IGNORECASE),
    re.compile(r"(?:set|start)\s+(?:me\s+)?(?:a\s+)?(.+?)\s+timer", re.IGNORECASE),
)


def parse_timer_seconds(text: str) -> Optional[int]:
    text = strip_leading_filler(text).strip().rstrip(".?!")
    text = re.sub(r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?", "", text, flags=re.I)
    text = re.sub(r",?\s+please$", "", text, flags=re.I)
    match = next((m for pattern in _COMMANDS if (m := pattern.fullmatch(text))), None)
    if match is None:
        return None
    duration = match[1].strip()
    # Common spoken fraction, but do not guess at other ambiguous wording.
    duration = re.sub(r"half\s+an?\s+", "half ", duration, flags=re.I)
    total = 0.0
    end = 0
    for part in _PART.finditer(duration):
        gap = duration[end:part.start()].strip().lower()
        if gap not in {"", "and", ",", ", and"}:
            return None
        token, unit = part[1].lower(), part[2].lower()
        amount = _NUMBERS[token] if token in _NUMBERS else float(token)
        total += amount * (3600 if unit.startswith(("h",)) else 60 if unit.startswith("m") else 1)
        end = part.end()
    if not end or duration[end:].strip() or not total.is_integer():
        return None
    return int(total)
