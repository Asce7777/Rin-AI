"""Shared microphone/speaker routing without opening audio streams on import."""
from __future__ import annotations


def parse_audio_device(value: str | int | None) -> str | int | None:
    """Accept PortAudio's index/name selectors; blank and -1 follow the OS."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw == "-1":
        return None
    if raw.lstrip("+-").isdigit():
        index = int(raw)
        if index < 0:
            raise ValueError("Audio device must be a nonnegative index, a name, or blank.")
        return index
    return raw


parse_input_device = parse_audio_device


def configured_input_device() -> str | int | None:
    from config import AUDIO_INPUT_DEVICE
    return parse_input_device(AUDIO_INPUT_DEVICE)


def configured_output_device() -> str | int | None:
    from config import AUDIO_OUTPUT_DEVICE
    return parse_audio_device(AUDIO_OUTPUT_DEVICE)
