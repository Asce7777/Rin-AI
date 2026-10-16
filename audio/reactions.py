"""Reaction sounds for Rin — short vocal expressions played before replies.

Pre-generates a library of reaction clips using Azure TTS + SSML and caches them.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

from runtime.conversation_manager import EmotionalTone

REACTION_DIR = Path(__file__).resolve().parent / "reaction_clips"


def is_reaction_clip(path: str) -> bool:
    """Cached clips are reused; playback workers must not delete them like TTS temp files."""
    try:
        return Path(path).resolve().parent == REACTION_DIR
    except Exception:
        return False

# The tone is detected from the *user's* message and the clip plays before
# Rin has said anything, so only interjections that fit any reply belong
# here. Surprise/confusion ("wait what?", "huh", "no way!") sounded like Rin
# misheard an ordinary question, and frustrated ones ("ugh", "oh come on")
# came out as annoyance at the user after "never mind" / "forget it".
REACTIONS: Dict[EmotionalTone, List[str]] = {
    EmotionalTone.EXCITED: ["ooh!", "oh wow!"],
    EmotionalTone.PLAYFUL: ["heh", "pfft", "bruh"],
    EmotionalTone.SAD:     ["aww", "oh no..."],
    EmotionalTone.CURIOUS: ["hmm"],
}

# Chance of playing a reaction per tone; tones not listed never get one.
# CURIOUS matches any question mark, so it stays rare.
REACTION_CHANCE: Dict[EmotionalTone, float] = {
    EmotionalTone.EXCITED: 0.30,
    EmotionalTone.PLAYFUL: 0.30,
    EmotionalTone.SAD:     0.30,
    EmotionalTone.CURIOUS: 0.12,
}


def _clip_path(tone: EmotionalTone, text: str) -> Path:
    safe = text.replace(" ", "_").replace("!", "").replace("?", "").replace(".", "").replace("*", "")[:20]
    return REACTION_DIR / f"{tone.name.lower()}_{safe}.wav"


def generate_all_reactions(speech_config, voice_name: str) -> int:
    """Pre-generate all reaction clips. Call once on startup or via command.

    Returns the number of clips generated.
    """
    try:
        import azure.cognitiveservices.speech as speechsdk
        from audio.ssml import wrap_ssml
    except ImportError:
        return 0

    REACTION_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    for tone, phrases in REACTIONS.items():
        for phrase in phrases:
            out_path = _clip_path(tone, phrase)
            if out_path.exists():
                count += 1
                continue
            try:
                audio_config = speechsdk.audio.AudioOutputConfig(filename=str(out_path))
                synth = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)
                ssml = wrap_ssml(phrase, tone, voice_name)
                result = synth.speak_ssml_async(ssml).get()
                if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                    count += 1
            except Exception:
                continue
    return count


def get_reaction_sound(tone: EmotionalTone) -> Optional[str]:
    """Return path to a cached reaction WAV, or None if unavailable or skipped."""
    if random.random() >= REACTION_CHANCE.get(tone, 0.0):
        return None
    phrases = REACTIONS.get(tone, [])
    if not phrases:
        return None
    phrase = random.choice(phrases)
    clip = _clip_path(tone, phrase)
    if clip.exists():
        return str(clip)
    return None
