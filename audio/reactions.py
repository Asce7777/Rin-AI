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

REACTION_DIR = Path("audio") / "reaction_clips"

REACTIONS: Dict[EmotionalTone, List[str]] = {
    EmotionalTone.EXCITED:    ["ooh!", "oh wow!", "no way!"],
    EmotionalTone.PLAYFUL:    ["heh", "pfft", "bruh"],
    EmotionalTone.SAD:        ["aww", "oh no..."],
    EmotionalTone.CURIOUS:    ["hmm", "huh", "wait what?"],
    EmotionalTone.FRUSTRATED: ["ugh", "yikes", "oh come on"],
}

# Probability of playing a reaction (0.0 to 1.0)
REACTION_PROBABILITY = 0.30

# Only play reactions for these tones (skip NEUTRAL/SERIOUS)
REACTION_TONES = {
    EmotionalTone.EXCITED,
    EmotionalTone.PLAYFUL,
    EmotionalTone.SAD,
    EmotionalTone.CURIOUS,
    EmotionalTone.FRUSTRATED,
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
    if tone not in REACTION_TONES:
        return None
    if random.random() > REACTION_PROBABILITY:
        return None
    phrases = REACTIONS.get(tone, [])
    if not phrases:
        return None
    phrase = random.choice(phrases)
    clip = _clip_path(tone, phrase)
    if clip.exists():
        return str(clip)
    return None
