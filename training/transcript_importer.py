# training/transcript_importer.py
"""
Neuro-sama transcript importer for Rin's training pipeline.

Supports importing from:
  - YouTube auto-generated subtitles (via yt-dlp --write-subs)
  - SRT subtitle files
  - VTT (WebVTT) subtitle files
  - Raw text files (one utterance per line, or "Speaker: text" format)
  - Timestamped text files ("HH:MM:SS Speaker: text")

Converts imported transcripts into conversation pairs for fine-tuning
and/or style reference examples.

Usage (CLI):
    python -m training.transcript_importer --source youtube --url "https://youtube.com/..."
    python -m training.transcript_importer --source srt --file transcript.srt
    python -m training.transcript_importer --source text --file transcript.txt
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from training.data_collector import TRAINING_DATA_DIR


STYLE_REFS_DIR = "style_references"


def _style_refs_dir() -> Path:
    p = Path(TRAINING_DATA_DIR) / STYLE_REFS_DIR
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class TranscriptUtterance:
    """A single utterance from a transcript."""
    speaker: str = ""
    text: str = ""
    start_time: float = 0.0  # seconds
    end_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationPair:
    """A user-assistant pair extracted from transcripts (for style training)."""
    pair_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    context: str = ""  # preceding context
    user_text: str = ""
    assistant_text: str = ""  # the Neuro/target-style response
    source_file: str = ""
    source_type: str = ""  # "neuro_reference", "stream_transcript", etc.
    situation_type: str = ""  # "greeting", "banter", "emotional", "gaming", etc.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "context": self.context,
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
            "source_file": self.source_file,
            "source_type": self.source_type,
            "situation_type": self.situation_type,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Timestamp parsing helpers
# ---------------------------------------------------------------------------
_SRT_TS = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_VTT_TS = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})")


def _parse_srt_time(s: str) -> float:
    m = _SRT_TS.search(s)
    if not m:
        return 0.0
    h, mn, sc, ms = int(m[1]), int(m[2]), int(m[3]), int(m[4])
    return h * 3600 + mn * 60 + sc + ms / 1000.0


def _parse_vtt_time(s: str) -> float:
    m = _VTT_TS.search(s)
    if not m:
        return _parse_srt_time(s)
    h, mn, sc, ms = int(m[1]), int(m[2]), int(m[3]), int(m[4])
    return h * 3600 + mn * 60 + sc + ms / 1000.0


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def parse_srt(content: str) -> List[TranscriptUtterance]:
    """Parse an SRT subtitle file into utterances."""
    blocks = re.split(r"\n\n+", content.strip())
    utterances: List[TranscriptUtterance] = []
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        # Line 0: sequence number
        # Line 1: timestamps
        ts_line = lines[1]
        text_lines = lines[2:]
        parts = ts_line.split("-->")
        start = _parse_srt_time(parts[0].strip()) if len(parts) >= 1 else 0.0
        end = _parse_srt_time(parts[1].strip()) if len(parts) >= 2 else 0.0
        text = " ".join(l.strip() for l in text_lines).strip()
        # Strip HTML tags often found in subs
        text = re.sub(r"<[^>]+>", "", text)
        if text:
            utterances.append(TranscriptUtterance(
                text=text, start_time=start, end_time=end,
            ))
    return utterances


def parse_vtt(content: str) -> List[TranscriptUtterance]:
    """Parse a WebVTT subtitle file into utterances."""
    # Remove WEBVTT header and metadata
    content = re.sub(r"^WEBVTT.*?\n\n", "", content.strip(), flags=re.DOTALL)
    blocks = re.split(r"\n\n+", content.strip())
    utterances: List[TranscriptUtterance] = []
    for block in blocks:
        lines = block.strip().split("\n")
        if not lines:
            continue
        # Find the timestamp line
        ts_idx = -1
        for i, line in enumerate(lines):
            if "-->" in line:
                ts_idx = i
                break
        if ts_idx < 0:
            continue
        ts_line = lines[ts_idx]
        text_lines = lines[ts_idx + 1:]
        parts = ts_line.split("-->")
        start = _parse_vtt_time(parts[0].strip()) if len(parts) >= 1 else 0.0
        end = _parse_vtt_time(parts[1].strip()) if len(parts) >= 2 else 0.0
        text = " ".join(l.strip() for l in text_lines).strip()
        text = re.sub(r"<[^>]+>", "", text)
        if text:
            utterances.append(TranscriptUtterance(
                text=text, start_time=start, end_time=end,
            ))
    return utterances


def parse_raw_text(content: str) -> List[TranscriptUtterance]:
    """Parse a raw text file (one utterance per line, optional 'Speaker: text' format)."""
    utterances: List[TranscriptUtterance] = []
    # Pattern: optional timestamp, optional speaker, then text
    _SPEAKER_RE = re.compile(
        r"^(?:(?:\d{1,2}:\d{2}(?::\d{2})?)\s+)?"  # optional timestamp
        r"(?:([A-Za-z0-9_ ]+?):\s+)?"  # optional speaker
        r"(.+)$"
    )
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        m = _SPEAKER_RE.match(line)
        if m:
            speaker = (m.group(1) or "").strip()
            text = (m.group(2) or "").strip()
        else:
            speaker = ""
            text = line
        if text:
            utterances.append(TranscriptUtterance(speaker=speaker, text=text))
    return utterances


def download_youtube_subs(url: str, lang: str = "en") -> Optional[str]:
    """Download subtitles from a YouTube video using yt-dlp.

    Returns the path to the downloaded subtitle file, or None on failure.
    """
    out_dir = tempfile.mkdtemp(prefix="rin_subs_")
    try:
        cmd = [
            "yt-dlp",
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang", lang,
            "--sub-format", "vtt",
            "--skip-download",
            "-o", os.path.join(out_dir, "%(id)s.%(ext)s"),
            url,
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        # Find the subtitle file
        for f in Path(out_dir).glob("*.vtt"):
            return str(f)
        for f in Path(out_dir).glob("*.srt"):
            return str(f)
        return None
    except Exception as e:
        print(f"[TRANSCRIPT] yt-dlp subtitle download failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Utterance → Conversation pair extraction
# ---------------------------------------------------------------------------
def _classify_situation(text: str) -> str:
    """Heuristic situation type classification."""
    low = text.lower()
    if any(w in low for w in ("hello", "hi ", "hey ", "morning", "what's up", "howdy")):
        return "greeting"
    if any(w in low for w in ("haha", "lol", "lmao", "rofl", "funny")):
        return "banter"
    if any(w in low for w in ("sad", "tired", "suck", "hate", "depressed", "rough", "sorry")):
        return "emotional_support"
    if any(w in low for w in ("game", "play", "stream", "score", "win", "lose", "boss", "level")):
        return "gaming"
    if any(w in low for w in ("what is", "explain", "how does", "tell me about", "can you")):
        return "knowledge"
    return "general"


def extract_conversation_pairs(
    utterances: List[TranscriptUtterance],
    ai_speaker: str = "neuro",
    *,
    source_file: str = "",
    source_type: str = "neuro_reference",
    context_window: int = 3,
) -> List[ConversationPair]:
    """
    Extract user→AI conversation pairs from transcribed utterances.

    Identifies the AI speaker (e.g., "Neuro", "neuro-sama") and treats
    other speakers as "users". Pairs a user message with the immediately
    following AI response.

    Args:
        utterances: Parsed transcript utterances.
        ai_speaker: Name of the AI speaker to match (case-insensitive).
        source_file: Source filename for metadata.
        source_type: Tag for the data source.
        context_window: Number of preceding utterances to include as context.
    """
    ai_lower = ai_speaker.lower()
    pairs: List[ConversationPair] = []

    for i, utt in enumerate(utterances):
        if not utt.speaker:
            continue
        if utt.speaker.lower() == ai_lower:
            continue
        # This is a non-AI utterance; look for the AI's response
        if i + 1 < len(utterances):
            next_utt = utterances[i + 1]
            if next_utt.speaker and next_utt.speaker.lower() == ai_lower:
                # Build context from preceding utterances
                ctx_parts = []
                start_ctx = max(0, i - context_window)
                for j in range(start_ctx, i):
                    prev = utterances[j]
                    speaker_tag = prev.speaker or "???"
                    ctx_parts.append(f"{speaker_tag}: {prev.text}")
                context = "\n".join(ctx_parts)

                pair = ConversationPair(
                    context=context,
                    user_text=utt.text,
                    assistant_text=next_utt.text,
                    source_file=source_file,
                    source_type=source_type,
                    situation_type=_classify_situation(utt.text),
                )
                pairs.append(pair)

    return pairs


def extract_monologue_examples(
    utterances: List[TranscriptUtterance],
    ai_speaker: str = "neuro",
    *,
    source_file: str = "",
    source_type: str = "neuro_reference",
) -> List[ConversationPair]:
    """
    Extract AI monologue segments as style examples (no explicit user prompt).
    Useful for learning conversational style from stream-of-consciousness content.
    """
    ai_lower = ai_speaker.lower()
    examples: List[ConversationPair] = []

    consecutive: List[str] = []
    for utt in utterances:
        is_ai = utt.speaker and utt.speaker.lower() == ai_lower
        if is_ai:
            consecutive.append(utt.text)
        else:
            if consecutive:
                combined = " ".join(consecutive)
                if len(combined) > 20:
                    examples.append(ConversationPair(
                        user_text="(stream commentary)",
                        assistant_text=combined,
                        source_file=source_file,
                        source_type=source_type,
                        situation_type="monologue",
                    ))
            consecutive = []
    # Handle trailing
    if consecutive:
        combined = " ".join(consecutive)
        if len(combined) > 20:
            examples.append(ConversationPair(
                user_text="(stream commentary)",
                assistant_text=combined,
                source_file=source_file,
                source_type=source_type,
                situation_type="monologue",
            ))
    return examples


# ---------------------------------------------------------------------------
# High-level import functions
# ---------------------------------------------------------------------------
def import_from_youtube(
    url: str,
    ai_speaker: str = "neuro",
    lang: str = "en",
) -> List[ConversationPair]:
    """Download YouTube subs and extract conversation pairs."""
    sub_path = download_youtube_subs(url, lang=lang)
    if not sub_path:
        print(f"[TRANSCRIPT] No subtitles found for {url}")
        return []

    content = Path(sub_path).read_text(encoding="utf-8", errors="ignore")
    if sub_path.endswith(".vtt"):
        utterances = parse_vtt(content)
    elif sub_path.endswith(".srt"):
        utterances = parse_srt(content)
    else:
        utterances = parse_raw_text(content)

    pairs = extract_conversation_pairs(
        utterances, ai_speaker=ai_speaker,
        source_file=url, source_type="youtube_transcript",
    )
    monologues = extract_monologue_examples(
        utterances, ai_speaker=ai_speaker,
        source_file=url, source_type="youtube_transcript",
    )
    all_pairs = pairs + monologues
    _save_pairs(all_pairs, tag="youtube")
    print(f"[TRANSCRIPT] Imported {len(pairs)} conversation pairs + {len(monologues)} monologues from {url}")
    return all_pairs


def import_from_file(
    filepath: str,
    ai_speaker: str = "neuro",
    file_format: Optional[str] = None,
) -> List[ConversationPair]:
    """Import from a local subtitle/text file."""
    path = Path(filepath)
    if not path.exists():
        print(f"[TRANSCRIPT] File not found: {filepath}")
        return []

    content = path.read_text(encoding="utf-8", errors="ignore")
    fmt = file_format or path.suffix.lstrip(".")

    if fmt in ("srt",):
        utterances = parse_srt(content)
    elif fmt in ("vtt", "webvtt"):
        utterances = parse_vtt(content)
    else:
        utterances = parse_raw_text(content)

    pairs = extract_conversation_pairs(
        utterances, ai_speaker=ai_speaker,
        source_file=str(path), source_type="file_transcript",
    )
    monologues = extract_monologue_examples(
        utterances, ai_speaker=ai_speaker,
        source_file=str(path), source_type="file_transcript",
    )
    all_pairs = pairs + monologues
    _save_pairs(all_pairs, tag="file")
    print(f"[TRANSCRIPT] Imported {len(pairs)} conversation pairs + {len(monologues)} monologues from {filepath}")
    return all_pairs


def import_from_directory(
    dirpath: str,
    ai_speaker: str = "neuro",
    extensions: Tuple[str, ...] = (".srt", ".vtt", ".txt"),
) -> List[ConversationPair]:
    """Batch import all transcript files from a directory."""
    base = Path(dirpath)
    if not base.is_dir():
        print(f"[TRANSCRIPT] Not a directory: {dirpath}")
        return []
    all_pairs: List[ConversationPair] = []
    for ext in extensions:
        for f in sorted(base.glob(f"*{ext}")):
            pairs = import_from_file(str(f), ai_speaker=ai_speaker)
            all_pairs.extend(pairs)
    return all_pairs


def _save_pairs(pairs: List[ConversationPair], tag: str = "") -> Optional[Path]:
    """Save conversation pairs to the style references directory."""
    if not pairs:
        return None
    out_dir = _style_refs_dir()
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"refs_{tag}_{ts}.jsonl" if tag else f"refs_{ts}.jsonl"
    path = out_dir / filename
    try:
        with path.open("a", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")
        return path
    except Exception as e:
        print(f"[TRANSCRIPT] Failed to save pairs: {e}")
        return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Import transcripts for Rin's training pipeline")
    parser.add_argument("--source", choices=["youtube", "srt", "vtt", "text", "dir"], required=True)
    parser.add_argument("--url", help="YouTube video URL (for source=youtube)")
    parser.add_argument("--file", help="Path to subtitle/text file")
    parser.add_argument("--dir", help="Path to directory of transcript files")
    parser.add_argument("--ai-speaker", default="neuro", help="AI speaker name to match")
    parser.add_argument("--lang", default="en", help="Subtitle language (for YouTube)")
    args = parser.parse_args()

    if args.source == "youtube":
        if not args.url:
            parser.error("--url is required for source=youtube")
        import_from_youtube(args.url, ai_speaker=args.ai_speaker, lang=args.lang)
    elif args.source == "dir":
        if not args.dir:
            parser.error("--dir is required for source=dir")
        import_from_directory(args.dir, ai_speaker=args.ai_speaker)
    else:
        if not args.file:
            parser.error("--file is required for source=srt/vtt/text")
        import_from_file(args.file, ai_speaker=args.ai_speaker, file_format=args.source)


if __name__ == "__main__":
    main()
