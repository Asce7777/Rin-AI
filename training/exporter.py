# training/exporter.py
"""
Training data exporter for Rin.

Converts collected conversation data and style references into
training-ready formats:
  - ChatML (for unsloth / Qwen fine-tuning)
  - ShareGPT (for broader compatibility)
  - DPO pairs (for preference learning)
  - Alpaca (for simple instruction-following)

Quality filtering options:
  - Minimum conversation length
  - Filter by brain source (local / cloud)
  - Exclude tool-call-heavy turns
  - Only rated conversations
  - Deduplicate near-identical conversations

Usage (CLI):
    python -m training.exporter --format chatml --output training_data/chatml_export.jsonl
    python -m training.exporter --format sharegpt --min-turns 3 --rated-only
    python -m training.exporter --format dpo --output training_data/dpo_export.jsonl
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

from training.data_collector import TRAINING_DATA_DIR


ExportFormat = Literal["chatml", "sharegpt", "dpo", "alpaca"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load all JSON objects from a JSONL file."""
    items: List[Dict[str, Any]] = []
    if not path.exists():
        return items
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def load_conversations(
    data_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load all training conversations from training_data/conversations/."""
    base = Path(data_dir or TRAINING_DATA_DIR) / "conversations"
    if not base.is_dir():
        return []
    convos: List[Dict[str, Any]] = []
    for f in sorted(base.glob("*.jsonl")):
        convos.extend(_load_jsonl(f))
    return convos


def load_style_references(
    data_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load all style reference pairs from training_data/style_references/."""
    base = Path(data_dir or TRAINING_DATA_DIR) / "style_references"
    if not base.is_dir():
        return []
    refs: List[Dict[str, Any]] = []
    for f in sorted(base.glob("*.jsonl")):
        refs.extend(_load_jsonl(f))
    return refs


def load_feedback(
    data_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load all feedback entries."""
    path = Path(data_dir or TRAINING_DATA_DIR) / "feedback.jsonl"
    return _load_jsonl(path)


def load_dpo_pairs(
    data_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load all DPO preference pairs."""
    path = Path(data_dir or TRAINING_DATA_DIR) / "dpo_pairs.jsonl"
    return _load_jsonl(path)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def _content_hash(text: str) -> str:
    """Hash text for deduplication."""
    return hashlib.md5(text.lower().strip().encode("utf-8")).hexdigest()


def filter_conversations(
    convos: List[Dict[str, Any]],
    *,
    min_turns: int = 1,
    max_turns: int = 0,
    brain_source: Optional[str] = None,
    rated_only: bool = False,
    min_rating: Optional[int] = None,
    exclude_tool_heavy: bool = False,
    deduplicate: bool = True,
) -> List[Dict[str, Any]]:
    """Apply quality filters to conversations."""
    filtered: List[Dict[str, Any]] = []
    seen_hashes: Set[str] = set()

    for conv in convos:
        messages = conv.get("messages", [])
        # Count user+assistant turns
        user_msgs = [m for m in messages if m.get("role") == "user"]
        asst_msgs = [m for m in messages if m.get("role") == "assistant"]
        n_turns = min(len(user_msgs), len(asst_msgs))

        if n_turns < min_turns:
            continue
        if max_turns > 0 and n_turns > max_turns:
            continue

        if brain_source:
            if conv.get("brain_source", "") != brain_source:
                continue

        if rated_only:
            if conv.get("feedback_rating") is None:
                continue

        if min_rating is not None:
            rating = conv.get("feedback_rating")
            if rating is None or rating < min_rating:
                continue

        if exclude_tool_heavy:
            tool_msgs = sum(
                1 for m in messages
                if m.get("role") == "assistant" and "ACTION:TOOL" in m.get("content", "")
            )
            if tool_msgs > n_turns * 0.5:
                continue

        if deduplicate:
            content = " ".join(m.get("content", "") for m in messages)
            h = _content_hash(content)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

        filtered.append(conv)

    return filtered


# ---------------------------------------------------------------------------
# Export formats
# ---------------------------------------------------------------------------
def _to_chatml_entry(conv: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a conversation to ChatML training format."""
    system_prompt = conv.get("system_prompt", "")
    messages = conv.get("messages", [])

    chatml_parts: List[str] = []
    if system_prompt:
        chatml_parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content:
            chatml_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    return {
        "text": "\n".join(chatml_parts),
        "conversation_id": conv.get("conversation_id", ""),
        "user_id": conv.get("user_id", ""),
        "feedback_rating": conv.get("feedback_rating"),
    }


def _to_sharegpt_entry(conv: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a conversation to ShareGPT format."""
    system_prompt = conv.get("system_prompt", "")
    messages = conv.get("messages", [])

    conversations: List[Dict[str, str]] = []
    if system_prompt:
        conversations.append({"from": "system", "value": system_prompt})

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user" and content:
            conversations.append({"from": "human", "value": content})
        elif role == "assistant" and content:
            conversations.append({"from": "gpt", "value": content})

    return {
        "conversations": conversations,
        "conversation_id": conv.get("conversation_id", ""),
    }


def _to_alpaca_entries(conv: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert a conversation to Alpaca instruction-following entries (one per turn)."""
    system_prompt = conv.get("system_prompt", "")
    messages = conv.get("messages", [])
    entries: List[Dict[str, Any]] = []

    for i in range(0, len(messages) - 1, 2):
        if messages[i].get("role") != "user":
            continue
        if i + 1 >= len(messages) or messages[i + 1].get("role") != "assistant":
            continue
        entries.append({
            "instruction": messages[i]["content"],
            "input": "",
            "output": messages[i + 1]["content"],
            "system": system_prompt,
        })
    return entries


def _style_ref_to_chatml(ref: Dict[str, Any], system_prompt: str = "") -> Dict[str, Any]:
    """Convert a style reference pair to ChatML format."""
    parts: List[str] = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")
    if ref.get("context"):
        parts.append(f"<|im_start|>system\n[Context: {ref['context']}]<|im_end|>")
    user_text = ref.get("user_text", "")
    asst_text = ref.get("assistant_text", "")
    if user_text:
        parts.append(f"<|im_start|>user\n{user_text}<|im_end|>")
    if asst_text:
        parts.append(f"<|im_start|>assistant\n{asst_text}<|im_end|>")
    return {
        "text": "\n".join(parts),
        "source_type": ref.get("source_type", ""),
        "situation_type": ref.get("situation_type", ""),
    }


# ---------------------------------------------------------------------------
# Main export function
# ---------------------------------------------------------------------------
def export_training_data(
    output_path: str,
    fmt: ExportFormat = "chatml",
    *,
    data_dir: Optional[str] = None,
    include_style_refs: bool = True,
    style_system_prompt: str = "",
    min_turns: int = 1,
    brain_source: Optional[str] = None,
    rated_only: bool = False,
    min_rating: Optional[int] = None,
    exclude_tool_heavy: bool = False,
    deduplicate: bool = True,
) -> int:
    """
    Export all training data to a single JSONL file.

    Returns the number of entries exported.
    """
    convos = load_conversations(data_dir)
    convos = filter_conversations(
        convos,
        min_turns=min_turns,
        brain_source=brain_source,
        rated_only=rated_only,
        min_rating=min_rating,
        exclude_tool_heavy=exclude_tool_heavy,
        deduplicate=deduplicate,
    )

    entries: List[Dict[str, Any]] = []

    if fmt == "chatml":
        for conv in convos:
            entries.append(_to_chatml_entry(conv))
        if include_style_refs:
            refs = load_style_references(data_dir)
            for ref in refs:
                entries.append(_style_ref_to_chatml(ref, system_prompt=style_system_prompt))

    elif fmt == "sharegpt":
        for conv in convos:
            entries.append(_to_sharegpt_entry(conv))

    elif fmt == "alpaca":
        for conv in convos:
            entries.extend(_to_alpaca_entries(conv))

    elif fmt == "dpo":
        entries = load_dpo_pairs(data_dir)

    else:
        raise ValueError(f"Unknown format: {fmt}")

    # Write output
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"[EXPORTER] Exported {len(entries)} entries in {fmt} format to {output_path}")
    return len(entries)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export Rin training data")
    parser.add_argument("--format", choices=["chatml", "sharegpt", "dpo", "alpaca"], default="chatml")
    parser.add_argument("--output", default="training_data/export.jsonl")
    parser.add_argument("--data-dir", default=None, help="Base training data directory")
    parser.add_argument("--min-turns", type=int, default=1)
    parser.add_argument("--brain-source", default=None, help="Filter by brain source")
    parser.add_argument("--rated-only", action="store_true")
    parser.add_argument("--min-rating", type=int, default=None)
    parser.add_argument("--no-style-refs", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--exclude-tool-heavy", action="store_true")
    parser.add_argument("--style-prompt", default="", help="System prompt to prepend to style references")
    args = parser.parse_args()

    export_training_data(
        args.output,
        fmt=args.format,
        data_dir=args.data_dir,
        include_style_refs=not args.no_style_refs,
        style_system_prompt=args.style_prompt,
        min_turns=args.min_turns,
        brain_source=args.brain_source,
        rated_only=args.rated_only,
        min_rating=args.min_rating,
        exclude_tool_heavy=args.exclude_tool_heavy,
        deduplicate=not args.no_dedup,
    )


if __name__ == "__main__":
    main()
