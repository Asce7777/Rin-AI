# training/prompt_ab.py
"""
Prompt A/B testing framework for Rin.

Tracks which prompt variations lead to better user ratings by:
  - Defining a set of prompt variants (small tweaks to personality)
  - Randomly assigning variants to conversations
  - Logging which variant was used alongside feedback ratings
  - Analyzing results to find the best-performing variants

Usage:
    # Runtime (called automatically when TRAINING_PROMPT_AB_ENABLED=1):
    variant = get_current_variant()  # injected into system prompt

    # Analysis:
    python -m training.prompt_ab analyze
    python -m training.prompt_ab report
"""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.data_collector import TRAINING_DATA_DIR


_lock = threading.RLock()

# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------
# Each variant is a small personality tweak appended to the base prompt.
# The A/B framework tracks which leads to higher user ratings.
VARIANTS: Dict[str, str] = {
    "baseline": "",  # no modification
    "more_playful": (
        "EXTRA STYLE: Be extra playful and teasing today. "
        "Use more humor, poke fun at things gently, and be cheeky."
    ),
    "more_empathetic": (
        "EXTRA STYLE: Be extra empathetic and warm today. "
        "Really tune into emotions, validate feelings, and be supportive."
    ),
    "more_concise": (
        "EXTRA STYLE: Be even more concise today. "
        "Aim for single-sentence responses unless asked for detail. "
        "Punchy and direct."
    ),
    "more_opinionated": (
        "EXTRA STYLE: Have stronger opinions today. "
        "Don't hedge as much. If you think something is great or terrible, say so. "
        "Be boldly honest."
    ),
    "streamer_energy": (
        "EXTRA STYLE: Channel streamer/content creator energy. "
        "React big, use dramatic expressions, get hyped easily. "
        "Like a fun gaming buddy on a call."
    ),
}


# ---------------------------------------------------------------------------
# A/B test state
# ---------------------------------------------------------------------------
@dataclass
class ABTestState:
    """Tracks the current A/B test state."""
    current_variant: str = "baseline"
    variant_counts: Dict[str, int] = field(default_factory=dict)
    switch_interval_turns: int = 20  # switch variant every N turns
    turns_since_switch: int = 0

    def next_variant(self) -> str:
        """Pick the next variant, preferring under-tested ones."""
        # Find least-tested variants
        all_variants = list(VARIANTS.keys())
        counts = {v: self.variant_counts.get(v, 0) for v in all_variants}
        min_count = min(counts.values())
        candidates = [v for v, c in counts.items() if c == min_count]
        self.current_variant = random.choice(candidates)
        return self.current_variant

    def record_turn(self) -> None:
        """Record that a turn used the current variant."""
        self.variant_counts[self.current_variant] = (
            self.variant_counts.get(self.current_variant, 0) + 1
        )
        self.turns_since_switch += 1
        if self.turns_since_switch >= self.switch_interval_turns:
            self.next_variant()
            self.turns_since_switch = 0


_state: Optional[ABTestState] = None


def _get_state() -> ABTestState:
    global _state
    if _state is not None:
        return _state
    with _lock:
        if _state is None:
            _state = ABTestState()
            _state.next_variant()
        return _state


def get_current_variant() -> str:
    """Get the current prompt variant text for injection.

    Called by brains/orchestrator.py and discord_bot.py when
    TRAINING_PROMPT_AB_ENABLED is True.
    """
    with _lock:
        state = _get_state()
        state.record_turn()
        return VARIANTS.get(state.current_variant, "")


def get_current_variant_name() -> str:
    """Get the name of the current variant (for logging)."""
    with _lock:
        return _get_state().current_variant


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _ab_log_path() -> Path:
    p = Path(TRAINING_DATA_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p / "prompt_ab_log.jsonl"


def log_ab_result(
    variant_name: str,
    user_id: str,
    rating: int,
    user_text: str = "",
    assistant_text: str = "",
) -> None:
    """Log an A/B test result."""
    entry = {
        "ts": time.time(),
        "variant": variant_name,
        "user_id": user_id,
        "rating": rating,
        "user_text": user_text,
        "assistant_text": assistant_text,
    }
    try:
        with _ab_log_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze_results(data_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Analyze A/B test results.

    Returns dict mapping variant_name -> {
        count, positive, negative, neutral, avg_rating, win_rate
    }
    """
    path = Path(data_dir or TRAINING_DATA_DIR) / "prompt_ab_log.jsonl"
    if not path.exists():
        return {}

    results: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                variant = obj.get("variant", "unknown")
                rating = obj.get("rating", 0)
                if variant not in results:
                    results[variant] = {
                        "count": 0, "positive": 0, "negative": 0,
                        "neutral": 0, "total_rating": 0,
                    }
                r = results[variant]
                r["count"] += 1
                r["total_rating"] += rating
                if rating > 0:
                    r["positive"] += 1
                elif rating < 0:
                    r["negative"] += 1
                else:
                    r["neutral"] += 1
            except json.JSONDecodeError:
                continue

    # Compute derived metrics
    for variant, r in results.items():
        count = r["count"]
        r["avg_rating"] = round(r["total_rating"] / count, 3) if count > 0 else 0
        rated = r["positive"] + r["negative"]
        r["win_rate"] = round(r["positive"] / rated, 3) if rated > 0 else 0

    return results


def print_report(data_dir: Optional[str] = None) -> None:
    """Print a formatted A/B test report."""
    results = analyze_results(data_dir)
    if not results:
        print("No A/B test data found.")
        return

    print("\n" + "=" * 70)
    print("  Prompt A/B Test Results")
    print("=" * 70)
    print(f"  {'Variant':<20} {'Count':>6} {'Avg':>6} {'Win%':>6} {'+':>4} {'-':>4} {'0':>4}")
    print("-" * 70)

    sorted_variants = sorted(results.items(), key=lambda x: x[1]["avg_rating"], reverse=True)
    for variant, r in sorted_variants:
        print(
            f"  {variant:<20} {r['count']:>6} {r['avg_rating']:>6.3f} "
            f"{r['win_rate']:>5.1%} {r['positive']:>4} {r['negative']:>4} {r['neutral']:>4}"
        )

    print("=" * 70)
    best = sorted_variants[0]
    print(f"\n  Best variant: {best[0]} (avg rating: {best[1]['avg_rating']:.3f})")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prompt A/B testing for Rin")
    parser.add_argument("command", choices=["analyze", "report", "variants", "current"],
                        help="Command to run")
    args = parser.parse_args()

    if args.command == "report":
        print_report()
    elif args.command == "analyze":
        results = analyze_results()
        print(json.dumps(results, indent=2))
    elif args.command == "variants":
        for name, text in VARIANTS.items():
            print(f"  {name}: {text[:80] or '(baseline, no modification)'}...")
    elif args.command == "current":
        print(f"Current variant: {get_current_variant_name()}")


if __name__ == "__main__":
    main()
