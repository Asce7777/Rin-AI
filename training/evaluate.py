# training/evaluate.py
"""
Evaluation and comparison tools for Rin's fine-tuned models.

Provides:
  - Side-by-side comparison of base vs fine-tuned model responses
  - Automated metrics: response length, personality consistency, tone
  - Batch evaluation with test prompts
  - Export comparison reports

Usage:
    python -m training.evaluate --base qwen2.5:14b --finetuned rin-custom
    python -m training.evaluate --prompts test_prompts.txt --output eval_report.json
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.data_collector import TRAINING_DATA_DIR


# ---------------------------------------------------------------------------
# Default test prompts covering different conversation situations
# ---------------------------------------------------------------------------
DEFAULT_TEST_PROMPTS = [
    # Greetings
    {"category": "greeting", "prompt": "hey rin, what's up?"},
    {"category": "greeting", "prompt": "good morning! how are you today?"},
    # Banter / Playful
    {"category": "banter", "prompt": "you're such a nerd lol"},
    {"category": "banter", "prompt": "bet you can't roast me"},
    {"category": "banter", "prompt": "okay but pineapple on pizza is actually good, fight me"},
    # Emotional support
    {"category": "emotional", "prompt": "I'm having a really rough day today"},
    {"category": "emotional", "prompt": "everything just feels pointless sometimes, you know?"},
    {"category": "emotional", "prompt": "I just got some amazing news!!"},
    # Gaming / Interests
    {"category": "gaming", "prompt": "what do you think about Elden Ring?"},
    {"category": "gaming", "prompt": "I just died to the same boss 20 times"},
    {"category": "gaming", "prompt": "recommend me a game to play"},
    # Knowledge / Factual
    {"category": "knowledge", "prompt": "explain quantum computing in simple terms"},
    {"category": "knowledge", "prompt": "what's the deal with black holes?"},
    # Short / One-liners
    {"category": "short", "prompt": "lol"},
    {"category": "short", "prompt": "nice"},
    {"category": "short", "prompt": "that's crazy"},
    # Opinions
    {"category": "opinion", "prompt": "what's your favorite color?"},
    {"category": "opinion", "prompt": "cats or dogs?"},
    {"category": "opinion", "prompt": "what do you think about AI?"},
    # Group context
    {"category": "group", "prompt": "hey everyone, what should we do tonight?"},
    # Meta
    {"category": "meta", "prompt": "do you ever get bored?"},
    {"category": "meta", "prompt": "what's it like being an AI?"},
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@dataclass
class ResponseMetrics:
    """Metrics for a single response."""
    length_chars: int = 0
    length_words: int = 0
    sentence_count: int = 0
    question_count: int = 0
    exclamation_count: int = 0
    uses_contractions: bool = False
    starts_with_filler: bool = False
    has_opinion: bool = False
    has_emoji: bool = False
    latency_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "length_chars": self.length_chars,
            "length_words": self.length_words,
            "sentence_count": self.sentence_count,
            "question_count": self.question_count,
            "exclamation_count": self.exclamation_count,
            "uses_contractions": self.uses_contractions,
            "starts_with_filler": self.starts_with_filler,
            "has_opinion": self.has_opinion,
            "has_emoji": self.has_emoji,
            "latency_s": round(self.latency_s, 3),
        }


def compute_metrics(text: str, latency_s: float = 0.0) -> ResponseMetrics:
    """Compute automated quality metrics for a response."""
    m = ResponseMetrics()
    m.length_chars = len(text)
    m.length_words = len(text.split())
    m.sentence_count = len(re.split(r'[.!?]+', text.strip())) - 1
    if m.sentence_count < 1:
        m.sentence_count = 1
    m.question_count = text.count("?")
    m.exclamation_count = text.count("!")
    m.uses_contractions = bool(re.search(r"\b\w+'\w+\b", text))
    _fillers = ("well", "hmm", "hm", "oh", "ah", "ugh", "haha", "heh", "so", "okay", "i mean", "honestly")
    lower = text.lower().strip()
    m.starts_with_filler = any(lower.startswith(f) for f in _fillers)
    _opinion_words = ("think", "feel", "prefer", "love", "hate", "favorite", "worst", "best", "honestly", "imo")
    m.has_opinion = any(w in lower for w in _opinion_words)
    m.has_emoji = bool(re.search(r'[\U0001F300-\U0001F9FF]', text))
    m.latency_s = latency_s
    return m


def personality_score(metrics: ResponseMetrics) -> float:
    """
    Score how "personality-rich" a response is (0-1 scale).
    Higher = more personality, natural, Neuro-sama-like.
    """
    score = 0.0
    # Prefer shorter responses (1-3 sentences)
    if metrics.sentence_count <= 3:
        score += 0.2
    elif metrics.sentence_count <= 5:
        score += 0.1
    # Contractions = more natural
    if metrics.uses_contractions:
        score += 0.15
    # Filler words = more human
    if metrics.starts_with_filler:
        score += 0.1
    # Opinions = more personality
    if metrics.has_opinion:
        score += 0.2
    # Not too many questions (1 is fine, 2+ feels robotic)
    if metrics.question_count <= 1:
        score += 0.15
    elif metrics.question_count == 0:
        score += 0.1
    # Exclamations = energy
    if metrics.exclamation_count >= 1:
        score += 0.1
    # Word count in the sweet spot (5-40 words)
    if 5 <= metrics.length_words <= 40:
        score += 0.1
    return min(1.0, score)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    """Result of evaluating a single prompt against a model."""
    prompt: str = ""
    category: str = ""
    model_name: str = ""
    response: str = ""
    metrics: Optional[ResponseMetrics] = None
    personality: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "category": self.category,
            "model_name": self.model_name,
            "response": self.response,
            "metrics": self.metrics.to_dict() if self.metrics else {},
            "personality_score": round(self.personality, 3),
        }


def evaluate_model(
    model_name: str,
    prompts: Optional[List[Dict[str, str]]] = None,
    system_prompt: str = "",
    ollama_host: str = "http://127.0.0.1:11434",
) -> List[EvalResult]:
    """
    Run evaluation prompts against a specific Ollama model.

    Args:
        model_name: Ollama model name (e.g., "qwen2.5:14b" or "rin-custom")
        prompts: List of {"category": ..., "prompt": ...} dicts
        system_prompt: System prompt to use (default: Rin's standard prompt)
        ollama_host: Ollama server URL
    """
    if prompts is None:
        prompts = DEFAULT_TEST_PROMPTS

    if not system_prompt:
        try:
            from brains.prompts import rin_system_prompt
            system_prompt = rin_system_prompt()
        except ImportError:
            system_prompt = "You are Rin, a warm and witty AI companion."

    import urllib.request
    url = ollama_host.rstrip("/") + "/api/chat"
    results: List[EvalResult] = []

    for i, p in enumerate(prompts):
        prompt_text = p.get("prompt", "")
        category = p.get("category", "general")
        print(f"  [{i+1}/{len(prompts)}] {category}: {prompt_text[:60]}...")

        payload = json.dumps({
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ],
            "stream": False,
            "think": False,
        }).encode("utf-8")

        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
                j = json.loads(raw)
                response_text = (j.get("message") or {}).get("content", "").strip()
        except Exception as e:
            response_text = f"[ERROR: {e}]"
        latency = time.perf_counter() - t0

        metrics = compute_metrics(response_text, latency_s=latency)
        pscore = personality_score(metrics)

        results.append(EvalResult(
            prompt=prompt_text,
            category=category,
            model_name=model_name,
            response=response_text,
            metrics=metrics,
            personality=pscore,
        ))

    return results


def compare_models(
    base_model: str = "qwen2.5:14b",
    finetuned_model: str = "rin-custom",
    prompts: Optional[List[Dict[str, str]]] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare base vs fine-tuned model side-by-side.

    Returns a comparison report dict.
    """
    print(f"\n{'='*60}")
    print(f"  Model Comparison: {base_model} vs {finetuned_model}")
    print(f"{'='*60}\n")

    print(f"Evaluating {base_model}...")
    base_results = evaluate_model(base_model, prompts)

    print(f"\nEvaluating {finetuned_model}...")
    ft_results = evaluate_model(finetuned_model, prompts)

    # Build comparison
    comparisons: List[Dict[str, Any]] = []
    base_scores: List[float] = []
    ft_scores: List[float] = []

    for base_r, ft_r in zip(base_results, ft_results):
        base_scores.append(base_r.personality)
        ft_scores.append(ft_r.personality)
        comparisons.append({
            "prompt": base_r.prompt,
            "category": base_r.category,
            "base": {
                "response": base_r.response,
                "personality": base_r.personality,
                "metrics": base_r.metrics.to_dict() if base_r.metrics else {},
            },
            "finetuned": {
                "response": ft_r.response,
                "personality": ft_r.personality,
                "metrics": ft_r.metrics.to_dict() if ft_r.metrics else {},
            },
            "winner": "finetuned" if ft_r.personality > base_r.personality else (
                "base" if base_r.personality > ft_r.personality else "tie"
            ),
        })

    # Summary
    avg_base = sum(base_scores) / len(base_scores) if base_scores else 0
    avg_ft = sum(ft_scores) / len(ft_scores) if ft_scores else 0
    ft_wins = sum(1 for c in comparisons if c["winner"] == "finetuned")
    base_wins = sum(1 for c in comparisons if c["winner"] == "base")
    ties = sum(1 for c in comparisons if c["winner"] == "tie")

    report = {
        "base_model": base_model,
        "finetuned_model": finetuned_model,
        "total_prompts": len(comparisons),
        "finetuned_wins": ft_wins,
        "base_wins": base_wins,
        "ties": ties,
        "avg_personality_base": round(avg_base, 3),
        "avg_personality_finetuned": round(avg_ft, 3),
        "improvement": round(avg_ft - avg_base, 3),
        "comparisons": comparisons,
    }

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Comparison Summary")
    print(f"{'='*60}")
    print(f"  Base ({base_model}):       avg personality = {avg_base:.3f}")
    print(f"  Fine-tuned ({finetuned_model}): avg personality = {avg_ft:.3f}")
    print(f"  Improvement:             {avg_ft - avg_base:+.3f}")
    print(f"  Fine-tuned wins: {ft_wins}, Base wins: {base_wins}, Ties: {ties}")
    print(f"{'='*60}\n")

    # Print side-by-side for each prompt
    for c in comparisons:
        marker = ""
        if c["winner"] == "finetuned":
            marker = " [FT WINS]"
        elif c["winner"] == "base":
            marker = " [BASE WINS]"
        print(f"  [{c['category']}] {c['prompt']}{marker}")
        print(f"    Base:      {c['base']['response'][:120]}...")
        print(f"    Fine-tuned: {c['finetuned']['response'][:120]}...")
        print()

    # Save report
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Report saved to {output_path}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate and compare Rin models")
    parser.add_argument("--base", default="qwen2.5:14b", help="Base model name")
    parser.add_argument("--finetuned", default="rin-custom", help="Fine-tuned model name")
    parser.add_argument("--prompts", default=None, help="Path to custom test prompts (JSON)")
    parser.add_argument("--output", default="training_data/eval_report.json")
    parser.add_argument("--single", default=None, help="Evaluate a single model only")
    args = parser.parse_args()

    custom_prompts = None
    if args.prompts:
        with open(args.prompts) as f:
            custom_prompts = json.load(f)

    if args.single:
        print(f"\nEvaluating {args.single}...")
        results = evaluate_model(args.single, custom_prompts)
        scores = [r.personality for r in results]
        avg = sum(scores) / len(scores) if scores else 0
        print(f"\nAverage personality score: {avg:.3f}")
        for r in results:
            print(f"  [{r.category}] {r.prompt[:50]}... -> {r.personality:.3f}")
            print(f"    {r.response[:100]}...")
    else:
        compare_models(
            base_model=args.base,
            finetuned_model=args.finetuned,
            prompts=custom_prompts,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
