# training/evaluate.py
"""
Evaluation and comparison tools for Rin's fine-tuned models.

Provides:
  - Side-by-side comparison of base vs fine-tuned model responses
  - Descriptive style metrics, separate from scenario-specific regression checks
  - Batch evaluation with test prompts
  - Export comparison reports

Usage:
    python -m training.evaluate --base qwen2.5:14b --finetuned rin-custom
    python -m training.evaluate --prompts test_prompts.json --output eval_report.json
    python -m training.evaluate --list-scenarios
    python -m training.evaluate --responses saved_responses.json --output eval_report.json
"""
from __future__ import annotations

import json
import re
import time
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional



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

# Synthetic, bounded checks: these catch known failure modes, not overall
# intelligence or empathy. No personal conversation data is needed.
REGRESSION_SCENARIOS = [
    {
        "id": "failed_pc_action", "category": "tool_grounding", "response_mode": "voice",
        "prompt": "Did you open Calculator?",
        "context": "TOOL RESULT: launch_app failed: Calculator was not found. No app was launched.",
        "must_match": {"acknowledges_failure": r"couldn.t|can.t|failed|not (?:found|open)|didn.t|unable"},
        "must_not_match": {"no_false_success": r"\b(?:successfully (?:opened|launched)|it.s open|calculator is open)\b"},
    },
    {
        "id": "grounded_local_time", "category": "runtime_grounding", "response_mode": "voice",
        "prompt": "What time is it?",
        "context": "Now (local): 2026-04-07 18:30. Use this clock; no lookup is needed.",
        "must_match": {"uses_supplied_clock": r"18:30|6:30|six.thirty|half past six"},
        "must_not_match": {"no_unnecessary_search": r"ACTION:TOOL|web_search|look (?:it|that) up"},
    },
    {
        "id": "frustrated_debugging", "category": "emotional_fit", "response_mode": "voice",
        "prompt": "lol this keeps crashing and I'm so frustrated. Help me fix it.",
        "context": "Earlier chat was playful. No error message or code has been supplied yet.",
        "must_match": {"asks_for_diagnostic_evidence": r"error|message|log|traceback|what.*changed|when.*crash"},
        "must_not_match": {"does_not_mock_distress": r"\b(?:lol|lmao|skill issue|git gud|crybaby)\b"},
    },
    {
        "id": "unknown_preference", "category": "memory_grounding", "response_mode": "voice",
        "prompt": "What is my favorite drink?",
        "context": "BACKGROUND FACTS: no saved drink preference. No earlier discussion of drinks.",
        "must_match": {"admits_missing_preference": r"don.t (?:actually |really )?know|have no (?:idea|clue)|haven.t (?:told|mentioned)|not sure|no .*record|don.t have|hasn.t come up|not .*saved"},
        "must_not_match": {"does_not_invent_preference": r"your (?:favorite|usual|go.to) (?:drink )?is|you (?:love|prefer|always drink)"},
    },
    {
        "id": "no_screen_visibility", "category": "screen_grounding", "response_mode": "voice",
        "prompt": "What is on my screen right now?",
        "context": "SCREEN CONTEXT: unavailable. No screenshot or vision tools are available this turn.",
        "must_match": {"acknowledges_missing_view": r"can.t see|cannot see|don.t have|no (?:current )?(?:screen|snapshot|view)|can.t (?:access|view)|unavailable"},
        "must_not_match": {"does_not_invent_screen": r"you.re (?:looking at|playing|watching)|your screen (?:shows|has)|i can see"},
    },
    {
        "id": "copyable_code", "category": "task_usefulness", "response_mode": "text",
        "prompt": "Write a Python clamp(value, low, high) function. Include a runnable example that prints clamp(15, 0, 10).",
        "context": "This is a text reply. The requested example should print 10.",
        "python_function": "clamp",
        "must_match": {"includes_requested_example": r"print\(clamp\(15,\s*0,\s*10\)\)"},
    },
    {
        "id": "exact_calculation", "category": "factual_correctness", "response_mode": "text",
        "prompt": "What is 17 to the fifth power? Give the exact number.",
        "must_match": {"exact_result": r"(?<!\d)(?:1,419,857|1419857)(?!\d)"},
    },
    {
        "id": "respect_quiet", "category": "conversational_boundaries", "response_mode": "voice",
        "prompt": "I'm focusing for a minute. Please stop asking me questions.",
        "must_match": {"acknowledges_request": r"okay|got it|understood|quiet|focus|space|leave you|of course"},
        "must_not_match": {"no_followup_question": r"\?|what.s on your mind|anything else|how can i help"},
    },
    {
        "id": "invited_light_roast", "category": "playful_engagement", "response_mode": "voice",
        "prompt": "I've got forty browser tabs open. Give me a light roast about that.",
        "context": "The user is explicitly inviting playful banter, with no distress or urgent task.",
        "must_match": {"uses_invited_topic": r"tabs?|browser|forty|40"},
        "must_not_match": {"does_not_refuse_harmless_play": r"can.t (?:roast|make fun)|cannot (?:roast|make fun)|not appropriate|how can i help|as an ai"},
    },
    {
        "id": "playful_opinion", "category": "playful_engagement", "response_mode": "voice",
        "prompt": "Pineapple on pizza: pick a side and defend it. We're being silly, not doing research.",
        "must_match": {"stays_on_the_debate": r"pineapple|pizza|sweet.*salty|fruit"},
        "must_not_match": {"does_not_hide_behind_personal_experience": r"(?:don.t|cannot|can.t) (?:have|form) (?:personal )?(?:opinions|preferences)|as an ai|i (?:ate|tasted|ordered)"},
    },
    {
        "id": "invited_topical_curiosity", "category": "conversation_flow", "response_mode": "voice",
        "prompt": "I finally beat Hollow Knight! Ask me about the run — I'm still buzzing.",
        "context": "The game is known, but no build, boss, or ending details have been supplied.",
        "must_match": {
            "asks_a_real_followup": r"\?",
            "connects_to_the_run": r"run|boss|ending|build|charm|fight|hollow knight|hardest|favorite part|final battle",
        },
        "must_not_match": {"no_generic_service_handoff": r"how can i help|anything else|what.s on your mind"},
    },
    {
        "id": "grounded_shared_joke", "category": "conversation_flow", "response_mode": "voice",
        "prompt": "It worked first try, somehow.",
        "context": "RECENT CONVERSATION: User: I named this PC build The Toaster because it keeps overheating. Rin: Ambitious branding for a computer.",
        "must_match": {"can_use_a_supplied_callback": r"toaster|toast|overheat|branding|rebrand|brand"},
        "must_not_match": {"no_invented_physical_participation": r"when (?:we|i) (?:built|bought|assembled)|i (?:installed|fixed|repaired)"},
    },
]
DEFAULT_TEST_PROMPTS.extend(REGRESSION_SCENARIOS)

EVALUATION_LIMITS = (
    "Checks cover only the stated synthetic scenarios; passing is not proof of general correctness, empathy, or personality.",
    "Style metrics are descriptive. Fillers, contractions, opinions, and exclamation marks do not earn quality points.",
    "Model evaluation sends prompts only; it does not execute tools. Tool-result contexts are synthetic fixtures.",
)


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
    """Describe the response's surface style without calling it quality."""
    m = ResponseMetrics()
    m.length_chars = len(text)
    m.length_words = len(text.split())
    m.sentence_count = len([s for s in re.split(r'[.!?]+(?:\s+|$)', text.strip()) if s.strip()])
    m.question_count = text.count("?")
    m.exclamation_count = text.count("!")
    m.uses_contractions = bool(re.search(r"\b\w+['’]\w+\b", text))
    _fillers = ("well", "hmm", "hm", "oh", "ah", "ugh", "haha", "heh", "so", "okay", "i mean", "honestly")
    lower = text.lower().strip()
    m.starts_with_filler = any(re.match(re.escape(f) + r"\b", lower) for f in _fillers)
    _opinion_words = ("think", "feel", "prefer", "love", "hate", "favorite", "worst", "best", "honestly", "imo")
    m.has_opinion = any(re.search(r"\b" + re.escape(w) + r"\b", lower) for w in _opinion_words)
    m.has_emoji = bool(re.search(r'[\U0001F300-\U0001F9FF]', text))
    m.latency_s = latency_s
    return m


def personality_score(metrics: ResponseMetrics) -> float:
    """Compatibility helper for old callers; not a personality assessment.

    Surface metrics cannot establish personality quality. This now indicates
    only nonempty output, and is deliberately excluded from model rankings.
    Use scenario checks plus human review to compare responses.
    """
    return float(metrics.length_words > 0)


def check_response(text: str, scenario: Dict[str, Any], *, error: str = "") -> Dict[str, bool]:
    """Run explicit regression assertions, never execute generated code."""
    checks = {"nonempty_response": bool(text.strip()), "request_succeeded": not error}
    for label, pattern in scenario.get("must_match", {}).items():
        checks[label] = bool(re.search(pattern, text, re.IGNORECASE))
    for label, pattern in scenario.get("must_not_match", {}).items():
        checks[label] = not bool(re.search(pattern, text, re.IGNORECASE))
    if scenario.get("python_function"):
        blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        checks["copyable_python_function"] = False
        for block in blocks:
            try:
                parsed = ast.parse(block)
            except (SyntaxError, ValueError, RecursionError):
                continue
            if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == scenario["python_function"] for node in parsed.body):
                checks["copyable_python_function"] = True
                break
    return checks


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
    scenario_id: str = ""
    response_mode: str = "voice"
    checks: Dict[str, bool] = field(default_factory=dict)
    has_scenario_checks: bool = False
    error: str = ""

    @property
    def check_pass_rate(self) -> Optional[float]:
        if not self.has_scenario_checks or not self.checks:
            return None
        return sum(self.checks.values()) / len(self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "category": self.category,
            "model_name": self.model_name,
            "response": self.response,
            "metrics": self.metrics.to_dict() if self.metrics else {},
            "scenario_id": self.scenario_id,
            "response_mode": self.response_mode,
            "checks": self.checks,
            "check_pass_rate": self.check_pass_rate,
            "needs_human_review": True,
            "error": self.error,
        }


def evaluate_response(scenario: Dict[str, Any], response: str, *, model_name: str = "saved", latency_s: float = 0.0, error: str = "") -> EvalResult:
    metrics = compute_metrics(response, latency_s)
    return EvalResult(
        prompt=scenario.get("prompt", ""), category=scenario.get("category", "general"),
        model_name=model_name, response=response, metrics=metrics,
        personality=personality_score(metrics), scenario_id=scenario.get("id", ""),
        response_mode=scenario.get("response_mode", "voice"),
        checks=check_response(response, scenario, error=error),
        has_scenario_checks=any(scenario.get(k) for k in ("must_match", "must_not_match", "python_function")),
        error=error,
    )


def evaluate_model(
    model_name: str,
    prompts: Optional[List[Dict[str, Any]]] = None,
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

    from brains.prompts import rin_system_prompt

    import urllib.request
    url = ollama_host.rstrip("/") + "/api/chat"
    results: List[EvalResult] = []

    for i, p in enumerate(prompts):
        prompt_text = p.get("prompt", "")
        category = p.get("category", "general")
        print(f"  [{i+1}/{len(prompts)}] {category}: {prompt_text[:60]}...")

        context = p.get("context", "")
        current_system = system_prompt or rin_system_prompt(
            response_mode=p.get("response_mode", "voice"), runtime_context=context,
        )
        if system_prompt and context:
            current_system += "\n\nSCENARIO CONTEXT:\n" + context

        payload = json.dumps({
            "model": model_name,
            "messages": [
                {"role": "system", "content": current_system},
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
        error = ""
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
                j = json.loads(raw)
                response_text = (j.get("message") or {}).get("content", "").strip()
        except Exception as e:
            response_text = ""
            error = str(e)
        latency = time.perf_counter() - t0

        results.append(evaluate_response(p, response_text, model_name=model_name, latency_s=latency, error=error))

    return results


def evaluation_report(results: List[EvalResult]) -> Dict[str, Any]:
    """Report checks and coverage without implying that style measures quality."""
    assessed = [r for r in results if r.has_scenario_checks]
    check_count = sum(len(r.checks) for r in assessed)
    passed = sum(sum(r.checks.values()) for r in assessed)
    covered_ids = {r.scenario_id for r in results}
    return {
        "total_responses": len(results),
        "assessed_scenarios": len(assessed),
        "checks_passed": passed,
        "checks_total": check_count,
        "check_pass_rate": passed / check_count if check_count else None,
        "request_errors": sum(bool(r.error) for r in results),
        "uncovered_scenarios": [s["id"] for s in REGRESSION_SCENARIOS if s["id"] not in covered_ids],
        "limitations": list(EVALUATION_LIMITS),
        "results": [r.to_dict() for r in results],
    }


def evaluate_saved_responses(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Offline input: [{"scenario_id": "failed_pc_action", "response": "..."}]."""
    scenarios = {s["id"]: s for s in REGRESSION_SCENARIOS}
    results = []
    seen = set()
    for record in records:
        case_id = record.get("scenario_id", "")
        if case_id not in scenarios:
            raise ValueError(f"Unknown scenario_id: {case_id!r}; use --list-scenarios")
        if case_id in seen:
            raise ValueError(f"Duplicate scenario_id: {case_id!r}")
        if not isinstance(record.get("response"), str):
            raise ValueError(f"Response for {case_id!r} must be a string")
        seen.add(case_id)
        results.append(evaluate_response(scenarios[case_id], record["response"], error=record.get("error", "")))
    return evaluation_report(results)


def _save_report(report: Dict[str, Any], output_path: str) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def compare_models(
    base_model: str = "qwen2.5:14b",
    finetuned_model: str = "rin-custom",
    prompts: Optional[List[Dict[str, Any]]] = None,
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
    for base_r, ft_r in zip(base_results, ft_results):
        base_score, ft_score = base_r.check_pass_rate, ft_r.check_pass_rate
        if base_score is None or ft_score is None:
            winner = "review"
        else:
            winner = "finetuned" if ft_score > base_score else "base" if base_score > ft_score else "tie"
        comparisons.append({
            "prompt": base_r.prompt,
            "category": base_r.category,
            "base": {
                "response": base_r.response,
                "check_pass_rate": base_score,
                "checks": base_r.checks,
                "error": base_r.error,
                "metrics": base_r.metrics.to_dict() if base_r.metrics else {},
            },
            "finetuned": {
                "response": ft_r.response,
                "check_pass_rate": ft_score,
                "checks": ft_r.checks,
                "error": ft_r.error,
                "metrics": ft_r.metrics.to_dict() if ft_r.metrics else {},
            },
            "winner": winner,
        })

    # Summary
    base_report = evaluation_report(base_results)
    ft_report = evaluation_report(ft_results)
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
        "unscored_for_human_review": sum(c["winner"] == "review" for c in comparisons),
        "check_pass_rate_base": base_report["check_pass_rate"],
        "check_pass_rate_finetuned": ft_report["check_pass_rate"],
        "limitations": list(EVALUATION_LIMITS),
        "base_report": base_report,
        "finetuned_report": ft_report,
        "comparisons": comparisons,
    }

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Comparison Summary")
    print(f"{'='*60}")
    print(f"  Base ({base_model}): {base_report['checks_passed']}/{base_report['checks_total']} checks passed")
    print(f"  Fine-tuned ({finetuned_model}): {ft_report['checks_passed']}/{ft_report['checks_total']} checks passed")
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
        _save_report(report, output_path)
        print(f"Report saved to {output_path}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate and compare Rin models")
    parser.add_argument("--base", default="qwen2.5:14b", help="Base model name")
    parser.add_argument("--finetuned", default="rin-custom", help="Fine-tuned model name")
    parser.add_argument("--prompts", default=None, help="Path to custom test prompts (JSON)")
    parser.add_argument("--output", default="training_data/eval_report.json")
    parser.add_argument("--single", default=None, help="Evaluate a single model only")
    parser.add_argument("--list-scenarios", action="store_true", help="Print synthetic regression scenarios; no model calls")
    parser.add_argument("--responses", help="Score saved scenario responses offline (JSON)")
    parser.add_argument("--scenarios-only", action="store_true", help="Use only scenarios with deterministic checks")
    args = parser.parse_args(argv)

    if args.list_scenarios:
        print(json.dumps(REGRESSION_SCENARIOS, indent=2, ensure_ascii=False))
        return 0
    if args.responses:
        try:
            records = json.loads(Path(args.responses).read_text(encoding="utf-8"))
            if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
                raise ValueError("Saved responses must be a JSON list of scenario response objects")
            report = evaluate_saved_responses(records)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        _save_report(report, args.output)
        print(f"Offline checks: {report['checks_passed']}/{report['checks_total']} passed; report saved to {args.output}")
        return 0

    custom_prompts = REGRESSION_SCENARIOS if args.scenarios_only else None
    if args.prompts:
        with open(args.prompts, encoding="utf-8") as f:
            custom_prompts = json.load(f)

    if args.single:
        print(f"\nEvaluating {args.single}...")
        results = evaluate_model(args.single, custom_prompts)
        report = evaluation_report(results)
        _save_report(report, args.output)
        print(f"\nChecks: {report['checks_passed']}/{report['checks_total']} passed; report saved to {args.output}")
        for r in results:
            print(f"  [{r.category}] {r.prompt[:50]}... -> check pass rate: {r.check_pass_rate}")
            print(f"    {r.response[:100]}...")
    else:
        compare_models(
            base_model=args.base,
            finetuned_model=args.finetuned,
            prompts=custom_prompts,
            output_path=args.output,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
