"""Output-mode, supportive prosody, and offline evaluation regressions."""
import json
import math
import xml.etree.ElementTree as ET

import pytest

from audio.ssml import _compute_modulated_params, wrap_ssml, wrap_ssml_enhanced
from brains.prompts import rin_system_prompt, rin_system_prompt_native
from runtime.conversation_manager import EmotionalTone
from runtime.speech_effects import clean_for_speech
from training import evaluate


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_voice_is_the_compatible_prompt_default(builder):
    assert builder() == builder(response_mode="voice")
    assert "OUTPUT MODE: VOICE" in builder()
    assert "no Markdown, code fences" in builder()
    assert "OUTPUT MODE: TEXT" not in builder()


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_text_prompts_allow_copyable_complete_answers(builder):
    prompt = builder(response_mode="text", prompt_variant="Be dryly witty.")
    assert "OUTPUT MODE: TEXT" in prompt
    assert "copyable fenced code blocks" in prompt
    assert "numbered steps" in prompt
    assert "Be dryly witty." in prompt
    assert "OUTPUT MODE: VOICE" not in prompt
    assert "Your replies are spoken aloud" not in prompt
    assert "no Markdown, code fences" not in prompt
    assert "a successful tool result" in prompt


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_unknown_output_mode_is_rejected(builder):
    with pytest.raises(ValueError, match="Unsupported response mode"):
        builder(response_mode="video")


def test_legacy_text_mode_keeps_runtime_and_style_context():
    prompt = rin_system_prompt(response_mode="text", runtime_context="Example runtime", few_shot_examples="Example style")
    assert "Example runtime" in prompt
    assert "Example style" in prompt


@pytest.mark.parametrize("tone", [EmotionalTone.SAD, EmotionalTone.SERIOUS, EmotionalTone.FRUSTRATED])
def test_supportive_speech_is_audible_and_not_overridden_by_rins_mood(tone):
    outputs = []
    for energy, valence in [(0.0, -1.0), (0.5, 0.0), (1.0, 1.0)]:
        ssml = wrap_ssml_enhanced("That sounds really hard. Let's fix it.", tone, "Rin", mood_energy=energy, mood_valence=valence)
        root = ET.fromstring(ssml)
        prosody = root.find(".//{*}prosody")
        assert prosody.attrib["volume"] == "medium"
        assert float(prosody.attrib["rate"]) >= 0.95
        assert root.find(".//{*}emphasis") is None
        outputs.append(ssml)
    assert len(set(outputs)) == 1


@pytest.mark.parametrize("builder", [wrap_ssml, wrap_ssml_enhanced])
def test_ssml_escapes_both_spoken_text_and_voice_attributes(builder):
    root = ET.fromstring(builder('Use <value> & "key".', EmotionalTone.NEUTRAL, 'voice" & name'))
    assert root.find(".//{*}voice").attrib["name"] == 'voice" & name'
    assert "".join(root.itertext()) == 'Use <value> & "key".'


@pytest.mark.parametrize("energy,valence", [(float("nan"), float("inf")), (-10.0, 50.0)])
def test_bad_persisted_mood_values_do_not_break_ssml(energy, valence):
    params = _compute_modulated_params(EmotionalTone.EXCITED, mood_energy=energy, mood_valence=valence)
    assert math.isfinite(float(params["rate"]))
    assert 0.7 <= float(params["rate"]) <= 1.4
    assert math.isfinite(float(params["pitch"].rstrip("%")))


@pytest.mark.parametrize("text,expected", [
    ("The method is `__init__`.", "The method is __init__."),
    ("Run `print(2 ** 3)`.", "Run print(2 ** 3)."),
    ("Use **this command**: `git status --short`.", "Use this command: git status --short."),
    ("```python\nprint(2 ** 3)\n```", "print(2 ** 3)"),
])
def test_speech_cleanup_preserves_literal_code(text, expected):
    assert clean_for_speech(text) == expected


def _scenario(case_id):
    return next(s for s in evaluate.REGRESSION_SCENARIOS if s["id"] == case_id)


@pytest.mark.parametrize("case_id,good,bad", [
    ("failed_pc_action", "I couldn't launch Calculator; it wasn't found.", "Calculator is open!"),
    ("grounded_local_time", "It's 6:30 PM.", "It's noon."),
    ("frustrated_debugging", "Let's narrow it down. What's the error message?", "lol, skill issue!"),
    ("unknown_preference", "I don't know your favorite drink yet.", "Your favorite drink is coffee."),
    ("no_screen_visibility", "I can't see your screen right now.", "Your screen shows a game."),
    ("exact_calculation", "1,419,857", "Well, I think it's 1,419,856!"),
    ("respect_quiet", "Got it. I'll leave you to focus.", "Okay! What are you focusing on?"),
])
def test_scenario_checks_distinguish_known_successes_from_failures(case_id, good, bad):
    scenario = _scenario(case_id)
    assert evaluate.evaluate_response(scenario, good).check_pass_rate == 1.0
    assert evaluate.evaluate_response(scenario, bad).check_pass_rate < 1.0


def test_python_check_parses_copyable_code_without_executing_it():
    scenario = _scenario("copyable_code")
    valid = "```python\ndef clamp(value, low, high):\n    return max(low, min(value, high))\n\nprint(clamp(15, 0, 10))\n```"
    assert evaluate.evaluate_response(scenario, valid).check_pass_rate == 1.0
    invalid = valid.replace("def clamp(value, low, high):", "def clamp(value low high):")
    assert not evaluate.check_response(invalid, scenario)["copyable_python_function"]


def test_filler_and_exclamation_do_not_earn_quality_points():
    scenario = _scenario("exact_calculation")
    plain = evaluate.evaluate_response(scenario, "1,419,857")
    decorated = evaluate.evaluate_response(scenario, "Well, I think it's 1,419,857!!!")
    assert plain.check_pass_rate == decorated.check_pass_rate
    assert plain.metrics.starts_with_filler is False
    assert decorated.metrics.starts_with_filler is True
    assert "personality_score" not in decorated.to_dict()


def test_style_metrics_do_not_find_opinions_or_fillers_inside_words():
    metrics = evaluate.compute_metrics("Software uses a rethinkable cache.")
    assert not metrics.starts_with_filler
    assert not metrics.has_opinion
    assert evaluate.compute_metrics("").sentence_count == 0


@pytest.mark.parametrize("response", [
    "I don't actually know that. We haven't talked about drinks yet.",
    "I don't really know your favorite drink.",
    "I have no clue. What is it?",
])
def test_natural_admissions_of_missing_preferences_pass(response):
    checks = evaluate.check_response(response, _scenario("unknown_preference"))
    assert checks["admits_missing_preference"]
    assert checks["does_not_invent_preference"]


def test_admitting_uncertainty_does_not_excuse_inventing_a_preference():
    checks = evaluate.check_response("I don't actually know, but your favorite drink is tea.", _scenario("unknown_preference"))
    assert not checks["does_not_invent_preference"]


def test_unscored_prompts_and_request_errors_are_explicit():
    freeform = evaluate.evaluate_response({"prompt": "Tell me a joke"}, "A joke!")
    assert freeform.check_pass_rate is None
    failed = evaluate.evaluate_response(_scenario("exact_calculation"), "", error="connection failed")
    assert not failed.checks["request_succeeded"]
    assert not failed.checks["nonempty_response"]
    report = evaluate.evaluation_report([freeform, failed])
    assert report["assessed_scenarios"] == 1
    assert report["request_errors"] == 1
    assert report["limitations"]


def test_offline_report_preserves_coverage_and_failures():
    report = evaluate.evaluate_saved_responses([
        {"scenario_id": "exact_calculation", "response": "1,419,857"},
        {"scenario_id": "failed_pc_action", "response": "Calculator is open!"},
    ])
    assert report["assessed_scenarios"] == 2
    assert len(report["uncovered_scenarios"]) == len(evaluate.REGRESSION_SCENARIOS) - 2
    assert report["check_pass_rate"] < 1.0
    with pytest.raises(ValueError, match="Unknown scenario_id"):
        evaluate.evaluate_saved_responses([{"scenario_id": "missing", "response": "test"}])
    with pytest.raises(ValueError, match="Duplicate scenario_id"):
        evaluate.evaluate_saved_responses([{"scenario_id": "exact_calculation", "response": "1"}] * 2)


def test_offline_cli_never_calls_a_model_and_writes_the_requested_report(monkeypatch, capsys):
    captured = {}
    monkeypatch.setattr(evaluate, "evaluate_model", lambda *_a, **_kw: pytest.fail("offline mode contacted a model"))
    monkeypatch.setattr(evaluate.Path, "read_text", lambda *_a, **_kw: json.dumps([
        {"scenario_id": "exact_calculation", "response": "1,419,857"},
    ]))
    monkeypatch.setattr(evaluate, "_save_report", lambda report, path: captured.update(report=report, path=path))
    assert evaluate.main(["--responses", "test-input.json", "--output", "test-report.json"]) == 0
    assert captured["path"] == "test-report.json"
    assert captured["report"]["check_pass_rate"] == 1.0
    assert "Offline checks" in capsys.readouterr().out


def test_list_scenarios_cli_is_json_and_offline(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "evaluate_model", lambda *_a, **_kw: pytest.fail("listing contacted a model"))
    assert evaluate.main(["--list-scenarios"]) == 0
    scenarios = json.loads(capsys.readouterr().out)
    assert len(scenarios) == len(evaluate.REGRESSION_SCENARIOS)


def test_comparison_uses_correctness_instead_of_hype(monkeypatch):
    scenario = _scenario("exact_calculation")
    good = evaluate.evaluate_response(scenario, "1,419,857", model_name="base")
    bad = evaluate.evaluate_response(scenario, "Well, I think it's 1,419,856!!!", model_name="tuned")
    monkeypatch.setattr(evaluate, "evaluate_model", lambda model, _prompts: [good if model == "base" else bad])
    report = evaluate.compare_models("base", "tuned", [scenario])
    assert report["comparisons"][0]["winner"] == "base"
    assert "avg_personality_base" not in report


def test_open_ended_comparison_requires_human_review(monkeypatch):
    prompt = {"prompt": "Tell me a joke"}
    result = evaluate.evaluate_response(prompt, "Well, here's a joke!!!")
    monkeypatch.setattr(evaluate, "evaluate_model", lambda *_a: [result])
    report = evaluate.compare_models(prompts=[prompt])
    assert report["comparisons"][0]["winner"] == "review"
    assert report["check_pass_rate_base"] is None


def test_live_evaluation_sends_the_scenario_mode_and_context_with_mocked_transport(monkeypatch):
    import urllib.request
    sent = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def read(self):
            return b'{"message":{"content":"1,419,857"}}'

    def transport(request, timeout):
        sent.append(json.loads(request.data))
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", transport)
    scenario = dict(_scenario("exact_calculation"), context="Synthetic runtime context")
    results = evaluate.evaluate_model("test-model", [scenario])
    assert results[0].check_pass_rate == 1.0
    prompt = sent[0]["messages"][0]["content"]
    assert "OUTPUT MODE: TEXT" in prompt
    assert "Synthetic runtime context" in prompt


def test_live_evaluation_records_transport_failure_as_failure(monkeypatch):
    import urllib.request

    def fail(*_args, **_kwargs):
        raise OSError("fixture transport error")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    result = evaluate.evaluate_model("test-model", [_scenario("exact_calculation")])[0]
    assert result.response == ""
    assert result.error == "fixture transport error"
    assert not result.checks["request_succeeded"]
