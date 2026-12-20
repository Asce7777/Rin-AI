"""Who writes Rin's stories, and how a line is kept sayable. No model or network is used."""
import random
from types import SimpleNamespace

import pytest

from studio import assemble, ideas, model, settings
from studio.pipeline import Studio

LIMIT = ideas.max_words(8)          # 18 words for an 8-second shot
CUT_OFF = ("Elara pressed her palm against the warm stone, feeling the steady, rhythmic thump of a heart beneath the "
           "lighthouse floor.")


def story(lines=None, **extra):
    lines = lines or [f"Line {index} of the story." for index in range(4)]
    return {"series_title": "The Lighthouse Below", "title": "The Lighthouse That Breathed", "logline": "A keeper and a living tower.",
            "style": "Painterly, teal and amber.",
            "characters": [{"name": "Mara", "look": "a wiry woman of forty with a grey braid"}],
            "shots": [{"visual": f"Shot {index}", "narration": line} for index, line in enumerate(lines)],
            "question": "What should Mara do?", "options": ["Seal it away", "Let it grow"], "hashtags": ["mystery", "story", "tale"],
            "genre": "fantasy", "hook": "a strange object", "look": "painterly illustration", "ending": "cliffhanger", **extra}


# ---- lines that can be said ---------------------------------------------------------------

def test_a_line_slightly_over_the_limit_is_kept_whole_not_cut_mid_sentence():
    assert len(CUT_OFF.split()) == 20 > LIMIT
    assert ideas.fit_line(CUT_OFF, LIMIT) == CUT_OFF          # this is the line that used to end "beneath the."


def test_a_long_line_is_cut_back_to_a_whole_sentence_when_most_of_it_survives():
    line = ("The tower exhaled slowly and the gulls rose from the rail all at once. Then, far below the cellar door, "
            "something answered with a sound like a ship turning over in its sleep.")
    assert ideas.fit_line(line, LIMIT) == "The tower exhaled slowly and the gulls rose from the rail all at once."
    paused = "She counted every step down to the water and found one more than yesterday; nobody had built it and nobody would admit to it."
    assert ideas.fit_line(paused, LIMIT) == "She counted every step down to the water and found one more than yesterday."
    # A first sentence too short to carry the shot is not what the line is cut back to.
    short_start = "She ran. " + " ".join(["and"] * 30)
    assert ideas.fit_line(short_start, LIMIT).endswith("…") and len(ideas.fit_line(short_start, LIMIT).split()) == LIMIT + ideas.SPARE_WORDS
    assert ideas.fit_line("Short and whole.", LIMIT) == "Short and whole."


MUCH_TOO_LONG = ("Elara pressed her palm against the warm stone of the old lighthouse wall, feeling the steady, slow, "
                 "rhythmic thump of a heart somewhere far beneath the floor.")       # 27 words: about three seconds over


def test_a_sentence_a_little_over_is_the_writers_and_is_not_sent_back(tmp_path):
    asked = []

    def ask(root, system, prompt, schema):
        asked.append(system)
        return story(["One.", "Two.", CUT_OFF, "Four."])
    plan = ideas.write(tmp_path, choice={"attrs": {}}, settings=settings.DEFAULTS, ask=ask)
    assert plan["shots"][2]["narration"] == CUT_OFF and asked == [ideas.SYSTEM]      # written once, nothing rewritten


def test_only_a_line_far_too_long_is_sent_back_once_to_be_rewritten(tmp_path):
    asked = []

    def ask(root, system, prompt, schema):
        asked.append((system, prompt))
        if "lines" in schema["properties"]:
            return {"lines": ["Elara pressed her palm to the warm stone and felt a heartbeat beneath it."]}
        return story(["A fine first line.", CUT_OFF, MUCH_TOO_LONG, "A fine last line."])

    plan = ideas.write(tmp_path, choice={"attrs": {}}, settings=settings.DEFAULTS, ask=ask)
    assert len(MUCH_TOO_LONG.split()) == 27 > LIMIT + ideas.KEEP_OVER
    assert plan["shots"][2]["narration"] == "Elara pressed her palm to the warm stone and felt a heartbeat beneath it."
    assert plan["shots"][1]["narration"] == CUT_OFF and len(asked) == 2
    assert asked[1][0] == ideas.SHORTEN_SYSTEM and f"at most {LIMIT} words" in asked[1][1] and "1. Elara pressed" in asked[1][1]
    assert "A fine first line." not in asked[1][1] and "lighthouse floor." not in asked[1][1]     # only that one line


def test_a_failed_rewrite_never_leaves_a_line_ending_mid_phrase_silently(tmp_path):
    def ask(root, system, prompt, schema):
        if "lines" in schema["properties"]:
            return {"lines": []}
        return story(["One.", "Two.", MUCH_TOO_LONG, "Four."])
    line = ideas.write(tmp_path, choice={"attrs": {}}, settings=settings.DEFAULTS, ask=ask)["shots"][2]["narration"]
    assert line.endswith("…") and len(line.split()) == LIMIT + ideas.SPARE_WORDS      # cut, and visibly so


def test_the_editor_gives_a_longer_line_the_time_it_needs():
    info = {"seconds": 8.0, "audio": True, "width": 720, "height": 1280}
    _command, length = assemble.segment_command("ffmpeg", "clip.mp4", info, "out.mp4", narration="voice.wav",
                                                narration_seconds=9.1)
    assert length == pytest.approx(9.75)                       # the last frame is held until she has finished


# ---- staying away from the last stories ---------------------------------------------------

def test_a_new_story_is_told_which_titles_and_names_were_just_used():
    episodes = [{"state": "review", "title": "The Lighthouse That Breathed",
                 "plan": {"title": "The Lighthouse That Breathed", "shots": [{}], "characters": [{"name": "Elara"}]}},
                {"state": "discarded", "title": "Thrown Away", "plan": {"title": "Thrown Away", "shots": [{}],
                                                                        "characters": [{"name": "Nobody"}]}},
                {"state": "queued", "title": "", "plan": {}},
                {"state": "scored", "title": "Two Letters, One Jar",
                 "plan": {"title": "Two Letters, One Jar", "shots": [{}], "characters": [{"name": "Milo"}, {"name": "Elara"}]}}]
    episodes[0]["plan"]["logline"] = "A keeper finds her lighthouse is alive."
    recent = ideas.recent_stories(episodes)
    assert recent == {"titles": ["The Lighthouse That Breathed (A keeper finds her lighthouse is alive.)", "Two Letters, One Jar"],
                      "names": ["Elara", "Milo"]}
    prompt = ideas.prompt_for(choice={"attrs": {}}, settings=settings.DEFAULTS, recent=recent)
    assert "The Lighthouse That Breathed (A keeper finds her lighthouse is alive.)" in prompt
    assert "another place, another kind of person" in prompt and "do not reuse these character names: Elara, Milo." in prompt
    assert "Never end a line mid-sentence" in prompt
    assert "recent stories" not in ideas.prompt_for(choice={"attrs": {}}, settings=settings.DEFAULTS, recent={"titles": [], "names": []})


# ---- the cloud writer and its way out -----------------------------------------------------

class Responses:
    """Stands in for the OpenAI client: answers from a script and remembers the requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.responses = self

    def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(output_text=reply, usage=SimpleNamespace(input_tokens=1500, output_tokens=2000))


class Refused(Exception):
    def __init__(self, status, text):
        super().__init__(text)
        self.status_code = status


def test_the_cloud_writer_is_asked_for_exactly_the_story_shape():
    client = Responses('{"title": "T"}')
    answer, tokens = model.ask_openai("gpt-6.2-astra", "key", "system text", "prompt text", ideas.schema(4), client=client)
    request = client.requests[0]
    assert answer == {"title": "T"} and tokens == {"input": 1500, "output": 2000, "sources": []}
    assert request["model"] == "gpt-6.2-astra" and request["store"] is False
    assert request["input"] == [{"role": "system", "content": "system text"}, {"role": "user", "content": "prompt text"}]
    shape = request["text"]["format"]
    assert shape["type"] == "json_schema" and shape["strict"] is True
    assert shape["schema"]["additionalProperties"] is False and set(shape["schema"]["required"]) == set(shape["schema"]["properties"])
    shots = shape["schema"]["properties"]["shots"]
    assert "minItems" not in shots and shots["items"]["additionalProperties"] is False and shots["items"]["required"] == ["visual", "narration", "place"]
    assert ideas.schema(4)["properties"]["shots"]["minItems"] == 4       # the original is not changed


def test_a_model_that_takes_no_effort_level_is_asked_again_without_one():
    client = Responses(Refused(400, "Unsupported parameter: 'reasoning.effort'"), '{"ok": true}')
    answer, _tokens = model.ask_openai("some-model", "key", "s", "p", {"type": "object", "properties": {}}, client=client)
    assert answer == {"ok": True} and "reasoning" in client.requests[0] and "reasoning" not in client.requests[1]
    with pytest.raises(Refused):
        model.ask_openai("some-model", "key", "s", "p", {"type": "object", "properties": {}}, client=Responses(Refused(401, "bad key")))


def writer(choice, *, cloud, local=None, key="sk-secret"):
    notes = []
    made = model.Writer("root", choice, key=key, note=notes.append, cloud=cloud,
                        local=local or (lambda root, system, prompt, schema: {"by": "local"}))
    return made, notes


def test_the_chosen_cloud_model_writes_and_its_cost_is_known():
    made, notes = writer("gpt-6.2-astra", cloud=lambda name, key, system, prompt, schema: ({"by": name}, {"input": 1500, "output": 2000}))
    assert made("root", "s", "p", {}) == {"by": "gpt-6.2-astra"} and notes == []
    assert made.used == "GPT-6.2 Astra" and made.cost == pytest.approx(1500 * 8 / 1e6 + 2000 * 40 / 1e6)     # about 9 cents
    cheap, _ = writer("gpt-6.2-sol", cloud=lambda *args: ({}, {"input": 1500, "output": 2000}))
    cheap("root", "s", "p", {})
    assert cheap.cost == pytest.approx(0.023)
    unknown, _ = writer("gpt-9-future", cloud=lambda *args: ({}, {"input": 1500, "output": 2000}))
    unknown("root", "s", "p", {})
    assert unknown.used == "gpt-9-future" and unknown.cost == 0       # no listed price: nothing is invented


@pytest.mark.parametrize("problem, said", [
    (Refused(429, "You exceeded your current quota, please check your plan and billing details."), "out of credit"),
    (Refused(401, "Incorrect API key provided: sk-secret"), "did not accept the key"),
    (Refused(404, "The model does not exist"), "does not offer that model"),
    (ConnectionError("offline sk-secret"), "ConnectionError"),
])
def test_when_the_cloud_model_cannot_write_the_local_one_does_and_the_reason_is_recorded(problem, said):
    def cloud(*args):
        raise problem
    made, notes = writer("gpt-6.2-astra", cloud=cloud)
    assert made("root", "s", "p", {}) == {"by": "local"} and made.used == "Rin's local model" and made.cost == 0
    assert len(notes) == 1 and said in notes[0] and "Rin's local model wrote it" in notes[0] and "sk-secret" not in notes[0]
    made("root", "s", "p", {})
    assert len(notes) == 1                                      # it does not try the cloud again for the same story


def test_without_a_key_the_local_model_writes_and_says_why():
    made, notes = writer("gpt-6.2-astra", key="", cloud=lambda *args: pytest.fail("no key, no call"))
    assert made("root", "s", "p", {}) == {"by": "local"} and "no OPENAI_API_KEY" in notes[0]
    local_only, notes = writer("local", cloud=lambda *args: pytest.fail("local was chosen"))
    assert local_only("root", "s", "p", {}) == {"by": "local"} and notes == [] and local_only.used == "Rin's local model"


def test_the_writer_choice_is_saved_and_cleaned(tmp_path):
    assert settings.load(tmp_path)["writer"] == "local"
    assert settings.save(tmp_path, writer="gpt-6.2-astra")["writer"] == "gpt-6.2-astra"
    assert settings.save(tmp_path, writer="not a model; rm -rf")["writer"] == "local"
    assert set(settings.WRITERS) >= {"local", "gpt-6.2-astra", "gpt-6.2-sol"}


def test_a_cloud_written_story_is_charged_to_the_day_and_named_in_the_history(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.delenv("FAL_KEY", raising=False)
    settings.save(tmp_path, writer="gpt-6.2-astra")
    monkeypatch.setattr(model, "ask_openai", None)             # the pipeline must go through Writer's injected call
    calls = []

    def cloud(name, key, system, prompt, schema):
        calls.append(name)
        return story(), {"input": 1500, "output": 2000}
    monkeypatch.setattr(model.Writer, "__init__", _with_cloud(model.Writer.__init__, cloud))
    studio = Studio(tmp_path, channel=None, speak=None, tools=("f", "p"), rng=random.Random(1))
    episode_id = studio.store.request()
    while studio.step():
        pass
    row = studio.store.get(episode_id)
    assert calls == ["gpt-6.2-astra"] and row["state"] == "waiting" and row["stage"] == "video_key"
    assert studio.store.spent(episode_id=episode_id) == pytest.approx(0.092)
    assert any("Story written by GPT-6.2 Astra" in event["text"] for event in studio.store.events(episode_id))


def _with_cloud(original, cloud):
    def init(self, root, choice, **kwargs):
        original(self, root, choice, **{**kwargs, "cloud": cloud})
    return init


# ---- the local model at a bad moment ------------------------------------------------------

class Ollama:
    """Stands in for Ollama's HTTP endpoint: fails to load the model a set number of times, then answers."""

    def __init__(self, failures, status=500):
        self.failures, self.status, self.calls = failures, status, 0

    def __call__(self, request, timeout=None):
        import io
        import json
        from urllib.error import HTTPError
        self.calls += 1
        if self.calls <= self.failures:
            raise HTTPError(request.full_url, self.status, "llama-server process has terminated", {}, io.BytesIO(b""))
        return io.BytesIO(json.dumps({"message": {"content": json.dumps({"title": "T"})}}).encode())


@pytest.fixture
def local(monkeypatch):
    waits = []
    monkeypatch.setattr(model, "_model_settings", lambda root: ("http://127.0.0.1:11434", "qwen-test"))
    monkeypatch.setattr(model.time, "sleep", waits.append)
    return waits


def test_a_model_that_fails_to_load_right_after_startup_is_given_time_and_tried_again(local, monkeypatch):
    server = Ollama(failures=1)
    monkeypatch.setattr(model, "urlopen", server)
    assert model.ask("root", "s", "p", {}) == {"title": "T"} and server.calls == 2 and local == [8]
    slower = Ollama(failures=2)
    monkeypatch.setattr(model, "urlopen", slower)
    assert model.ask("root", "s", "p", {}) == {"title": "T"} and slower.calls == 3 and local == [8, 8, 20]


def test_a_model_that_keeps_failing_says_it_is_temporary_and_a_missing_one_says_so(local, monkeypatch):
    monkeypatch.setattr(model, "urlopen", Ollama(failures=9))
    with pytest.raises(model.ModelUnavailable, match="usually temporary: press Try again") as caught:
        model.ask("root", "s", "p", {})
    assert "installed" not in str(caught.value)
    missing = Ollama(failures=9, status=404)
    monkeypatch.setattr(model, "urlopen", missing)
    with pytest.raises(model.ModelUnavailable, match="Check that the model 'qwen-test' is installed"):
        model.ask("root", "s", "p", {})
    assert missing.calls == 1                                   # nothing to wait for
