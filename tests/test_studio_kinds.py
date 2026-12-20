"""Two kinds of video (stories and tech explainers) and places that stay the same. No model or network."""
import os
import random
import sqlite3
import time
from types import SimpleNamespace

import pytest

from studio import assemble, ideas, learn, model, settings
from studio.pipeline import Studio, next_kind
from studio.store import StudioStore

PORTRAIT, STILL = settings.PORTRAIT_MODEL, settings.STILL_MODEL
EIGHT = {**settings.DEFAULTS, "shots": 4}


def explainer(**extra):
    """What the writer returns for one explainer."""
    return {"series_title": "Same on the Outside", "title": "Why Two USB-C Cables Differ", "logline": "Plug shape is not speed.",
            "style": "Macro realism in slate blue and copper.",
            "characters": [{"name": "Cable A", "look": "one-metre matte charcoal cable with silver tips"},
                           {"name": "Laptop", "look": "slim slate-blue aluminium laptop"}],
            "places": [{"name": "Test Bench", "look": "a narrow slate-blue workbench with a grey rubber mat"}],
            "shots": [{"visual": "Slow push toward Cable A on the mat.", "narration": "Two cables can look the same.", "place": "Test Bench"},
                      {"visual": "A hand slides Cable A into Laptop.", "narration": "The plug shape says nothing about speed.", "place": "Test Bench"},
                      {"visual": "Light sweeps across the empty mat.", "narration": "Charging is a separate limit.", "place": "Test Bench"},
                      {"visual": "A hand lifts Cable A away.", "narration": "Match the cable to the job.", "place": "test bench"}],
            "question": "Which should I explain next?", "options": ["Option 1: Charging speeds", "Monitor support"],
            "hashtags": ["USBC", "Tech", "Cables"],
            "claims": ["USB-C cables that look alike can differ. ([usb.org](https://usb.org/x?utm_source=openai))",
                       "Charging power is rated separately from data speed."],
            "genre": "one thing versus another", "hook": "a common mistake", "look": "macro realism", "ending": "a practical tip",
            **extra}


# ---- learning apart -----------------------------------------------------------------------

def test_explainers_have_their_own_tags_and_learn_only_from_explainers():
    assert set(learn.dimensions("explainer")["genre"]) & set(learn.dimensions("story")["genre"]) == set()
    assert learn.dimensions("something else") is learn.DIMENSIONS
    story = {"id": 1, "state": "scored", "score": 0.9, "attrs": {"genre": "mystery", "look": "claymation"}, "series_id": 1,
             "parent_id": None, "title": "S", "scored_at": 0.0}
    lesson = {"id": 2, "kind": "explainer", "state": "scored", "score": 0.2, "series_id": 2, "parent_id": None, "title": "E",
              "scored_at": 0.0, "attrs": {"genre": "how it works", "look": "claymation"}}
    explainers = learn.record([story, lesson], "explainer")
    assert explainers["genre"]["how it works"]["scored"] == 1 and "mystery" not in explainers["genre"]
    assert explainers["look"]["claymation"]["made"] == 1                     # the story's claymation is not counted here
    assert learn.record([story, lesson])["look"]["claymation"]["mean"] == 0.9
    choice = learn.choose([story, lesson], explore_share=0.0, now=1.0, rng=random.Random(2), kind="explainer")
    assert choice["attrs"]["genre"] in learn.EXPLAINER_DIMENSIONS["genre"] and choice["attrs"]["hook"] in learn.EXPLAINER_DIMENSIONS["hook"]
    rows = learn.summary([story, lesson], "explainer")
    assert rows[0]["kind"] == "explainer" and rows[0]["label"] == "angle" and rows[0]["value"] == "how it works"


def test_with_both_the_two_kinds_are_made_in_turn(tmp_path):
    store = StudioStore(tmp_path)
    assert next_kind(store, {"kind": "explainer"}) == "explainer" and next_kind(store, {"kind": "story"}) == "story"
    made = []
    for _ in range(4):
        kind = next_kind(store, {"kind": "both"})
        made.append(kind)
        store.request(kind=kind)
    assert made == ["story", "explainer", "story", "explainer"]
    assert store.list()[0]["kind"] == "explainer" and store.request(kind="nonsense") and store.list()[0]["kind"] == "story"


def test_a_studio_made_before_explainers_gains_the_kind_without_losing_anything(tmp_path):
    folder = tmp_path / ".rin" / "studio"
    folder.mkdir(parents=True)
    old = sqlite3.connect(folder / "studio.db")
    old.execute("CREATE TABLE episodes (id INTEGER PRIMARY KEY, series_id INTEGER, number INTEGER NOT NULL DEFAULT 1, parent_id INTEGER, "
                "state TEXT NOT NULL, stage TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT '', resume TEXT NOT NULL DEFAULT '', "
                "premise TEXT NOT NULL DEFAULT '', mode TEXT NOT NULL DEFAULT '', why TEXT NOT NULL DEFAULT '', attrs TEXT NOT NULL DEFAULT '{}', "
                "title TEXT NOT NULL DEFAULT '', plan TEXT NOT NULL DEFAULT '{}', video TEXT NOT NULL DEFAULT '', seconds REAL NOT NULL DEFAULT 0, "
                "requested_by TEXT NOT NULL DEFAULT 'you', created_at REAL NOT NULL, updated_at REAL NOT NULL, score REAL, scored_at REAL)")
    old.execute("INSERT INTO episodes (state, title, created_at, updated_at) VALUES ('review', 'The Lighthouse That Breathed', 1, 1)")
    old.commit()
    old.close()
    store = StudioStore(tmp_path)
    assert [(row["title"], row["kind"]) for row in store.list()] == [("The Lighthouse That Breathed", "story")]
    assert store.get(store.request(kind="explainer"))["kind"] == "explainer"


# ---- the explainer script -----------------------------------------------------------------

def test_an_explainer_is_asked_for_facts_it_can_stand_behind_and_pictures_without_writing():
    rules = ideas.EXPLAINER_SYSTEM
    assert "Accuracy is the whole product" in rules and "Never invent a name, date, price or statistic" in rules
    assert "List in 'claims' every factual claim" in rules and "cannot draw diagrams" in rules
    assert "no logos or brand marks in the pictures" in rules and "ONE simple motion" in rules
    shape = ideas.schema(8, "explainer")
    assert shape["properties"]["claims"]["type"] == "array" and "claims" in shape["required"]
    assert shape["properties"]["characters"]["minItems"] == 0 and shape["properties"]["genre"]["enum"][0] == "how it works"
    assert "claims" not in ideas.schema(8)["properties"] and ideas.schema(8)["properties"]["characters"]["minItems"] == 1
    assert ideas.schema(8)["properties"]["shots"]["items"]["required"] == ["visual", "narration", "place"]


def test_the_explainer_brief_carries_your_topic_or_asks_for_one_and_names_the_angle():
    yours = ideas.prompt_for(choice={"attrs": {}}, settings=EIGHT, premise="how TSMC makes chips", kind="explainer")
    assert "Write one explainer as exactly 4 shots" in yours and "asked for this topic: how TSMC makes chips" in yours
    assert "claims: every factual claim" in yours and "which of two related topics to explain next" in yours
    hers = ideas.prompt_for(choice={"attrs": {"genre": "how it is made", "hook": "a surprising number"}}, settings=EIGHT,
                            recent={"titles": ["Why Two USB-C Cables Differ (Plug shape is not speed.)"], "names": []}, kind="explainer")
    assert "Pick one specific technology question" in hers and "angle = how it is made; hook = a surprising number." in hers
    assert "recently explained: Why Two USB-C Cables Differ" in hers and "character names" not in hers


def test_an_explainer_plan_keeps_facts_places_and_tags_and_drops_citation_markup():
    plan = ideas.tidy(explainer(), choice={"attrs": {}}, settings=EIGHT, kind="explainer")
    assert plan["kind"] == "explainer" and plan["attrs"]["genre"] == "one thing versus another"
    assert plan["claims"] == ["USB-C cables that look alike can differ.", "Charging power is rated separately from data speed."]
    assert plan["places"] == [{"name": "Test Bench", "look": "a narrow slate-blue workbench with a grey rubber mat"}]
    assert plan["shots"][0]["place"] == "Test Bench" and plan["options"] == ["Charging speeds", "Monitor support"]
    plan["sources"] = ["https://usb.org/cable_connector"]
    text = ideas.description(plan)
    assert "Sources:\nhttps://usb.org/cable_connector" in text and "the next video follows the vote" in text
    assert "not footage of the real thing" in text and ideas.video_title(plan, 3) == "Why Two USB-C Cables Differ"
    assert "claims" not in ideas.tidy({**explainer(), "genre": "mystery", "hook": "a countdown", "look": "noir", "ending": "twist"},
                                      choice={"attrs": {}}, settings=EIGHT)


def test_a_later_video_in_a_series_is_told_what_was_covered_and_what_viewers_chose():
    first = ideas.tidy(explainer(), choice={"attrs": {}}, settings=EIGHT, kind="explainer")
    series = {"title": "Same on the Outside", "bible": {"style": first["style"], "characters": first["characters"], "places": first["places"]}}
    prompt = ideas.prompt_for(choice={"attrs": first["attrs"]}, settings=EIGHT, series=series, kind="explainer",
                              earlier=[{"number": 1, "title": first["title"], "plan": first}], comments=["2", "2 please", "1"])
    assert "video 2 in the series “Same on the Outside”" in prompt and "Plug shape is not speed." in prompt
    assert "Things already shown: Cable A: one-metre matte charcoal cable" in prompt and "Places already shown: Test Bench" in prompt
    assert "option 1 has 1, option 2 has 2. Explain the topic with more votes" in prompt and "do not repeat" in prompt
    # What the series already drew keeps its saved look; what this video adds joins it.
    again = explainer(characters=[{"name": "cable a", "look": "a bright orange cable"}, {"name": "Monitor", "look": "a 27-inch black monitor"}])
    plan = ideas.tidy(again, choice={"attrs": {}}, settings=EIGHT, series=series, kind="explainer")
    assert plan["characters"] == [{"name": "Cable A", "look": "one-metre matte charcoal cable with silver tips"},
                                  {"name": "Monitor", "look": "a 27-inch black monitor"}]


# ---- places --------------------------------------------------------------------------------

def test_a_shot_knows_its_place_and_says_so_to_the_video_model():
    plan = ideas.tidy(explainer(), choice={"attrs": {}}, settings=EIGHT, kind="explainer")
    assert ideas.place_of(plan, plan["shots"][3])["name"] == "Test Bench"           # named in another case
    assert ideas.place_of(plan, {"visual": "anything", "place": ""})["name"] == "Test Bench"     # the only place there is
    two = {"places": [{"name": "the kitchen", "look": "white tiles"}, {"name": "the yard", "look": "long grass"}]}
    assert ideas.place_of(two, {"visual": "She steps into the yard.", "place": ""})["name"] == "the yard"
    assert ideas.place_of(two, {"visual": "She waits.", "place": "the attic"}) is None
    prompt = ideas.shot_prompt(plan, plan["shots"][1])
    assert "The place is Test Bench: a narrow slate-blue workbench with a grey rubber mat." in prompt and "Cable A is one-metre" in prompt
    frame = ideas.still_prompt(plan, plan["shots"][1], ideas.people_in(plan, plan["shots"][1]), plan["places"][0])
    assert "Cable A is the thing or person in reference picture 1" in frame and "Laptop is the thing or person in reference picture 2" in frame
    assert "Test Bench, the place in reference picture 3, and must be that same place" in frame
    assert "nobody in it" in ideas.place_prompt(plan, plan["places"][0]) and "shown whole and centred" in ideas.portrait_prompt(plan, plan["characters"][0])


class Service:
    def __init__(self):
        self.pictures, self.clips = [], []

    def picture(self, model_id, body):
        self.pictures.append((model_id, body))
        return f"https://cdn/picture{len(self.pictures)}.png"

    def reachable(self, url):
        return True

    def submit(self, model_id, body):
        self.clips.append((model_id, body))
        return {"request_id": f"r{len(self.clips)}", "status_url": "s", "response_url": "r"}

    def collect(self, ticket):
        return f"https://cdn/{ticket['request_id']}.mp4"

    def download(self, url, target):
        target.write_bytes(b"x" * 2048)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "build", lambda work, shots, plan, out, **_: (out.write_bytes(b"v"), {"seconds": 37.0, "narrated": 4})[1])
    settings.save(tmp_path, same_characters=True, kind="explainer", shots=4)
    made = Studio(tmp_path, ask=lambda root, system, prompt, schema: (made.asked.append((system, prompt)), explainer())[1],
                  video=Service(), channel=None, speak=None, tools=("f", "p"), sleep=lambda seconds: None, rng=random.Random(3))
    made.asked = []
    return made


def run(studio):
    for _ in range(100):
        if not studio.step():
            return studio.store.list()[0]
    raise AssertionError("never finished")


def test_an_explainer_is_written_filmed_and_waits_with_its_facts(studio):
    studio.store.request("how USB-C cables differ", kind="explainer")
    row = run(studio)
    assert row["state"] == "review" and row["kind"] == "explainer" and row["plan"]["kind"] == "explainer"
    assert studio.asked[0][0] == ideas.EXPLAINER_SYSTEM and "asked for this topic: how USB-C cables differ" in studio.asked[0][1]
    assert row["plan"]["claims"] and row["why"] == "You gave the topic." and row["attrs"]["look"] == "macro realism"
    bible = studio.store.series(row["series_id"])["bible"]
    assert [place["name"] for place in bible["places"]] == ["Test Bench"]
    assert any(event["text"].startswith("Script written: “Why Two USB-C Cables Differ”") for event in studio.store.events(row["id"]))


def test_every_clip_is_drawn_from_the_same_pictures_of_the_things_and_the_place(studio):
    studio.store.request(kind="explainer")
    row = run(studio)
    service = studio._video()
    drawn = [(model_id, body) for model_id, body in service.pictures if model_id == PORTRAIT]
    frames = [body for model_id, body in service.pictures if model_id == STILL]
    assert len(drawn) == 3 and "Location reference picture" in drawn[2][1]["prompt"] and "Test Bench" in drawn[2][1]["prompt"]
    assert len(frames) == 4                                                        # even the shot with nothing but the place
    assert frames[0]["image_urls"] == ["https://cdn/picture1.png", "https://cdn/picture3.png"]      # Cable A, then the bench
    assert frames[1]["image_urls"] == ["https://cdn/picture1.png", "https://cdn/picture2.png", "https://cdn/picture3.png"]
    assert frames[2]["image_urls"] == ["https://cdn/picture3.png"] and "the place in reference picture 1" in frames[2]["prompt"]
    assert {model_id for model_id, _body in service.clips} == {"fal-ai/veo3.1/lite/image-to-video"}
    bible = studio.store.series(row["series_id"])["bible"]
    assert set(bible["portraits"]) == {"Cable A", "Laptop"} and set(bible["place_pictures"]) == {"Test Bench"}
    assert os.path.basename(bible["place_pictures"]["Test Bench"]["file"]) == "place_Test_Bench.png"
    assert studio.store.spent(episode_id=row["id"]) == pytest.approx(7 * 0.08 + 1.60)


def test_rin_makes_the_chosen_kind_on_her_own(studio):
    settings.save(studio.root, auto=True, kind="both", daily_budget_usd=50, videos_per_day=2)
    run(studio)
    run(studio)
    assert sorted(row["kind"] for row in studio.store.list()) == ["explainer", "story"]


# ---- looking the facts up -----------------------------------------------------------------

class Responses:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.responses = self

    def create(self, **request):
        self.requests.append(dict(request))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class Refused(Exception):
    def __init__(self, text):
        super().__init__(text)
        self.status_code = 400


def researched():
    note = SimpleNamespace(type="url_citation", url="https://usb.org/cable_connector?utm_source=openai")
    search = SimpleNamespace(type="web_search_call", content=None, action=SimpleNamespace(sources=[
        {"url": "https://www.usb.org/guide.pdf#page=4"}, {"url": "https://usb.org/cable_connector"}]))
    message = SimpleNamespace(type="message", action=None, content=[SimpleNamespace(annotations=[note])])
    return SimpleNamespace(output_text='{"title": "T"}', output=[search, message],
                           usage=SimpleNamespace(input_tokens=9000, output_tokens=1500))


def test_a_researched_script_searches_first_and_brings_back_its_sources():
    client = Responses(researched())
    answer, tokens = model.ask_openai("gpt-6.2-sol", "key", "s", "p", ideas.schema(4, "explainer"), client=client, research=True)
    assert client.requests[0]["tools"] == [{"type": "web_search"}] and answer == {"title": "T"}
    assert tokens["sources"] == ["https://www.usb.org/guide.pdf", "https://usb.org/cable_connector"]      # each page once, no tags
    plain = Responses(researched())
    assert "tools" not in (model.ask_openai("m", "key", "s", "p", {"type": "object", "properties": {}}, client=plain), plain.requests[0])[1]


def test_a_model_without_web_search_still_writes_and_simply_has_no_sources():
    client = Responses(Refused("Unknown parameter: 'include[0]'"), Refused("Tool 'web_search' is not supported with this model"),
                       researched())
    _answer, tokens = model.ask_openai("m", "key", "s", "p", {"type": "object", "properties": {}}, client=client, research=True)
    assert [("tools" in request, "include" in request) for request in client.requests] == [(True, True), (True, False), (False, False)]
    assert tokens["sources"] == []
    with pytest.raises(Refused):
        model.ask_openai("m", "key", "s", "p", {"type": "object", "properties": {}}, client=Responses(Refused("schema is invalid")))


def test_only_the_script_itself_is_researched_not_a_later_rewording():
    calls = []

    def cloud(name, key, system, prompt, schema, **options):
        calls.append(options)
        return {}, {"input": 10, "output": 10, "sources": ["https://usb.org/x"] if options.get("research") else []}
    writer = model.Writer("root", "gpt-6.2-sol", key="k", cloud=cloud)
    writer.research = True
    writer("root", "s", "p", {})
    writer("root", "s", "reword", {})
    assert calls == [{"research": True}, {}] and writer.sources == ["https://usb.org/x"]


# ---- the page ------------------------------------------------------------------------------

def test_the_page_lets_you_choose_what_rin_makes_and_shows_the_facts_to_check(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from rin_app import studio as studio_module
    from rin_app.studio import StudioController
    from rin_app.studio_page import StudioPage
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(studio_module.launch, "ensure_worker", lambda root: True)
    monkeypatch.setattr(studio_module.launch, "worker_running", lambda root: False)
    monkeypatch.setattr(studio_module.launch, "stop_now", lambda root: False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    controller = StudioController(tmp_path)

    def settle():
        deadline = time.time() + 5
        while time.time() < deadline and controller._busy:      # a read already under way would bring back old news
            app.processEvents()
            time.sleep(0.01)
        before = id(controller.snapshot())
        controller.refresh()
        while time.time() < deadline and (id(controller.snapshot()) == before or controller._busy):
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    try:
        settle()
        page = StudioPage(controller)
        assert page.kind.currentData() == "story" and "premise" in page.premise.placeholderText()
        page.kind.setCurrentIndex(page.kind.findData("explainer"))
        assert settings.load(tmp_path)["kind"] == "explainer"
        settle()
        assert "how USB-C cables differ" in page.premise.placeholderText()
        page.premise.setText("how LLMs work")
        page.make_button.click()
        row = controller.store.list()[0]
        assert (row["kind"], row["premise"]) == ("explainer", "how LLMs work")
        plan = ideas.tidy(explainer(), choice={"attrs": {}}, settings=EIGHT, kind="explainer")
        controller.store.update(row["id"], state="review", plan=plan, title=plan["title"], attrs=plan["attrs"], video="final.mp4",
                                detail="Finished.")
        settle()
        page.set_tab("needs")
        shown = " ".join(widget.text() for widget in page.findChildren(QtWidgets.QLabel))
        assert "CHECK THESE FACTS BEFORE POSTING" in shown and "•  Charging power is rated separately from data speed." in shown
        assert "No sources were looked up" in shown and "THE SCRIPT" in shown
        page.set_tab("learned")
        groups = [page.learned.item(index, 0).text() for index in range(page.learned.rowCount())]
        assert "Story · genre" in groups and "Explainer · angle" in groups
        assert page.same_box.text() == "Same characters and places in every clip"
    finally:
        controller.shutdown()
