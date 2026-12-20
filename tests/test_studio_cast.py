"""Keeping a character the same person in every clip, and briefs that ask for one story. No network."""
import os
import random
import time

import pytest

from studio import assemble, ideas, learn, settings
from studio.pipeline import Studio
from studio.video import FalClient, VideoError, as_data_uri, payload, picture_body

PORTRAIT, STILL = settings.PORTRAIT_MODEL, settings.STILL_MODEL
FROM_PICTURE = "fal-ai/veo3.1/lite/image-to-video"


def story(visuals=None):
    visuals = visuals or ["Mara smooths a coat at the folding table.", "Mara looks toward the door.",
                          "A spool of blue thread sits on the folding table.", "Oren turns toward the front window."]
    return {"series_title": "After the Spin Cycle", "title": "The Folding Table's Secret", "logline": "A mender is found out.",
            "style": "Cinematic realism in amber and teal.",
            "characters": [{"name": "Mara", "look": "32 years old, medium brown skin, heart-shaped face, black curls"},
                           {"name": "Oren", "look": "56 years old, light olive skin, square face, grey hair"}],
            "shots": [{"visual": visual, "narration": f"Line {index}."} for index, visual in enumerate(visuals)],
            "question": "What should Mara do?", "options": ["Take the window", "Stay anonymous"], "hashtags": ["a", "b", "c"],
            "genre": "cozy slice of life", "hook": "a secret revealed", "look": "cinematic realism", "ending": "cliffhanger"}


class Service:
    """Stands in for fal.ai: draws pictures at once, has clips ready on the first check, remembers every request."""

    def __init__(self):
        self.pictures, self.clips, self.refuse, self.gone = [], [], set(), set()

    def picture(self, model, body):
        if model in self.refuse or any(word in body["prompt"] for word in self.refuse):
            raise VideoError("fal.ai refused the clip: flagged")
        self.pictures.append((model, body))
        return f"https://cdn/picture{len(self.pictures)}.png"

    def reachable(self, url):
        return url not in self.gone

    def submit(self, model, body):
        self.clips.append((model, body))
        return {"request_id": f"r{len(self.clips)}", "status_url": "s", "response_url": "r"}

    def collect(self, ticket):
        return f"https://cdn/{ticket['request_id']}.mp4"

    def download(self, url, target):
        target.write_bytes(b"x" * 2048)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "build", lambda work, shots, plan, out, **_: (out.write_bytes(b"v"), {"seconds": 35.0, "narrated": 4})[1])
    settings.save(tmp_path, same_characters=True)
    return Studio(tmp_path, ask=lambda root, system, prompt, schema: story(), video=Service(), channel=None, speak=None,
                  tools=("f", "p"), sleep=lambda seconds: None, rng=random.Random(3))


def run(studio):
    for _ in range(100):
        if not studio.step():
            return studio.store.list()[0]
    raise AssertionError("never finished")


def test_each_character_is_drawn_once_and_every_clip_with_them_starts_from_that_picture(studio):
    studio.store.request()
    row = run(studio)
    service = studio._video()
    portraits = [body for model, body in service.pictures if model == PORTRAIT]
    frames = [body for model, body in service.pictures if model == STILL]
    assert row["state"] == "review" and len(portraits) == 2 and len(frames) == 3      # shot 3 shows nobody
    assert "Mara: 32 years old, medium brown skin" in portraits[0]["prompt"] and "image_urls" not in portraits[0]
    assert portraits[0]["aspect_ratio"] == "9:16" and "whole body" in portraits[0]["prompt"]
    # The frame for a shot is drawn from the pictures of exactly the people in it.
    assert frames[0]["image_urls"] == ["https://cdn/picture1.png"] and "Mara is the person in reference picture 1" in frames[0]["prompt"]
    assert frames[2]["image_urls"] == ["https://cdn/picture2.png"] and "Oren is the person in reference picture 1" in frames[2]["prompt"]
    models = [model for model, _body in service.clips]
    assert models == [FROM_PICTURE, FROM_PICTURE, "fal-ai/veo3.1/lite", FROM_PICTURE]
    assert service.clips[0][1]["image_url"] == "https://cdn/picture3.png" and "image_url" not in service.clips[2][1]
    assert service.clips[0][1]["duration"] == "8s" and service.clips[0][1]["aspect_ratio"] == "9:16"
    # 2 portraits + 3 frames at 8 cents, 4 clips at 40 cents
    assert studio.store.spent(episode_id=row["id"]) == pytest.approx(5 * 0.08 + 1.60)
    saved = studio.store.series(row["series_id"])["bible"]["portraits"]
    assert saved["Mara"]["url"] == "https://cdn/picture1.png" and os.path.isfile(saved["Mara"]["file"])
    assert any("3 of them starting from a picture drawn from the reference pictures" in event["text"] for event in studio.store.events(row["id"]))


def test_a_later_part_reuses_the_same_pictures_so_the_people_do_not_change(studio):
    studio.store.request()
    first = run(studio)
    service = studio._video()
    service.pictures.clear()
    service.gone.add("https://cdn/picture1.png")                  # Mara's picture has expired on the service
    plan = first["plan"]
    episode_id = studio.store.request()
    studio.store.update(episode_id, series_id=first["series_id"], number=2, plan=plan, title="Part 2", state="filming")
    studio.store.save_shots(episode_id, [{"prompt": "p", "narration": "n"} for _ in plan["shots"]])
    run(studio)
    assert [model for model, _body in service.pictures] == [STILL, STILL, STILL]         # nobody is drawn again
    mara = service.pictures[0][1]["image_urls"][0]
    assert mara.startswith("data:image/png;base64,")                                     # her saved picture is sent instead
    assert service.pictures[2][1]["image_urls"] == ["https://cdn/picture2.png"]


def test_a_frame_that_cannot_be_drawn_costs_nothing_and_that_clip_is_filmed_from_words(studio):
    service = studio._video()
    service.refuse.add("looks toward the door")
    studio.store.request()
    row = run(studio)
    assert row["state"] == "review"
    assert [model for model, _body in service.clips] == [FROM_PICTURE, "fal-ai/veo3.1/lite", "fal-ai/veo3.1/lite", FROM_PICTURE]
    assert studio.store.spent(episode_id=row["id"]) == pytest.approx(4 * 0.08 + 1.60)
    assert any("1 opening frame could not be drawn" in event["text"] and "filmed from the written description" in event["text"]
               for event in studio.store.events(row["id"]))


def test_when_the_characters_cannot_be_drawn_the_video_is_still_made_the_old_way(studio):
    service = studio._video()
    service.refuse.add(PORTRAIT)
    studio.store.request()
    row = run(studio)
    assert row["state"] == "review" and service.pictures == []
    assert {model for model, _body in service.clips} == {"fal-ai/veo3.1/lite"}
    assert studio.store.spent(episode_id=row["id"]) == pytest.approx(1.60)
    assert any("reference pictures could not be drawn" in event["text"] for event in studio.store.events(row["id"]))


def test_try_again_after_a_failed_clip_does_not_draw_or_pay_for_its_frame_twice(studio):
    service = studio._video()
    fail = {"on": True}
    real = service.collect

    def collect(ticket):
        if fail["on"] and ticket["request_id"] == "r2":
            raise VideoError("content_policy_violation")
        return real(ticket)
    service.collect = collect
    studio.store.request()
    row = run(studio)
    assert row["state"] == "failed" and len(service.pictures) == 5
    fail["on"] = False
    studio.store.move(row["id"], row["resume"], "Trying again.")
    row = run(studio)
    assert row["state"] == "review" and len(service.pictures) == 5 and len(service.clips) == 5
    assert service.clips[4] == service.clips[1]                                # the same frame, sent again
    assert studio.store.spent(episode_id=row["id"]) == pytest.approx(5 * 0.08 + 1.60)


def test_the_choice_is_off_unless_you_turn_it_on_and_its_cost_is_counted(tmp_path, studio):
    assert settings.DEFAULTS["same_characters"] is False
    off, on = dict(settings.DEFAULTS), {**settings.DEFAULTS, "same_characters": True}
    assert settings.video_cost(off) == pytest.approx(1.60) and settings.video_cost(on) == pytest.approx(2.08)
    assert not settings.keeps_characters({**on, "model": "fal-ai/pixverse/v6/text-to-video"})       # no picture endpoint listed
    assert settings.video_cost({**on, "model": "someone/new", "usd_per_second": 0.05}) == pytest.approx(1.60)
    settings.save(studio.root, daily_budget_usd=1.80)             # enough for the clips, not for the clips and their frames
    studio.store.request()
    row = run(studio)
    assert row["state"] == "waiting" and row["stage"] == "budget" and "$1.92 needed" in row["detail"]
    assert studio._video().pictures == [] and studio._video().clips == []


def test_without_the_choice_nothing_is_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "build", lambda work, shots, plan, out, **_: (out.write_bytes(b"v"), {"seconds": 35.0, "narrated": 4})[1])
    made = Studio(tmp_path, ask=lambda *args: story(), video=Service(), channel=None, speak=None, tools=("f", "p"),
                  sleep=lambda seconds: None)
    made.store.request()
    run(made)
    assert made._video().pictures == [] and {model for model, _body in made._video().clips} == {"fal-ai/veo3.1/lite"}


# ---- the service client -------------------------------------------------------------------

class Reply:
    def __init__(self, status=200, body=None):
        self.status_code, self._body, self.headers = status, body, {}

    def json(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Web:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return self.replies.pop(0)

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return self.replies.pop(0)


def test_a_picture_is_asked_for_waited_for_and_its_address_returned(tmp_path):
    web = Web(Reply(200, {"request_id": "p1", "status_url": "https://queue/p1/status", "response_url": "https://queue/p1"}),
              Reply(202, {"status": "IN_PROGRESS"}), Reply(200, {"status": "COMPLETED"}),
              Reply(200, {"images": [{"url": "https://v3b.fal.media/files/a.png", "width": 768, "height": 1376}], "description": ""}),
              Reply(200), Reply(404))
    client = FalClient("key", http=web)
    waits = []
    body = picture_body("Mara at the table", ["https://cdn/mara.png"])
    assert body == {"prompt": "Mara at the table", "aspect_ratio": "9:16", "num_images": 1, "image_urls": ["https://cdn/mara.png"]}
    assert client.picture(STILL, body, sleep=waits.append) == "https://v3b.fal.media/files/a.png" and waits == [2.0]
    assert web.calls[0][1] == "https://queue.fal.run/fal-ai/nano-banana-2/edit" and web.calls[0][2]["json"] == body
    assert client.reachable("https://v3b.fal.media/files/a.png") and not client.reachable("https://v3b.fal.media/files/gone.png")
    clock = iter([0.0, 500.0])
    slow = FalClient("key", http=Web(Reply(200, {"request_id": "p", "status_url": "s", "response_url": "r"}), Reply(202, {})))
    with pytest.raises(VideoError, match="too long to draw"):
        slow.picture(PORTRAIT, picture_body("x"), sleep=lambda seconds: None, clock=lambda: next(clock))


def test_a_clip_from_a_picture_keeps_the_models_own_request_shape(tmp_path):
    body = payload("fal-ai/veo3.1/lite", "she turns", settings.DEFAULTS, image_url="https://cdn/frame.png")
    assert body["image_url"] == "https://cdn/frame.png" and body["duration"] == "8s" and body["generate_audio"] is True
    assert "image_url" not in payload("fal-ai/veo3.1/lite", "she turns", settings.DEFAULTS)
    picture = tmp_path / "mara.jpg"
    picture.write_bytes(b"\xff\xd8 not really a jpeg")
    assert as_data_uri(picture).startswith("data:image/jpeg;base64,/9gg")


# ---- one story, not two -------------------------------------------------------------------

def test_tags_that_pull_against_the_genre_are_never_paired_with_it():
    for seed in range(400):
        rng = random.Random(seed)
        made = [{"id": n, "state": "scored", "score": rng.random(), "series_id": n, "parent_id": None, "title": "t",
                 "scored_at": 0.0, "attrs": {d: rng.choice(v) for d, v in learn.DIMENSIONS.items()}} for n in range(rng.randrange(0, 9))]
        for explore in (0.0, 1.0):
            attrs = learn.choose(made, explore_share=explore, now=time.time() + 40 * 86400, rng=rng)["attrs"]
            assert all(learn.fits(attrs["genre"], dimension, attrs[dimension]) for dimension in ("hook", "look", "ending")), attrs
    assert not learn.fits("cozy slice of life", "hook", "cold open in danger") and not learn.fits("cozy slice of life", "look", "noir")
    assert learn.fits("mystery", "hook", "cold open in danger") and learn.fits("eerie", "look", "noir")


def test_the_writer_is_told_how_to_make_one_story_the_video_model_can_film():
    rules = ideas.SYSTEM
    assert "hears only your narration lines" in rules and "pays off the opening" in rules
    assert "Name a character once" in rules and "Never put it in a narration line" in rules
    assert "ONE simple action" in rules and "No falls, jumps, throws" in rules
    assert "do not repeat them" in rules and "do not mention seconds, aspect ratio" in rules
    prompt = ideas.prompt_for(choice={"attrs": {"genre": "mystery", "hook": "a countdown"}}, settings=settings.DEFAULTS)
    assert "make them feel like they belong to one story: genre = mystery; hook = a countdown." in prompt
    assert "age, skin tone, face shape, hair, build, clothing with colours" in prompt and "one or two named characters" in prompt
