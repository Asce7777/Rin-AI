"""The Studio page and its controller, with real Qt controls and no worker, model or network."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PySide6.QtCore")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from rin_app import studio as studio_module
from rin_app.studio import StudioController
from rin_app.studio_page import StudioPage
from studio import settings, youtube
from studio.store import StudioStore


@pytest.fixture(scope="module")
def app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.fixture
def controller(app, tmp_path, monkeypatch):
    """A real controller on an empty studio; starting the worker is recorded, never done."""
    kicks = []
    monkeypatch.setattr(studio_module.launch, "ensure_worker", lambda root: kicks.append(root) or True)
    monkeypatch.setattr(studio_module.launch, "worker_running", lambda root: False)
    monkeypatch.setattr(studio_module.launch, "stop_now", lambda root: False)
    for name in ("FAL_KEY", "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    made = StudioController(tmp_path)
    made.kicks = kicks
    made.notices = []
    made.notice.connect(lambda tone, text: made.notices.append((tone, text)))
    yield made
    made.shutdown()


def settle(app, controller, seconds=5.0):
    """Wait for the controller's background read to arrive."""
    deadline = time.time() + seconds
    while time.time() < deadline and controller._busy:          # a read already under way would bring back old news
        app.processEvents()
        time.sleep(0.01)
    before = id(controller.snapshot())
    controller.refresh()
    while time.time() < deadline and (id(controller.snapshot()) == before or controller._busy):
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert controller.snapshot(), "the studio snapshot never arrived"
    return controller.snapshot()


def plan():
    return {"title": "The Stairs Nobody Mentioned", "logline": "A keeper finds a staircase.", "series_title": "Below",
            "shots": [{"visual": "v", "narration": f"Line {index}."} for index in range(4)],
            "question": "What should Mara do?", "options": ["Open the door", "Follow the light"], "hashtags": []}


def finished(store, state="review", **extra):
    episode_id = store.request()
    store.update(episode_id, state=state, title="The Stairs Nobody Mentioned", plan=plan(), detail="Finished (35 seconds).",
                 video=str(store.root / "final.mp4"), attrs={"genre": "mystery"}, mode="explore", why="Trying a new mix.", **extra)
    return episode_id


def test_opening_the_studio_starts_nothing_and_says_what_is_missing(app, controller):
    snapshot = settle(app, controller)
    assert controller.kicks == [] and snapshot["episodes"] == [] and snapshot["due"] is False
    assert snapshot["settings"]["auto"] is False and snapshot["video_cost"] == pytest.approx(1.6)
    assert "video_key" in [item["key"] for item in snapshot["setup"]]
    page = StudioPage(controller)
    assert not page.banner.isHidden() and "fal.ai key" in page.banner_text.text()
    assert page.connect_button.text() == "Connect YouTube" and not page.connect_button.isEnabled()   # no Google client yet
    assert "about $1.60" in page.money.text() and not page.auto_box.isChecked() and page.ask_box.isChecked()


def test_make_a_video_queues_it_with_the_premise_and_starts_the_worker(app, controller):
    settle(app, controller)
    page = StudioPage(controller)
    page.premise.setText("  a lighthouse with a basement  ")
    page.make_button.click()
    rows = controller.store.list()
    assert [(row["state"], row["premise"]) for row in rows] == [("queued", "a lighthouse with a basement")]
    assert len(controller.kicks) == 1 and page.premise.text() == "" and page._tab == "works"
    assert controller.notices[-1][0] == "good" and "wait here for you" in controller.notices[-1][1]
    settle(app, controller)
    assert page.table.rowCount() == 1 and "lighthouse" in page.table.item(0, 0).text()
    assert page.table.item(0, 1).text() == "Waiting to start"


def test_a_finished_video_is_posted_only_when_you_press_post(app, controller, monkeypatch):
    youtube._store(controller.root, {"refresh_token": "r", "channel": {"id": "UC1", "title": "Rin Tells Stories"}})
    episode_id = finished(controller.store)
    settle(app, controller)
    page = StudioPage(controller)
    assert page._tab == "needs" and page.table.rowCount() == 1 and controller.kicks == []
    buttons = {widget.text(): widget for widget in page.findChildren(QtWidgets.QPushButton)}
    assert "Watch it" in buttons and "Discard" in buttons
    buttons["Post to Rin Tells Stories (public)"].click()
    assert controller.store.get(episode_id)["state"] == "approved" and len(controller.kicks) == 1
    assert controller.approve(episode_id) is False            # a second press does nothing


def test_discarding_a_filmed_video_asks_first(app, controller):
    episode_id = finished(controller.store)
    settle(app, controller)
    page = StudioPage(controller)
    answers = iter([False, True])
    page._confirm = lambda *args: next(answers)
    page._discard(page._rows[0])
    assert controller.store.get(episode_id)["state"] == "review"
    page._discard(page._rows[0])
    assert controller.store.get(episode_id)["state"] == "discarded"
    posted = finished(controller.store, state="posted")
    assert controller.discard(posted) is False and controller.store.get(posted)["state"] == "posted"


def test_try_again_resumes_from_the_step_that_stopped(app, controller):
    episode_id = finished(controller.store, state="failed", resume="filming")
    rejected = finished(controller.store, state="failed", resume="")
    settle(app, controller)
    page = StudioPage(controller)
    page.table.selectRow([row["id"] for row in page._rows].index(episode_id))
    next(widget for widget in page.findChildren(QtWidgets.QPushButton) if widget.text() == "Try again").click()
    assert controller.store.get(episode_id)["state"] == "filming" and len(controller.kicks) == 1
    assert controller.retry(rejected) is False                # nothing to resume: YouTube rejected it


def test_letting_rin_work_alone_or_post_alone_needs_a_yes(app, controller):
    settle(app, controller)
    page = StudioPage(controller)
    asked = []
    page._confirm = lambda title, text, accept: asked.append(title) or False
    page.auto_box.click()
    page.ask_box.click()
    assert asked == ["Let Rin make videos on her own?", "Post without asking?"]
    assert not page.auto_box.isChecked() and page.ask_box.isChecked()
    assert settings.load(controller.root)["auto"] is False and settings.load(controller.root)["ask_before_posting"] is True
    page._confirm = lambda *args: True
    page.auto_box.click()
    page.budget.setValue(12.5)
    page.privacy.setCurrentIndex(page.privacy.findData("unlisted"))
    saved = settings.load(controller.root)
    assert saved["auto"] is True and saved["daily_budget_usd"] == 12.5 and saved["privacy"] == "unlisted"


def test_story_length_is_yours_to_set_and_shows_what_it_buys(app, controller):
    settle(app, controller)
    page = StudioPage(controller)
    assert page.clips.value() == 4 and page.clips.maximum() == 12
    assert [page.clip_seconds.itemData(index) for index in range(page.clip_seconds.count())] == [4, 6, 8]
    assert page.clip_seconds.currentData() == 8 and "about 37 seconds" in page.length_note.text()
    page.clips.setValue(6)
    saved = settings.load(controller.root)
    assert saved["shots"] == 6 and settings.video_cost(saved) == pytest.approx(2.4)
    settle(app, controller)
    note = page.length_note.text()
    assert "about 53 seconds" in note and "about 108 words of story" in note and "$2.40" in note
    page.clip_seconds.setCurrentIndex(page.clip_seconds.findData(6))
    assert settings.load(controller.root)["shot_seconds"] == 6
    settle(app, controller)
    assert page.clips.value() == 6 and page.clip_seconds.currentData() == 6 and "$1.80" in page.length_note.text()


def test_due_work_starts_the_worker_without_being_asked_twice_in_a_row(app, controller):
    controller.store.request()
    snapshot = settle(app, controller)
    assert snapshot["due"] is True and len(controller.kicks) == 1
    settle(app, controller)
    assert len(controller.kicks) == 1                         # not again within the same few seconds


def test_posted_videos_show_their_numbers_and_the_learned_table_fills(app, controller):
    store = controller.store
    episode_id = finished(store, state="scored", score=0.78)
    post = store.add_post(episode_id, "youtube", state="live", remote_id="abc", url="https://www.youtube.com/shorts/abc",
                          posted_at=time.time() - 90000)
    store.add_metrics(post, hours=25.0, views=4812, likes=218, comments=34, watched_pct=64.0)
    store.update_post(post, comments=["2!!"])
    settle(app, controller)
    page = StudioPage(controller)
    page.set_tab("posted")
    assert page.table.item(0, 2).text() == "0.78" and page.tab_buttons["posted"].text().endswith("1")
    shown = " ".join(widget.text() for widget in page.findChildren(QtWidgets.QLabel))
    assert "4,812 views" in shown and "64% watched" in shown and "“2!!”" in shown
    assert not any(widget.text() == "Discard" for widget in page.findChildren(QtWidgets.QPushButton))
    page.set_tab("learned")
    assert page.learned.item(0, 1).text() == "Mystery" and page.learned.item(0, 4).text() == "0.78"
    assert "until three do" in page.learned_note.text()


def test_shutting_down_asks_the_worker_to_stop(app, tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setattr(studio_module.launch, "stop_now", lambda root: stopped.append(root) or True)
    made = StudioController(tmp_path)
    made.shutdown()
    deadline = time.time() + 3
    while time.time() < deadline and not stopped:
        time.sleep(0.01)
    assert stopped == [tmp_path.resolve()] and (tmp_path / ".rin" / "studio" / "stop").exists()
    assert made.make("too late") is False and StudioStore(tmp_path).list() == []


def test_a_failed_youtube_sign_in_shows_the_real_reason(app, controller):
    class Finished:
        """A sign-in process that has ended with one line of explanation."""
        def __init__(self, code, text):
            import io
            self.code, self.stdout = code, io.StringIO(text)

        def poll(self):
            return self.code

    controller._connecting = Finished(1, "Google signed you in, but the account you chose has no YouTube channel.\n")
    controller._poll_connect()
    assert controller.notices[-1] == ("warn", "YouTube was not connected. Google signed you in, but the account you chose "
                                              "has no YouTube channel.")
    controller._connecting = Finished(1, "")
    controller._poll_connect()
    assert "cancelled or not finished" in controller.notices[-1][1] and controller._connecting is None


def test_the_real_fal_balance_is_shown_when_the_key_may_read_it(app, controller):
    settle(app, controller)
    page = StudioPage(controller)
    assert "fal.ai balance" not in page.money.text()            # not readable: nothing is invented
    controller._balance, controller._balance_next = 23.4, time.time() + 3600
    settle(app, controller)
    assert controller.snapshot()["fal_balance"] == 23.4 and "fal.ai balance: $23.40." in page.money.text()


def test_same_characters_is_your_choice_and_its_cost_shows_at_once(app, controller):
    settle(app, controller)
    page = StudioPage(controller)
    assert not page.same_box.isChecked() and page.same_box.isEnabled() and "$1.60" in page.length_note.text()
    page.same_box.click()
    assert settings.load(controller.root)["same_characters"] is True
    settle(app, controller)
    assert page.same_box.isChecked() and "$2.08" in page.length_note.text()
    controller.save_settings(model="fal-ai/pixverse/v6/text-to-video")       # a model with no picture endpoint listed
    settle(app, controller)
    assert not page.same_box.isEnabled()
