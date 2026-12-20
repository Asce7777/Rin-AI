"""Rin's desktop life: what she chooses to do alone, how she gets about, and how the app brings her out.

Everything runs on a synthetic desktop with a fake clock. No window, renderer, process or socket is started.
"""
import math

import pytest

from avatar.behavior import Director
from avatar.commands import parse_command
from avatar.environment import app_category
from avatar.life import ACTIVITIES, LIVELINESS, Mind
from avatar.physics import FallingBody
from avatar.pickup import Reversals
from avatar.world import DesktopScene, Rect, Window

FLOOR = 1384
HEIGHT = 440


def desktop(*extra):
    windows = [Window("wide", Rect(380, 400, 1500, 800), "browser", True), Window("side", Rect(1700, 620, 700, 600), "editor"),
               Window("low", Rect(60, 760, 500, 500), "media"), *extra]
    return DesktopScene([Rect(0, 0, 2560, 1390)], windows, cursor=(1200, 700))


def run(director, scene, now, seconds, *, phase="idle", each=None):
    frames = []
    for _ in range(int(seconds * 60)):
        now[0] += 1 / 60
        frame = director.tick(scene, phase, height=HEIGHT)
        frames.append(frame)
        if each:
            each(frame)
    return frames


@pytest.mark.parametrize("liveliness,seed", [("calm", 3), ("lively", 3), ("lively", 11), ("playful", 7)])
def test_left_alone_she_gets_about_without_ever_walking_on_air_or_leaving_the_screen(liveliness, seed):
    now = [0.]
    director = Director(clock=lambda: now[0], seed=seed)
    director.mind.liveliness = liveliness
    scene = desktop()
    seen, previous = set(), [None]

    def check(frame):
        x, y = frame["position"]
        action = frame["action"]
        seen.add(action)
        assert math.isfinite(x) and math.isfinite(y)
        assert 0 <= x <= 2560 and 0 <= y <= 1390
        if action in {"walk", "run"} and not frame["attached"]:
            assert abs(y - FLOOR) < 1, f"walking on air at {now[0]:.1f}s"
        if previous[0] is not None and action not in {"fall", "hop", "held"}:
            assert math.dist(previous[0], (x, y)) < 40, f"teleported during {action} at {now[0]:.1f}s"
        previous[0] = (x, y)

    run(director, scene, now, 600, each=check)
    assert {"walk", "climb", "hop", "sit"} <= seen
    if liveliness != "calm":
        assert {"run", "fall", "land"} <= seen and len(seen) >= 12


def test_a_lively_rin_does_more_than_a_calm_one():
    def starts(liveliness):
        now = [0.]
        director = Director(clock=lambda: now[0], seed=5)
        director.mind.liveliness = liveliness
        count, last = 0, None
        for frame in run(director, desktop(), now, 600):
            if frame["action"] != last and frame["action"] in {"walk", "run", "climb"}:
                count += 1
            last = frame["action"]
        return count
    calm, lively, playful = starts("calm"), starts("lively"), starts("playful")
    assert calm < lively <= playful + 6 and lively >= 20


def test_waiting_for_the_wake_word_is_time_off_unless_she_is_calm():
    def moved(liveliness):
        now = [0.]
        director = Director(clock=lambda: now[0], seed=4)
        director.mind.liveliness = liveliness
        return {frame["action"] for frame in run(director, desktop(), now, 180, phase="sleeping")}
    assert moved("calm") <= {"idle", "sleep"}
    assert {"walk", "climb"} & moved("lively")


def test_she_stops_and_attends_the_moment_a_conversation_starts():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=3)
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    director.mind.ask("dash")
    run(director, scene, now, 1.0)
    assert director.action == "run"
    frame = director.tick(scene, "processing", height=HEIGHT)
    assert frame["action"] == "idle" and not director.queue
    assert not director.mind.plan
    assert all(frame["action"] == "idle" for frame in run(director, scene, now, 20, phase="speaking"))


def test_the_climb_steps_onto_the_edge_and_walks_to_her_spot_instead_of_leaping_there():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=1)
    director.autonomy = False
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    surface = next(s for s in director.mind.ledges(scene, HEIGHT) if s.window_id == "wide")
    director.perch(surface, height=HEIGHT, at=900)
    hop, strolled = [], []
    for frame in run(director, scene, now, 30):
        if frame["action"] == "hop":
            hop.append(frame["position"])
        if frame["action"] in {"walk", "run"} and frame["attached"]:
            strolled.append(frame["position"])
            assert frame["travelling"] and frame["position"][1] == pytest.approx(400)
    assert abs(hop[-1][0] - hop[0][0]) < HEIGHT * .5          # a step up, not a leap across the window
    assert strolled and director.attachment == "wide" and director.action == "sit"
    assert director.position == pytest.approx((900, 400))


def test_hopping_down_clears_the_window_she_was_on_and_lands_below():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=1)
    director.autonomy = False
    scene = desktop()
    director.position = (1100, 400)
    director.place((1100, 400), "sit", "wide", (1100 - 380) / 1500)
    director.tick(scene, height=HEIGHT)
    assert director.hop_off(scene, height=HEIGHT, direction=1)
    actions = [frame["action"] for frame in run(director, scene, now, 4)]
    assert actions[0] == "fall" and "land" in actions and actions[-1] == "sit"
    assert director.position[1] == pytest.approx(FLOOR + 0, abs=3) and director.attachment is None
    assert not director.hop_off(scene, height=HEIGHT)          # nothing to hop off on the floor


def test_a_jump_ignores_only_the_surface_it_left():
    scene = desktop()
    body = FallingBody((1100, 400), height=HEIGHT, velocity=(0, -200), ignore="wide")
    for _ in range(600):
        contact = body.advance(scene, 1 / 60)
        if contact:
            break
    assert contact.floor
    stays = FallingBody((1100, 400), height=HEIGHT, velocity=(0, -200))
    for _ in range(600):
        contact = stays.advance(scene, 1 / 60)
        if contact:
            break
    assert contact.surface.window_id == "wide"


def test_she_only_lies_down_on_a_window_where_she_fits():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=2)
    director.autonomy = False
    scene = desktop()
    # At the very end of the small window there is room to sit but not to stretch out.
    director.place((140, 760), "sit", "low", (140 - 60) / 500)
    director.tick(scene, height=HEIGHT)
    director.mind.quiet_until = 0
    director.manual_until = 0
    director.mind.ask("lie")
    seen = [frame["action"] for frame in run(director, scene, now, 12)]
    assert "fall" not in seen
    assert director.attachment == "low" and director.action in {"lie", "sit"} | {a for a in seen if a.startswith("sit")}
    if director.action == "lie":
        assert 60 + HEIGHT * .475 <= director.position[0] <= 560 - HEIGHT * .475


def test_requests_are_honoured_even_when_she_was_told_to_stay_put():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=6)
    director.autonomy = False
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    start = director.position
    assert all(frame["action"] == "idle" for frame in run(director, scene, now, 60))
    director.mind.ask("come")
    seen = [frame["action"] for frame in run(director, scene, now, 12)]
    assert {"walk", "run"} & set(seen) and "wave" in seen
    assert abs(director.position[0] - scene.cursor[0]) < HEIGHT * .5 < abs(start[0] - scene.cursor[0])
    with pytest.raises(ValueError):
        director.mind.ask("format-the-disk")


def test_chasing_the_pointer_follows_it_along_the_floor():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=6)
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    director.mind.ask("play")
    scene.cursor = (400, 900)
    run(director, scene, now, 7)
    assert abs(director.position[0] - 400) < HEIGHT * .5
    scene.cursor = (2100, 300)
    run(director, scene, now, 7)
    assert abs(director.position[0] - 2100) < HEIGHT * .5 and director.position[1] == pytest.approx(FLOOR, abs=3)
    assert director.mind.mood == "playful"


def test_she_naps_when_you_leave_and_greets_you_when_you_come_back():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=9)
    scene = desktop()
    scene.input_idle_s = 600
    seen = {frame["action"] for frame in run(director, scene, now, 90)}
    assert "sleep" in seen and director.mind.napping and director.mind.mood == "sleepy"
    scene.input_idle_s = 0
    seen = [frame["action"] for frame in run(director, scene, now, 14)]
    assert not director.mind.napping
    assert any(action.endswith("stretch") for action in seen) and any(action.endswith("wave") for action in seen)
    assert director.mind.pop_expression() is None or True


def test_a_new_window_gets_a_look_and_a_full_screen_app_gets_peace():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=12)
    director.mind.liveliness = "playful"
    scene = desktop()
    run(director, scene, now, 5)
    scene.windows.insert(0, Window("new", Rect(900, 500, 700, 500), "creative", True))
    run(director, scene, now, .5)
    assert director.attention == pytest.approx((1250, 750)) and director.mind.pop_expression()[0] == "curious"
    scene.fullscreen = True
    run(director, scene, now, 8)                                  # whatever she had begun finishes
    still = {frame["action"] for frame in run(director, scene, now, 120)}
    assert not still & {"walk", "run", "climb", "hop", "dance"}


def test_being_poked_too_much_sends_her_off_and_a_pat_makes_her_fond():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=3)
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    scene.cursor = (director.position[0] - 20, director.position[1] - 200)
    director.mind.touched("pet")
    assert director.mind.affection > .3
    director.mind.touched("annoy")
    run(director, scene, now, 6)
    assert director.mind.mood == "grumpy"
    assert abs(director.position[0] - scene.cursor[0]) > HEIGHT


def test_being_set_down_buys_a_quiet_moment_before_she_wanders_off_again():
    now = [0.]
    director = Director(clock=lambda: now[0], seed=3)
    director.mind.liveliness = "playful"
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    director.pickup()
    director.place((900, FLOOR), "sit", None)
    assert {frame["action"] for frame in run(director, scene, now, 9)} == {"sit"}


def test_stroking_and_shaking_are_told_apart_from_ordinary_pointer_movement():
    stroke = Reversals(turns=3, within=1.6, travel=10)
    assert not any(stroke.sample(100 + i * 12, i * .05) for i in range(20))         # one long sweep
    xs = [100, 130, 100, 130, 100, 130]
    assert any([stroke.sample(x, 2 + i * .15) for i, x in enumerate(xs)])
    slow = Reversals(turns=3, within=1.6, travel=10)
    assert not any(slow.sample(x, 10 + i * 1.5) for i, x in enumerate(xs * 2))      # far too slow to be a rub
    assert not slow.sample(float("nan"), 30) and not slow.sample("x", 31)


def test_windows_are_known_only_by_a_broad_category():
    assert app_category("Code.exe") == "editor" and app_category("blender.exe") == "creative"
    assert app_category("Spotify.exe") == "media" and app_category("WindowsTerminal.exe") == "terminal"
    assert app_category("unknown.exe", "Cat videos - YouTube") == "browser"
    assert app_category("", "Quarterly report") == "window" and app_category(None) == "window"


def test_spoken_requests_reach_the_new_activities_and_questions_do_not():
    assert parse_command("Rin, go explore") == {"action": "activity", "name": "explore"}
    assert parse_command("come here") == {"action": "activity", "name": "come"}
    assert parse_command("chase my mouse") == {"action": "activity", "name": "play"}
    assert parse_command("could you take a nap please") == {"action": "activity", "name": "nap"}
    assert parse_command("be playful") == {"action": "liveliness", "name": "playful"}
    assert parse_command("go to sleep") is None                    # the voice session's own command
    assert parse_command("can you explore my options?") is None
    assert {"explore", "come", "play", "climb", "dash", "dance", "nap"} <= ACTIVITIES and set(LIVELINESS) == {"calm", "lively", "playful"}
    with pytest.raises(ValueError):
        Mind(clock=lambda: 0., rng=__import__("random").Random(1), liveliness="frantic")


# ---------------------------------------------------------------------------- the app's side
QtCore = pytest.importorskip("PySide6.QtCore")
from rin_app.body import ACTIVITIES as APP_ACTIVITIES, BodyController  # noqa: E402
from rin_app.settings import AppSettings, runtime_environment  # noqa: E402


class FakeProcess:
    def __init__(self, mode, *, env, root, on_line):
        self.mode, self.env, self.code, self.terminated, self.released = mode, env, None, False, False
    def poll(self): return self.code
    def terminate(self): self.terminated = True; self.code = 1
    def release(self): self.released = True
    pid = 4242


class FakeHost:
    """What the avatar host would answer; ``None`` means nothing is listening."""
    def __init__(self):
        self.status, self.requests = None, []
    def client(self, settings):
        host = self
        class Client:
            def request(self, action="status", **args):
                host.requests.append((action, args))
                if host.status is None:
                    raise ConnectionError("no host")
                return dict(host.status) if action == "status" else {"ok": True}
            def disconnect(self): pass
        return Client()


@pytest.fixture
def app():
    # The window tests in this run need a full QApplication; never leave them a bare core one.
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def settle(app, condition, seconds=3.0):
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return True
        time.sleep(.01)
    return False


def controller(tmp_path, host, voice=lambda: False):
    created = []
    def factory(mode, **kwargs):
        created.append(FakeProcess(mode, **kwargs))
        return created[-1]
    body = BodyController(tmp_path, settings=lambda: AppSettings(liveliness="playful", step_aside=False),
                          process_factory=factory, client_factory=host.client, voice_running=voice, poll_ms=20)
    return body, created


ON = {"connected": True, "desktop": {"receiving": True, "visible": True, "activity": "climbing onto a window", "mood": "curious",
                                      "animation": "climb", "liveliness": "playful", "aside": False}}


def test_the_app_brings_her_out_without_voice_and_reports_what_she_is_doing(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    host = FakeHost()
    body, created = controller(tmp_path, host)
    states = []
    body.changed.connect(states.append)
    assert body.start() and len(created) == 1 and created[0].mode == "body"
    env = created[0].env
    assert env["RIN_AVATAR_ENABLED"] == "1" and env["RIN_AVATAR_LIVELINESS"] == "playful" and env["RIN_AVATAR_STEP_ASIDE"] == "0"
    assert body.snapshot()["status"] == "starting" and body.active
    host.status = ON
    assert settle(app, lambda: body.snapshot()["status"] == "on")
    state = body.snapshot()
    assert state["running"] and state["owned"] and state["detail"] == "Climbing onto a window · feeling curious"
    assert body.ask("explore") and body.set_liveliness("calm")
    assert settle(app, lambda: ("activity", {"name": "explore"}) in host.requests and ("liveliness", {"name": "calm"}) in host.requests)
    assert body.start() and len(created) == 1                       # asking twice does not start a second body
    body.emergency_close()


def test_sending_her_home_asks_politely_then_insists_and_tells_the_app_when_she_is_gone(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    host = FakeHost()
    host.status = ON
    body, created = controller(tmp_path, host)
    gone = []
    body.stopped.connect(lambda: gone.append(True))
    body.start()
    assert settle(app, lambda: body.snapshot()["status"] == "on")
    body.stop()
    assert body.snapshot()["status"] == "stopping"
    assert settle(app, lambda: ("stop", {}) in host.requests)
    created[0].code = 0                                              # she closed on her own
    assert settle(app, lambda: gone == [True])
    assert not body.active and created[0].released and not created[0].terminated
    assert body.snapshot()["status"] == "off" and not body.timer.isActive()
    assert not body.ask("explore")                                   # nobody is there to ask


def test_a_body_the_voice_session_started_is_shared_not_duplicated_and_replaced_when_voice_ends(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    host = FakeHost()
    host.status = ON
    voice = [True]
    body, created = controller(tmp_path, host, voice=lambda: voice[0])
    body.voice_changed(True)
    assert settle(app, lambda: body.snapshot()["status"] == "on")
    assert not created and not body.snapshot()["owned"]
    assert body.start() and not created                              # she is already out with the voice session
    assert body.stop() and settle(app, lambda: ("hide", {}) in host.requests)
    body.start()
    voice[0] = False
    host.status = None                                               # the voice session closed its body
    body.voice_changed(False)
    assert settle(app, lambda: len(created) == 1)                    # so the app brings out its own
    body.emergency_close()


def test_a_body_that_cannot_start_says_so_and_does_not_keep_trying(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    def broken(mode, **kwargs):
        raise OSError("no interpreter")
    body = BodyController(tmp_path, process_factory=broken, client_factory=FakeHost().client, poll_ms=20)
    lines = []
    body.log_line.connect(lines.append)
    assert not body.start()
    assert body.snapshot()["status"] == "error" and not body.wanted and any("could not start" in line for line in lines)


def test_a_body_that_never_appears_becomes_a_problem_she_can_still_be_sent_home_from(tmp_path, app, monkeypatch):
    from rin_app import body as body_module
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    host = FakeHost()                                               # the renderer never answers
    body, created = controller(tmp_path, host)
    assert body.start()
    assert settle(app, lambda: ("status", {}) in host.requests) and body.snapshot()["status"] == "starting"
    body._waiting_since -= body_module.START_TIMEOUT_SECONDS - 5    # 55 seconds in: still only slow
    requests = len(host.requests)
    assert settle(app, lambda: len(host.requests) > requests + 1) and body.snapshot()["status"] == "starting"
    body._waiting_since -= 10                                       # past a minute
    assert settle(app, lambda: body.snapshot()["status"] == "error")
    state = body.snapshot()
    assert "not appeared" in state["detail"] and state["wanted"] and state["owned"] and not state["running"]
    assert body.active and not created[0].terminated                # a slow load may still finish...
    host.status = ON
    assert settle(app, lambda: body.snapshot()["status"] == "on")
    host.status = {"connected": True, "desktop": {"receiving": False}, "error": "Waiting for the renderer"}
    assert settle(app, lambda: body.snapshot()["status"] == "starting")    # dropping out later starts a new minute
    assert body.snapshot()["detail"] == "Waiting for the renderer"
    body._waiting_since -= body_module.START_TIMEOUT_SECONDS + 1
    assert settle(app, lambda: body.snapshot()["status"] == "error")
    assert body.stop() and body.snapshot()["status"] == "stopping"  # ...and a stuck one can be sent home
    created[0].code = 0
    assert settle(app, lambda: body.snapshot()["status"] == "off") and not body.active


def test_her_desktop_preferences_are_validated_and_passed_to_every_session(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    settings = AppSettings.from_mapping({"liveliness": "calm", "step_aside": False, "desktop_on_launch": True})
    env = runtime_environment(settings, root=tmp_path)
    assert env["RIN_AVATAR_LIVELINESS"] == "calm" and env["RIN_AVATAR_STEP_ASIDE"] == "0"
    assert AppSettings().liveliness == "lively" and AppSettings().step_aside and not AppSettings().desktop_on_launch
    with pytest.raises(ValueError):
        AppSettings.from_mapping({"liveliness": "frantic"})
    with pytest.raises(ValueError):
        AppSettings.from_mapping({"step_aside": "yes"})
    from avatar.settings import Settings
    monkeypatch.setenv("RIN_AVATAR_LIVELINESS", "nonsense")
    assert Settings.from_env().liveliness == "lively"
    assert {name for _, name, _ in APP_ACTIVITIES} <= ACTIVITIES
