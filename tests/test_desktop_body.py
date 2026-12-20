"""Rin's desktop body under ordinary rough handling: the window she is climbing goes away, she is
touched or asked for something half-way up, two monitors with different floors, a nap on a window
top that is too short, a pointer that keeps moving while she chases it.

Everything runs on a synthetic desktop with a fake clock. No window, renderer, process or socket is started.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from avatar.behavior import Director
from avatar.pickup import stroke_zone
from avatar.presentation import Presentation
from avatar.world import DesktopScene, Rect, Window

FLOOR = 1384
HEIGHT = 440
ROOT = Path(__file__).resolve().parents[1]


def desktop(*extra, cursor=(1200, 700), without=()):
    windows = [Window("wide", Rect(380, 400, 1500, 800), "browser", True), Window("side", Rect(1700, 620, 700, 600), "editor"),
               Window("low", Rect(60, 760, 500, 500), "media"), *extra]
    kept = [window for window in windows[:3] if window.id not in without] + list(extra)     # ``extra`` may replace one left out
    return DesktopScene([Rect(0, 0, 2560, 1390)], kept, cursor=cursor)


def run(director, scene, now, seconds, *, phase="idle", each=None):
    frames = []
    for _ in range(int(seconds * 60)):
        now[0] += 1 / 60
        frame = director.tick(scene() if callable(scene) else scene, phase, height=HEIGHT)
        frames.append(frame)
        if each:
            each(frame)
    return frames


def rin(seed=1, *, roam=False):
    now = [0.]
    director = Director(clock=lambda: now[0], seed=seed)
    director.autonomy = roam
    return now, director


def free(director):
    """Being set down buys her a quiet moment; these tests are about what comes after it."""
    director.manual_until = 0
    director.mind.quiet_until = 0


def part_way_up(window="low"):
    """Rin a couple of hundred pixels up the side of ``window``, on her own errand."""
    now, director = rin()
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    surface = next(s for s in director.mind.ledges(scene, HEIGHT) if s.window_id == window)
    director.perch(surface, height=HEIGHT, manual=False)
    for _ in range(60 * 30):
        now[0] += 1 / 60
        director.tick(scene, height=HEIGHT)
        if director.action == "climb" and director.position[1] < FLOOR - HEIGHT * .4:
            break
    assert director.action == "climb" and director.position[1] < FLOOR - HEIGHT * .3
    return now, director, scene


# ---------------------------------------------------------------------------- the window she is heading for
def test_a_window_dragged_away_while_she_climbs_it_is_given_up_not_leapt_to():
    now, director, _ = part_way_up()
    scene = desktop(Window("low", Rect(900, 880, 500, 400), "media"), without={"low"})
    previous = [director.position]

    def check(frame):
        if frame["action"] != "fall":
            assert math.dist(previous[0], frame["position"]) < 40, f"leapt during {frame['action']}"
        previous[0] = frame["position"]

    frames = run(director, scene, now, 8, each=check)
    assert frames[0]["action"] == "fall"                      # not another second of climbing where it used to be
    assert director.attachment is None and director.position[1] == pytest.approx(FLOOR, abs=1)
    assert director.attention == pytest.approx((1150, 1080))  # she looks at where it went


def test_a_window_closed_under_her_climb_or_on_her_way_to_it_ends_the_trip():
    now, director, _ = part_way_up()
    actions = [frame["action"] for frame in run(director, desktop(without={"low"}), now, 5)]
    assert actions[0] == "fall" and "hop" not in actions and actions[-1] == "sit"
    assert director.position[1] == pytest.approx(FLOOR, abs=1)

    now, director = rin()
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    director.perch(next(s for s in director.mind.ledges(scene, HEIGHT) if s.window_id == "low"), height=HEIGHT, manual=False)
    run(director, scene, now, 1)
    assert director.action == "run"                            # still crossing the floor towards it
    actions = {frame["action"] for frame in run(director, desktop(without={"low"}), now, 12)}
    assert actions == {"idle"} and director.position[1] == pytest.approx(FLOOR, abs=1)


def test_a_ledge_remembered_from_before_its_window_moved_is_not_climbed():
    now, director = rin()
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    stale = next(s for s in director.mind.ledges(scene, HEIGHT) if s.window_id == "low")
    scene = desktop(Window("low", Rect(900, 880, 500, 400), "media"), without={"low"})
    director.tick(scene, height=HEIGHT)
    director.perch(stale, height=HEIGHT, manual=False)
    assert {frame["action"] for frame in run(director, scene, now, 6)} == {"idle"}


# ---------------------------------------------------------------------------- touched or asked half-way up
def test_a_pat_half_way_up_a_climb_brings_her_down_before_she_enjoys_it():
    now, director, scene = part_way_up()
    director.play("pet", 4)                                    # what a click on her does
    frames = run(director, scene, now, 7)
    assert frames[0]["action"] == "fall"
    for frame in frames:
        if frame["action"] not in {"fall", "land"}:
            assert frame["position"][1] == pytest.approx(FLOOR, abs=1), f"{frame['action']} in mid-air"
    assert "sit_giggle" in {frame["action"] for frame in frames}       # and then she does enjoy it


@pytest.mark.parametrize("request_", ["dash", "come", "wander", "dance", "climb"])
def test_a_request_half_way_up_a_climb_is_done_from_the_ground(request_):
    now, director, scene = part_way_up()
    director.mind.ask(request_)
    director.manual_until = 0
    frames = run(director, scene, now, 9)
    assert frames[0]["action"] == "fall"
    for frame in frames:
        if frame["action"] in {"walk", "run", "dance", "idle"} and not frame["attached"]:
            assert frame["position"][1] == pytest.approx(FLOOR, abs=1), f"{frame['action']} in mid-air"
    wanted = {"dash": {"run"}, "come": {"walk", "run"}, "wander": {"walk", "run"}, "dance": {"dance"}, "climb": {"climb"}}[request_]
    assert wanted & {frame["action"] for frame in frames[30:]}


# ---------------------------------------------------------------------------- nothing under her
def test_sent_to_a_spot_in_mid_air_she_does_not_stay_standing_there():
    now, director = rin()
    scene = desktop(without={"wide", "side", "low"})
    director.tick(scene, height=HEIGHT)
    director.move_to((300, 450), speed=180)                    # the tray's "Move to > Top Left"
    actions = [frame["action"] for frame in run(director, scene, now, 20)]
    assert "fall" in actions and actions[-1] == "sit"
    assert director.position == pytest.approx((300, FLOOR), abs=1)


def test_standing_on_nothing_after_the_floor_moved_she_drops_to_it():
    now, director = rin()
    director.tick(DesktopScene([Rect(0, 0, 2560, 1342)], cursor=(100, 100)), height=HEIGHT)     # a taskbar takes 48 px
    assert director.position[1] == 1336
    actions = [frame["action"] for frame in run(director, DesktopScene([Rect(0, 0, 2560, 1390)], cursor=(100, 100)), now, 3)]
    assert actions[0] == "fall" and director.position[1] == pytest.approx(FLOOR, abs=1)


def test_asking_for_the_same_corner_again_is_still_a_request_to_go_there():
    presentation = Presentation(440)
    before = presentation.status()
    presentation.command("move", {"position": before["position"]})
    once = presentation.status()
    presentation.command("move", {"position": before["position"]})
    assert (once["position"], once["monitor"]) == (before["position"], before["monitor"])
    assert before["moves"] == 0 and once["moves"] == 1 and presentation.status()["moves"] == 2
    presentation.command("resize", {"height": 400})
    assert presentation.status()["moves"] == 2                 # only a move is a move
    host = (ROOT / "avatar/renderer3d.py").read_text(encoding="utf-8")
    assert 'state["move_speed"],state.get("moves",0))' in host  # the host's placement key counts them


# ---------------------------------------------------------------------------- two monitors
@pytest.mark.parametrize("second", [Rect(1920, 0, 2560, 1400), Rect(1920, 0, 1920, 1080), Rect(1920, 300, 1920, 1040)])
def test_she_keeps_to_her_own_floor_when_the_next_monitor_has_a_different_one(second):
    now, director = rin(seed=1)
    scene = DesktopScene([Rect(0, 0, 1920, 1040), second], cursor=(100, 100))
    director.position = (600, 1034)
    director.tick(scene, height=HEIGHT)
    assert director.floor_span(scene, HEIGHT)[1] <= 1920
    director.mind.ask("dash")
    for frame in run(director, scene, now, 12):
        assert frame["position"] == pytest.approx((frame["position"][0], 1034)) and frame["position"][0] <= 1920
    assert director.position[0] > 1700                         # she did run to the end of her own floor


def test_level_floors_are_still_one_floor():
    now, director = rin()
    scene = DesktopScene([Rect(0, 0, 1920, 1040), Rect(1920, -200, 2560, 1240)], cursor=(100, 100))
    director.position = (600, 1034)
    director.tick(scene, height=HEIGHT)
    assert director.floor_span(scene, HEIGHT)[1] > 4000


# ---------------------------------------------------------------------------- lying down on a window top
def seated(x, window=Rect(800, 500, 700, 400), liveliness="lively"):
    now, director = rin()
    director.mind.liveliness = liveliness
    scene = DesktopScene([Rect(0, 0, 1920, 1040)], [Window("w", window, "browser", True)], cursor=(100, 100))
    director.tick(scene, height=HEIGHT)
    director.place((x, window.y), "sit", "w", (x - window.x) / window.w)
    run(director, scene, now, .5)
    free(director)
    return now, director, scene


def test_a_calm_rin_falling_asleep_near_the_end_of_a_window_moves_along_it_first():
    now, director, scene = seated(940, liveliness="calm")
    actions = [frame["action"] for frame in run(director, scene, now, 6, phase="sleeping")]
    assert "fall" not in actions and "walk" in actions and actions[-1] == "sleep"
    assert director.attachment == "w" and 800 + HEIGHT * .475 <= director.position[0] <= 1500 - HEIGHT * .475


def test_on_a_top_too_short_to_lie_on_she_stays_sitting_instead_of_rolling_off():
    now, director, scene = seated(990, Rect(800, 500, 380, 400), liveliness="calm")
    assert {frame["action"] for frame in run(director, scene, now, 6, phase="sleeping")} == {"sit"}
    assert director.attachment == "w"
    director.play("lie", 120)                                  # the right-click menu's "Lie here"
    assert {frame["action"] for frame in run(director, scene, now, 4)} == {"sit"} and director.attachment == "w"


@pytest.mark.parametrize("pose", ["lie", "sleep"])
def test_lie_here_near_the_end_of_a_window_walks_to_where_she_fits(pose):
    now, director, scene = seated(940)
    director.play(pose, 120)
    actions = [frame["action"] for frame in run(director, scene, now, 5)]
    assert "fall" not in actions and actions[-1] == pose and director.attachment == "w"
    assert director.position[0] >= 800 + HEIGHT * .475


def test_asked_to_lie_on_a_window_too_short_for_it_she_sits_there():
    now, director = rin()
    scene = DesktopScene([Rect(0, 0, 1920, 1040)], [Window("w", Rect(800, 500, 380, 400), "browser", True)], cursor=(100, 100))
    director.tick(scene, height=HEIGHT)
    surface = next(s for s in director.mind.ledges(scene, HEIGHT) if s.window_id == "w")
    director.perch(surface, pose="lie", height=HEIGHT, manual=False)
    actions = [frame["action"] for frame in run(director, scene, now, 25)]
    assert "fall" not in actions and actions[-1] == "sit" and director.attachment == "w"


# ---------------------------------------------------------------------------- setting off
@pytest.mark.parametrize("pose,least", [("sit", .55), ("lie", .85)])
def test_she_gets_to_her_feet_before_she_goes_anywhere(pose, least):
    now, director = rin()
    scene = desktop()
    director.tick(scene, height=HEIGHT)
    director.place((900, FLOOR), pose, None)
    run(director, scene, now, .5)
    free(director)
    director.mind.ask("dash")
    waited = 0.
    for frame in run(director, scene, now, 4):
        if frame["action"] in {"walk", "run"}:
            break
        assert frame["action"] == "idle" and frame["position"] == pytest.approx((900, FLOOR))
        waited += 1 / 60
    assert frame["action"] == "run" and waited >= least


def test_she_stands_up_on_a_window_top_before_walking_along_it():
    now, director, scene = seated(1000)
    assert director.stroll(1300, scene, height=HEIGHT)
    frames = run(director, scene, now, 5)
    rising = [frame for frame in frames[:30]]
    assert all(frame["action"] == "idle" and frame["attached"] and frame["position"][0] == pytest.approx(1000) for frame in rising)
    assert director.action == "sit" and director.position[0] == pytest.approx(1300) and director.attachment == "w"


# ---------------------------------------------------------------------------- chasing a pointer that keeps moving
def test_chasing_a_moving_pointer_she_keeps_her_speed_when_it_moves_on():
    now, director = rin(seed=5, roam=True)
    scene = DesktopScene([Rect(0, 0, 2560, 1040)], cursor=(900, 600))
    director.position = (300, 1034)
    director.tick(scene, height=HEIGHT)
    director.mind.ask("play")
    speeds, last = [], director.position[0]
    for _ in range(60 * 5):
        now[0] += 1 / 60
        scene.cursor = (scene.cursor[0] + 5, 600)              # 300 px a second
        x = director.tick(scene, height=HEIGHT)["position"][0]
        speeds.append((x - last) * 60)
        last = x
    assert max(speeds) > 400                                   # she did get going
    assert max(before - after for before, after in zip(speeds, speeds[1:])) < 150      # and never stopped dead mid-stride


# ---------------------------------------------------------------------------- touching her
def test_the_stroking_band_follows_her_silhouette_not_her_window():
    standing = [(200, 44, 110, 380), (230, 30, 50, 20)]
    floor_sit = [(180, 211, 150, 211)]                         # sitting on the floor she fills only the lower half
    lying = [(40, 330, 420, 90)]
    for silhouette in (standing, floor_sit, lying):
        top, bottom = stroke_zone(silhouette)
        assert top == min(rect[1] for rect in silhouette) and top < bottom < max(rect[1] + rect[3] for rect in silhouette)
    assert stroke_zone(floor_sit)[0] > HEIGHT * .45             # the old fixed band ended above all of her
    assert stroke_zone(standing)[1] == pytest.approx(30 + 394 * .45)
    assert stroke_zone([]) is None


def test_a_press_swallowed_by_her_menu_does_not_leave_her_held():
    pytest.importorskip("PySide6.QtWidgets")
    from avatar.touch import TouchTarget
    touch = SimpleNamespace(menu_open=True, pressed=True, dragging=False)
    TouchTarget.menu_closed(touch)
    assert not touch.menu_open and not touch.pressed
    carried = SimpleNamespace(menu_open=True, pressed=True, dragging=True)
    TouchTarget.menu_closed(carried)
    assert carried.pressed                                      # a carry in progress is ended by its own path
    source = (ROOT / "avatar/renderer3d.py").read_text(encoding="utf-8")
    marker = source[source.index("class TargetPulse"):source.index("class LocalOnly")]
    assert "def closeEvent(self,event):\n        self.timer.stop()" in marker.replace("\r\n", "\n")


def test_a_pointer_left_beside_her_gets_one_hello_until_it_goes_and_comes_back():
    now, director = rin(seed=3, roam=True)
    director.mind.liveliness = "calm"
    scene = DesktopScene([Rect(0, 0, 2560, 1390)], cursor=(0, 0))
    hellos, greeting = [0], [False]

    def beside(frame=None):
        x, y = director.position
        scene.cursor = (x + 60, y - 200)
        now_greeting = director.action.endswith("wave") and director.mind.activity == "saying hello to the pointer"
        hellos[0] += now_greeting and not greeting[0]
        greeting[0] = now_greeting

    director.tick(scene, height=HEIGHT)
    beside()
    run(director, scene, now, 180, each=beside)
    assert hellos[0] == 1
    scene.cursor = (director.position[0] + 1500, 100)           # the pointer goes away...
    run(director, scene, now, 3)
    beside()
    run(director, scene, now, 60, each=beside)                  # ...and comes back
    assert hellos[0] == 2


def test_coming_to_the_pointer_from_a_window_goes_to_where_the_pointer_is_by_then():
    now, director = rin()
    cursor = [(600, 900)]
    scene = lambda: desktop(cursor=cursor[0])                   # the host hands over a fresh scene, as it does live
    director.tick(scene(), height=HEIGHT)
    director.place((1100, 400), "sit", "wide", (1100 - 380) / 1500)
    run(director, scene, now, .5)
    free(director)
    director.mind.ask("come")
    run(director, scene, now, .2)
    assert director.action == "fall"                            # hopping down first
    cursor[0] = (2200, 900)                                     # the pointer moves on meanwhile
    run(director, scene, now, 14)
    assert abs(director.position[0] - 2200) < HEIGHT * .5 and director.position[1] == pytest.approx(FLOOR, abs=1)


# ---------------------------------------------------------------------------- the hop, in the renderer's sources
def test_the_hop_starts_from_standing_and_a_jump_is_not_cancelled_by_her_own_contact_point():
    import re
    web = ROOT / "assets/rin/web"
    character = (web / "character.js").read_text(encoding="utf-8")
    native = (web / "native-character.js").read_text(encoding="utf-8")
    hop = character[character.index("action==='hop'){"):character.index("action==='reach'")]

    def ease(x):
        x = max(0., min(1., x))
        return x * x * x * (x * (x * 6 - 15) + 10)

    def envelope(name):
        a, b, c, d = map(float, re.search(name + r"=pulse\(t,([\d.]+),([\d.]+),([\d.]+),([\d.]+)\)", hop).groups())
        return lambda t: ease((t - a) / (b - a)) * (1 - ease((t - c) / (d - c)))

    prepare, air, touch = envelope("prepare"), envelope("air"), envelope("touch")
    # Frame one is her standing pose: no crouch, no flight, arms at their relaxed rest. A clip that
    # began crouched left its anticipation to the blend, which hid it and lifted her feet early.
    assert prepare(0) == air(0) == touch(0) == 0 and max(prepare(t / 100) for t in range(30)) == pytest.approx(1)
    assert air(.13) < .01 < prepare(.13)                          # she sinks before she leaves the ground
    assert prepare(.85) == air(.85) == touch(.85) == 0             # and ends standing, in step with the 0.85 s beat
    assert "rot('ShoulderL',-.04-.15*air,0,-.085-.22*air)" in hop and "rot('ShoulderR',-.025-.15*air,0,.095+.22*air)" in hop
    assert "action==='hop'?.18:.34" in character                  # a short clip gets a short blend
    # The contact point the host pins to the ground stays on the ground while she is in the air.
    assert "jump=action==='hop'||action==='celebrate'?1:" in native and "groundY=minimum(contactSamples.feet);" in native
    assert "soles+(Math.min(soles,groundY)-soles)*jump" in native


# ---------------------------------------------------------------------------- the app's side
QtCore = pytest.importorskip("PySide6.QtCore")
from rin_app.body import BodyController  # noqa: E402
from rin_app.settings import AppSettings  # noqa: E402

ON = {"connected": True, "desktop": {"receiving": True, "visible": True, "activity": "wandering", "mood": "content",
                                      "animation": "walk", "liveliness": "lively", "aside": False}}


class FakeProcess:
    def __init__(self, mode, *, env, root, on_line):
        self.mode, self.code, self.terminated, self.released = mode, None, False, False
    def poll(self): return self.code
    def terminate(self): self.terminated = True; self.code = 1
    def release(self): self.released = True


class FakeHost:
    status = ON
    def client(self, settings):
        host = self
        class Client:
            def request(self, action="status", **args):
                return dict(host.status) if action == "status" else {"ok": True}
            def disconnect(self): pass
        return Client()


@pytest.fixture
def app():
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


def out_on_the_desktop(tmp_path, app):
    created = []
    def factory(mode, **kwargs):
        created.append(FakeProcess(mode, **kwargs))
        return created[-1]
    body = BodyController(tmp_path, settings=lambda: AppSettings(), process_factory=factory, client_factory=FakeHost().client, poll_ms=20)
    assert body.start() and settle(app, lambda: body.snapshot()["status"] == "on")
    return body, created


def test_quitting_her_from_her_own_tray_menu_is_not_undone_by_the_app(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    body, created = out_on_the_desktop(tmp_path, app)
    gone, lines = [], []
    body.stopped.connect(lambda: gone.append(True))
    body.log_line.connect(lines.append)
    body._started_at -= 60                                      # she had been out for a minute
    created[0].code = 0                                         # "Quit desktop body": a clean exit nobody here asked for
    assert settle(app, lambda: body.snapshot()["status"] == "off")
    assert settle(app, lambda: not body.timer.isActive(), .3) and len(created) == 1 and gone == [True]
    state = body.snapshot()
    assert not body.wanted and not state["wanted"] and not state["owned"] and not body.active
    assert any("sent home from her own menu" in line for line in lines)
    body.emergency_close()


def test_a_body_that_keeps_falling_over_is_brought_back_only_so_many_times(tmp_path, app, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    body, created = out_on_the_desktop(tmp_path, app)
    for expected in (2, 3):
        body._started_at -= 60
        created[-1].code = 3221225477                           # an access violation, not a goodbye
        assert settle(app, lambda: len(created) == expected)
        assert settle(app, lambda: body.snapshot()["status"] == "on")
    body._started_at -= 60
    created[-1].code = 3221225477
    assert settle(app, lambda: body.snapshot()["status"] == "error")
    assert len(created) == 3 and not body.wanted and not body.active
    assert body.start() and len(created) == 4                   # asking for her again starts afresh
    body.emergency_close()
