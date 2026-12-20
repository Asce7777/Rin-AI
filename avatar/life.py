"""What Rin does with herself on the desktop when nobody is directing her.

The Director (``avatar.behavior``) knows *how* to walk, climb, perch, fall and gesture. This
module decides *what* she feels like doing next, from a few drives (energy, curiosity, how
recently you played with her) and from what the desktop looks like: where the windows and the
pointer are, whether you are at the computer, and what kind of program is in front.

It reads geometry and an app category only -- never window titles, pixels or keystrokes -- and
it never operates another application. Everything here is deterministic for a given seed and
clock, so it is tested without a screen.
"""
from collections import deque
from dataclasses import dataclass
import math

from avatar.physics import footprint, supporting_surfaces


@dataclass(frozen=True)
class Pace:
    gap: tuple          # seconds between one thing and the next
    travel: float       # how often "the next thing" means going somewhere
    curiosity: float    # how readily a new window or a lingering pointer draws her over
    off_duty: bool      # roam while the voice session is only waiting for its wake word


LIVELINESS = {
    "calm": Pace((16., 34.), .28, .20, False),
    "lively": Pace((6., 14.), .55, .50, True),
    "playful": Pace((3., 8.), .72, .80, True),
}
ACTIVITIES = {"explore", "wander", "dash", "climb", "come", "play", "dance", "nap", "wake", "sit", "lie", "down"}
AWAY_AFTER = 240.           # seconds without keyboard or mouse before she assumes you left
# Seconds each gesture needs to play through; the envelopes are authored in assets/rin/web/character.js.
GESTURES = {"hop": .85, "inspect": 6., "dance": 8., "sit_kick": 4.6, "lie_kick": 4.6}


class Mind:
    def __init__(self, *, clock, rng, liveliness="lively"):
        self.clock, self.rng = clock, rng
        self._liveliness = "lively"
        self.liveliness = liveliness
        self.energy = .8
        self.activity = "settling in"
        self.plan = deque()
        self.wanted = None              # an explicit request, honoured even when roaming is off
        self.next_at = self.clock() + self.rng.uniform(3, 6)
        self.recent = deque(maxlen=3)
        self.napping = False
        self.play_until = 0.
        self.arrived_at = self.clock()
        self.expression = None          # (name, seconds) for the host to show once
        self.focused = False
        self.user_away = False
        self.affection = 0.             # rises when you pet her, fades over a few minutes
        self.annoyed_until = 0.
        self.quiet_until = 0.           # she stays put for a moment after you set her down
        self._cursor = None
        self._cursor_speed = 0.
        self._near_since = None
        self._windows = None
        self._foreground = None
        self._cooldown = {}
        self._retarget_at = 0.
        self._events = deque(maxlen=6)     # (kind, detail, when)
        self._scene = None                 # the desktop as last seen; plans made earlier act on this, not on a copy
        self._greeted = False              # she has waved at the pointer since it last came over
        self._media = False

    # ------------------------------------------------------------------ settings and status
    @property
    def liveliness(self):
        return self._liveliness

    @liveliness.setter
    def liveliness(self, value):
        if value not in LIVELINESS:
            raise ValueError("Liveliness must be calm, lively or playful")
        self._liveliness = value

    @property
    def pace(self):
        return LIVELINESS[self._liveliness]

    @property
    def mood(self):
        now = self.clock()
        if self.napping or self.energy < .22:
            return "sleepy"
        if now < self.annoyed_until:
            return "grumpy"
        if now < self.play_until or self.affection > .5:
            return "playful"
        if self._ready("curious", now) is False:
            return "curious"
        return "focused" if self.focused else "content"

    def status(self):
        return {"activity": self.activity, "mood": self.mood, "energy": round(self.energy, 2),
                "liveliness": self._liveliness, "napping": self.napping}

    def pop_expression(self):
        expression, self.expression = self.expression, None
        return expression

    def ask(self, name):
        if name not in ACTIVITIES:
            raise ValueError("Unknown activity")
        self.wanted = name

    def look_at(self, window):
        """Something worth a look appeared (the voice session saw the screen change)."""
        self._events.append(("opened", window, self.clock()))
        self._cooldown["curious"] = self.clock() + 20

    def touched(self, kind):
        """Something you did to her with the mouse."""
        now = self.clock()
        if kind in {"pet", "stroke"}:
            self.affection = min(1., self.affection + .34)
            self.napping = False
        elif kind == "annoy":
            self.annoyed_until = now + 25
            self._events.append(("flee", None, now))
        elif kind == "hard_landing":
            self.energy = max(0., self.energy - .08)
            self.next_at = max(self.next_at, now + 7)
        elif kind == "pickup":
            self.plan.clear()
            self.napping = False
            self.play_until = 0.
        self.next_at = max(self.next_at, now + 2.5)

    # ------------------------------------------------------------------ perception
    def _ready(self, key, now, every=None):
        """``every`` given: True (and re-armed) when the cooldown has passed. Without: is it armed?"""
        ready = now >= self._cooldown.get(key, 0.)
        if every is not None and ready:
            self._cooldown[key] = now + every
        return ready

    def observe(self, director, scene, now, dt, height):
        """Runs every frame, including while she is busy, so her picture of the desktop stays current."""
        self._scene = scene
        action = director.action
        rate = {"run": -.020, "climb": -.014, "dance": -.012, "walk": -.007, "hop": -.010,
                "sleep": .024}.get(action)
        if rate is None:
            rate = .010 if director.rest_pose == "lie" else .0045 if director.rest_pose == "sit" else -.0012
        self.energy = max(0., min(1., self.energy + rate * dt))
        self.affection = max(0., self.affection - dt / 150)

        cursor = scene.cursor
        if self._cursor is not None and dt > 0:
            speed = math.dist(cursor, self._cursor) / dt
            self._cursor_speed += (min(speed, 9000.) - self._cursor_speed) * min(1., dt * 8)
        self._cursor = cursor
        body = self.body_centre(director, height)
        distance = math.dist(cursor, body) if body else 1e9
        if distance < height * .62:
            self._near_since = self._near_since if self._near_since is not None else now
        else:
            self._near_since = None
            self._greeted = False
        if (distance < height * .5 and self._cursor_speed > 2600 and self._ready("startle", now, 14)):
            self._events.append(("startle", None, now))

        was_away = self.user_away
        self.user_away = scene.input_idle_s >= AWAY_AFTER
        if was_away and not self.user_away:
            self._events.append(("returned", None, now))

        identities = {window.id for window in scene.windows}
        foreground = next((window for window in scene.windows if window.foreground), None)
        if self._windows is not None:
            arrived = [window for window in scene.windows if window.id not in self._windows]
            fresh = None
            if 0 < len(arrived) <= 2 and self._ready("window", now, 18):
                fresh = ("opened", arrived[0], now)
            elif foreground and foreground.id != self._foreground and self._ready("window", now, 18):
                fresh = ("front", foreground, now)
            if fresh and not self.napping:
                # A glance costs nothing, so it happens at once; going over to it is decided when she is free.
                director.notice(fresh[1].rect.center, duration=5 if fresh[0] == "opened" else 3)
                self.expression = ("curious", 5)
                self._cooldown["curious"] = now + 20
                self._events.append(fresh)
        self._windows = identities
        self._foreground = foreground.id if foreground else None
        self.focused = bool(foreground and foreground.label in {"editor", "terminal", "office"})
        self._media = bool(foreground and foreground.label == "media")

    @staticmethod
    def body_centre(director, height):
        if director.position is None:
            return None
        lift = {"lie": .14, "sit": .34}.get(director.rest_pose, .48)
        return (director.position[0], director.position[1] - height * lift)

    # ------------------------------------------------------------------ deciding
    def act(self, director, scene, now, height, screen):
        """One decision at most. Called only when she is free to do as she likes."""
        if self.wanted:
            if director.airborne(scene):
                # Asked for something part-way up a climb: come down first, then do it from the ground.
                director.release(director.position, scene, height=height, pose="sit", manual=False)
                return
            name, self.wanted = self.wanted, None
            self.plan.clear()
            self.napping = False
            self.quiet_until = self.play_until = 0.
            self._begin(name, director, scene, now, height, screen)
            return
        if getattr(scene, "fullscreen", False) or now < self.quiet_until:
            return
        if now < self.play_until:
            self._play(director, scene, now, height, screen)
            return
        if not director.resting:
            return
        if self.plan:           # something she was asked for, or had begun, is finished even with roaming off
            self.plan.popleft()()
            return
        if not director.autonomy:
            return
        if self._react(director, scene, now, height, screen):
            return
        if self.napping:
            if self.energy > .92 and not self.user_away:
                self._begin("wake", director, scene, now, height, screen)
            else:
                director.play("sleep", 30, manual=False)
            return
        if self.user_away and self._ready("away", now, 600):
            self._begin("nap", director, scene, now, height, screen)
            return
        if self.energy < .2:
            self._begin("nap", director, scene, now, height, screen)
            return
        if now < self.next_at:
            return
        self._begin(self._choose(director, scene, now, height, screen), director, scene, now, height, screen)

    def _react(self, director, scene, now, height, screen):
        while self._events:
            event, window, when = self._events.popleft()
            # A reaction that comes long after its cause looks like a glitch; let it go.
            if now - when > {"returned": 90., "flee": 6.}.get(event, 2.5):
                continue
            if event == "returned":
                self.napping = False
                self.expression = ("affectionate", 6)
                self._begin("wake", director, scene, now, height, screen)
                return True
            if self.napping:
                continue
            if event == "startle":
                self.expression = ("surprised", 1.6)
                self.activity = "startled by the pointer"
                director.play("hop" if director.rest_pose == "idle" and not director.attachment else "pet", 1.2, manual=False)
                self._schedule(now)
                return True
            if event == "flee":
                self.expression = ("concerned", 5)
                self.activity = "had enough of being poked"
                if director.attachment:
                    director.hop_off(scene, height=height, direction=self._away_from_cursor(director))
                else:
                    self._walk_to(director, self._far_side(director, scene, height, screen), height, hurry=True)
                self._schedule(now)
                return True
            if event in {"opened", "front"}:
                kind = event
                chance = self.pace.curiosity * (1. if kind == "opened" else .35) * (.5 if self.focused else 1)
                if self.energy > .3 and self.rng.random() < chance:
                    self._visit(window, director, scene, height, screen)
                    self._schedule(now)
                    return True
                if kind == "front" and window.label == "media" and self.energy > .45 and self._ready("dance", now, 150):
                    self._begin("dance", director, scene, now, height, screen)
                    return True
        if (self._near_since is not None and now - self._near_since > 1.4 and self._cursor_speed < 240
                and now >= self.annoyed_until and not self._greeted and self._ready("greet", now, 28)):
            self._greeted = True            # one hello per visit; a pointer left parked beside her is not a new one
            self.expression = ("affectionate" if self.affection > .3 else "amused", 5)
            self.activity = "saying hello to the pointer"
            director.play("wave", 4, manual=False)
            self._schedule(now)
            return True
        return False

    def _choose(self, director, scene, now, height, screen):
        floor, pose = director.attachment is None, director.rest_pose
        ledges = self.ledges(scene, height, screen)
        eager = self.pace.travel * (.45 if self.energy < .32 else 1) * (.6 if self.focused else 1)
        options = []
        if self.rng.random() < eager:
            if floor:
                options += [("wander", 3.), ("dash", 1.6 if self.energy > .55 else 0.), ("climb", 4. if ledges else 0.),
                            ("come", 1.3 if not self.user_away and now >= self.annoyed_until else 0.)]
            else:
                options += [("stroll", 2.2 if director.can_stroll(scene, height) else 0.),
                            ("down", 1.6 if now - self.arrived_at > 14 else .15),
                            ("climb", 1.6 if len(ledges) > 1 and now - self.arrived_at > 10 else 0.)]
        if not options or not any(weight for _, weight in options):
            options = [("fidget", 4.)]
            if pose == "idle":
                options += [("sit", 1.7), ("lie", .5), ("dance", .8 if self.energy > .5 else 0.)]
                if self._media:
                    options.append(("dance", 2.))
            elif pose == "sit":
                options += [("lie", 1.0), ("stand", 1.1 if floor else 0.)]
            else:
                options += [("sit", 1.2), ("nap", 1.6 if self.energy < .5 else .25)]
        fresh = [(name, weight) for name, weight in options if weight > 0 and name not in self.recent]
        options = fresh or [(name, weight) for name, weight in options if weight > 0] or [("fidget", 1.)]
        pick = self.rng.uniform(0, sum(weight for _, weight in options))
        for name, weight in options:
            pick -= weight
            if pick <= 0:
                break
        self.recent.append(name)
        return name

    def _schedule(self, now, scale=1.):
        low, high = self.pace.gap
        tired = 1.7 if self.energy < .3 else 1.
        self.next_at = now + self.rng.uniform(low, high) * scale * tired * (1.4 if self.focused else 1.)

    # ------------------------------------------------------------------ activities
    def ledges(self, scene, height, screen=None):
        """Window tops she could sit on right now, nearest display first."""
        found = [surface for surface in supporting_surfaces(scene, height=height, pose="sit")
                 if not surface.window_id.startswith("screen-floor:")
                 and surface.right - surface.left >= footprint(height, "sit") + 24]
        if screen is not None:
            here = [surface for surface in found if screen.x <= (surface.left + surface.right) / 2 <= screen.right]
            found = here or found
        return found

    def _begin(self, name, director, scene, now, height, screen):
        floor_y = screen.bottom - 6
        on_floor = director.attachment is None
        self._schedule(now)
        if name == "explore":
            ledges = self.ledges(scene, height, screen)
            name = "climb" if ledges and (on_floor or len(ledges) > 1) and self.rng.random() < .7 else "wander" if on_floor else "down"
        if name == "fidget":
            pose = director.rest_pose
            near = self._near_since is not None
            choices = {"idle": ["stretch", "yawn", "peek", "shrug", "peek"] + (["hop", "celebrate"] if self.pace.curiosity >= .5 else []),
                       "sit": ["sit_kick", "sit_stretch", "inspect", "sit_kick"] + (["sit_giggle"] if self.affection > .2 else []),
                       "lie": ["lie_kick", "lie_stretch", "lie_peek"]}[pose if pose in {"sit", "lie"} else "idle"]
            if self.energy < .35 and pose == "idle":
                choices = ["yawn", "stretch"]
            if near and now >= self.annoyed_until:
                choices.append({"sit": "sit_wave", "lie": "lie_wave"}.get(pose, "wave"))
            gesture = self.rng.choice(choices)
            self.activity = "fidgeting"
            director.play(gesture, GESTURES.get(gesture, 4.), manual=False)
            self._schedule(now, .7)
        elif name in {"sit", "stand"}:
            self.activity = {"sit": "taking a seat", "stand": "getting up"}[name]
            director.play({"sit": "sit", "stand": "idle"}[name], 1.2 if name == "stand" else 9, manual=False)
        elif name in {"lie", "nap"}:
            spot = None if on_floor else self._lie_spot(director, scene, height)
            if spot is False and name == "lie":
                return self._begin("fidget", director, scene, now, height, screen)
            if spot is False:
                # No room to stretch out up here: get down and sleep on the floor.
                self.plan.append(lambda: self._begin("nap", director, self._scene, self.clock(), height, screen))
                self.activity = "hopping down"
                director.hop_off(scene, height=height, direction=self.rng.choice((-1, 1)))
                return
            settle = (lambda: self._doze(director)) if name == "nap" else (lambda: director.play("lie", 9, manual=False))
            self.activity = "napping" if name == "nap" else "lying around"
            if spot is not None:
                self.plan.appendleft(settle)
                director.stroll(spot, scene, height=height)
            else:
                settle()
        elif name == "dance":
            self.activity = "dancing"
            self.expression = ("excited", 8)
            if director.rest_pose != "idle" and on_floor:
                self.plan.append(lambda: director.play("dance", 8, manual=False))
                director.play("idle", .8, manual=False)
            elif on_floor:
                director.play("dance", 8, manual=False)
            else:
                director.play("sit_kick", 4.6, manual=False)
        elif name == "wake":
            self.activity = "waking up"
            self.napping = False
            self.energy = max(self.energy, .6)
            if director.rest_pose == "lie":
                self.plan.append(lambda: director.play("sit" if director.attachment else "idle", 1.5, manual=False))
                self.plan.append(lambda: director.play("wave", 4, manual=False))
                director.play("lie_stretch", 4, manual=False)
            else:
                director.play("stretch", 4, manual=False)
        elif name == "down":
            if on_floor:
                return self._begin("wander", director, scene, now, height, screen)
            self.activity = "hopping down"
            director.hop_off(scene, height=height, direction=self.rng.choice((-1, 1)))
        elif name == "stroll":
            self.activity = "walking along a window"
            span = director.ledge_span(scene, height)
            x = director.position[0]
            far = [edge for edge in (span or ()) if abs(edge - x) > height * .7]
            if not far:
                return self._begin("fidget", director, scene, now, height, screen)
            edge = self.rng.choice(far)
            director.stroll(x + (edge - x) * self.rng.uniform(.55, 1.), scene, height=height)
        elif name == "climb":
            ledges = self.ledges(scene, height, screen)
            ledges = [surface for surface in ledges if surface.window_id != director.attachment] or ledges
            if not ledges:
                return self._begin("wander", director, scene, now, height, screen)
            surface = self.rng.choice(ledges)
            self._climb(surface, director, height)
        elif name in {"wander", "dash"}:
            if not on_floor:
                self.plan.append(lambda: self._begin(name, director, self._scene, self.clock(), height, screen))
                self.activity = "hopping down"
                director.hop_off(scene, height=height, direction=self.rng.choice((-1, 1)))
                return
            left, right = director.floor_span(scene, height)
            x = director.position[0]
            if name == "dash":
                target = left if x - left > right - x else right
                self.activity = "running around"
                self.expression = ("excited", 4)
                self.plan.append(lambda: director.play(self.rng.choice(("hop", "celebrate", "stretch")), 2.4, manual=False))
            else:
                reach = max(height * 1.2, (right - left) * .45)
                target = max(left, min(right, x + self.rng.uniform(-reach, reach)))
                if abs(target - x) < height * .6:
                    target = max(left, min(right, x + math.copysign(height * 1.1, target - x or self.rng.choice((-1, 1)))))
                self.activity = "wandering"
            self._walk_to(director, (target, floor_y), height, hurry=name == "dash")
        elif name == "come":
            self.activity = "coming over to the pointer"
            self._come(director, scene, height, screen)
        elif name == "play":
            self.activity = "chasing the pointer"
            self.play_until = now + 40
            self.expression = ("excited", 6)
            self._retarget_at = 0.
        self.arrived_at = now if name in {"climb", "stroll"} else self.arrived_at

    def _lie_spot(self, director, scene, height):
        """On a window top: None when she can lie where she is, an x to walk to first, or False for no room."""
        span = director.ledge_span(scene, height, pose="lie")
        if span is None:
            return False
        x = director.position[0]
        if span[0] <= x <= span[1]:
            return None
        return max(span[0], min(span[1], x)) if director.can_stroll(scene, height) else False

    def _doze(self, director):
        self.napping = True
        self.expression = ("sleepy", 8)
        self.plan.append(lambda: director.play("sleep", 30, manual=False))
        if director.rest_pose == "idle":
            self.plan.appendleft(lambda: director.play("lie", 3, manual=False))
            director.play("yawn", 4, manual=False)
        else:
            director.play("lie", 3, manual=False)

    def _walk_to(self, director, point, height, *, hurry=False, arrival="idle"):
        distance = abs(point[0] - director.position[0])
        director.move_to(point, speed=height * (1.05 if hurry or distance > height * 2.6 else .42), arrival=arrival, manual=False)

    def _climb(self, surface, director, height):
        half = footprint(height, "sit") / 2 + 6
        at = self.rng.uniform(surface.left + half, max(surface.left + half, surface.right - half))
        pose = "lie" if self.energy < .4 and surface.right - surface.left > footprint(height, "lie") + 24 else "sit"
        self.activity = "climbing onto a window"
        director.perch(surface, pose=pose, height=height, at=at, manual=False)
        self.arrived_at = self.clock()

    def _visit(self, window, director, scene, height, screen):
        """Go and have a look at a window: sit on it when its top is free, otherwise stand beside it."""
        ledge = next((surface for surface in self.ledges(scene, height, screen) if surface.window_id == window.id), None)
        if ledge and self.rng.random() < .6 and director.attachment != window.id:
            self._climb(ledge, director, height)
            self.activity = "going to look at a new window"
            return
        if director.attachment:
            self.activity = "peering at a window"
            director.play("inspect", 6, manual=False)
            return
        left, right = director.floor_span(scene, height)
        centre = window.rect.center
        target = max(left, min(right, centre[0] + self.rng.uniform(-.25, .25) * window.rect.w))
        self.activity = "going to look at a window"
        self.plan.append(lambda: (director.notice(centre, duration=6), director.play("peek", 4, manual=False)))
        self._walk_to(director, (target, screen.bottom - 6), height)

    def _come(self, director, scene, height, screen):
        if director.attachment:
            self.plan.append(lambda: self._come(director, self._scene, height, screen))     # the pointer as it is then
            director.hop_off(scene, height=height, direction=1 if scene.cursor[0] > director.position[0] else -1)
            return
        left, right = director.floor_span(scene, height)
        side = -1 if scene.cursor[0] > director.position[0] else 1
        target = max(left, min(right, scene.cursor[0] + side * height * .30))
        self.plan.append(lambda: director.play("wave", 4, manual=False))
        self._walk_to(director, (target, screen.bottom - 6), height, hurry=abs(target - director.position[0]) > height * 1.6)

    def _play(self, director, scene, now, height, screen):
        """Chase the pointer along the floor; celebrate when she catches up with it."""
        if director.attachment:
            if director.resting:
                director.hop_off(scene, height=height, direction=1 if scene.cursor[0] > director.position[0] else -1)
            return
        left, right = director.floor_span(scene, height)
        goal = max(left, min(right, scene.cursor[0]))
        gap = goal - director.position[0]
        caught = abs(gap) < height * .30
        if director.resting:
            if caught:
                if self._ready("caught", now, 3.2):
                    self.expression = ("amused", 3)
                    director.notice(scene.cursor, duration=3)
                    director.play(self.rng.choice(("hop", "celebrate", "wave", "reach")), 2.6, manual=False)
            else:
                self._walk_to(director, (goal, screen.bottom - 6), height, hurry=abs(gap) > height * .9)
                self._retarget_at = now + .45
        elif director.action in {"walk", "run"} and now >= self._retarget_at and director.target is not None:
            if abs(director.target[0] - goal) > height * .45:
                self._walk_to(director, (goal, screen.bottom - 6), height, hurry=abs(gap) > height * .9)
            self._retarget_at = now + .45
        if now + .1 >= self.play_until:
            self.activity = "catching her breath"

    def _far_side(self, director, scene, height, screen):
        left, right = director.floor_span(scene, height)
        return (left if scene.cursor[0] > (left + right) / 2 else right, screen.bottom - 6)

    def _away_from_cursor(self, director):
        return -1 if self._cursor and self._cursor[0] > director.position[0] else 1
