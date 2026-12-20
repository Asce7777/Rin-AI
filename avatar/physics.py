"""Deterministic desktop gravity and swept contacts, in logical pixels.

The desktop is a set of monitor floors and exposed application-window tops.
Nothing in this module reads pixels or invents a platform at a release point.
It has no Qt dependencies, so physics can be exercised without a running GUI.
"""
from dataclasses import dataclass
import math

from avatar.resting import headroom_ratio
from avatar.world import Rect, Surface


@dataclass(frozen=True)
class Contact:
    point: tuple[float, float]
    surface: Surface
    fraction: float
    floor: bool = False


def _screens(scene):
    return [screen for screen in scene.screens if screen.finite()] or [Rect(0, 0, 1920, 1080)]


def _distance_squared(rect, point):
    x, y = point
    return max(rect.x - x, 0, x - rect.right) ** 2 + max(rect.y - y, 0, y - rect.bottom) ** 2


def screen_for(scene, point):
    """Use distance to monitor edges, rather than distance to their centres."""
    screens = _screens(scene)
    return next((screen for screen in screens if screen.contains(*point)),
                min(screens, key=lambda screen: _distance_squared(screen, point)))


def footprint(height, pose):
    return height * (.95 if pose in {"lie", "sleep"} else .32)


def supporting_surfaces(scene, *, height=440, pose="sit"):
    """Real, exposed top-edge segments, clipped separately on each monitor.

    A window spanning monitors may expose a usable ledge on either display.
    User-authored virtual rest spots are deliberately excluded from gravity.
    """
    screens = _screens(scene)
    width = footprint(height, pose)
    headroom = height * headroom_ratio(pose)
    result = []
    windows = scene.windows[:64]
    for index, window in enumerate(windows):
        rect = window.rect
        if not rect.finite():
            continue
        for screen in screens:
            if not screen.y + headroom <= rect.y <= screen.bottom - 6:
                continue
            lo, hi = max(rect.x, screen.x), min(rect.right, screen.right)
            if hi - lo < width:
                continue
            segments = [(lo, hi)]
            for other in windows[:index]:
                cover = other.rect
                if not cover.y <= rect.y + 2 <= cover.bottom:
                    continue
                clipped = []
                for left, right in segments:
                    if cover.right <= left or cover.x >= right:
                        clipped.append((left, right))
                    else:
                        if left < cover.x:
                            clipped.append((left, cover.x))
                        if cover.right < right:
                            clipped.append((cover.right, right))
                segments = clipped
                if not segments:
                    break
            result.extend(Surface(window.id, left, right, rect.y, window.label,
                                  ((left + right) / 2 - rect.x) / rect.w)
                          for left, right in segments if right - left >= width)
    # Floors are always physical screen boundaries, including negative origins.
    result.extend(Surface(f"screen-floor:{index}", screen.x, screen.right,
                          screen.bottom - 6, "desktop floor")
                  for index, screen in enumerate(screens))
    return result


def _contact(scene, surface, x):
    floor = surface.window_id.startswith("screen-floor:")
    owner = None if floor else next((window for window in scene.windows if window.id == surface.window_id), None)
    fraction = max(0, min(1, (x - owner.rect.x) / owner.rect.w)) if owner else .5
    return Contact((x, surface.y), surface, fraction, floor)


class FallingBody:
    """A capped throw followed by gravity, with continuous downward contact.

    Integration uses small bounded substeps and a swept collision test, so a
    slow renderer cannot tunnel through a narrow platform. The exact ballistic
    vertical displacement and exponential horizontal drag avoid frame-rate
    dependent acceleration. A suspended GUI catches up at most two seconds.
    """
    def __init__(self, point, *, height=440, pose="sit", velocity=(0, 0), ignore=None):
        if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
            raise ValueError("Release position must contain two finite values")
        if len(velocity) != 2 or not all(math.isfinite(float(value)) for value in velocity):
            raise ValueError("Release velocity must contain two finite values")
        if not math.isfinite(float(height)) or height <= 0:
            raise ValueError("Avatar height must be positive and finite")
        self.height = float(height)
        self.pose = "lie" if pose in {"lie", "sleep"} else "sit"
        self.position = tuple(float(value) for value in point)
        self.velocity = (max(-height * 1.5, min(height * 1.5, float(velocity[0]))),
                         max(-height * 1.15, min(height * 2, float(velocity[1]))))
        self.gravity = height * 5.8
        self.terminal = height * 4.8
        self.drag = 1.6
        self.elapsed = 0.
        self.contact = None
        self.impact = 0.
        # The window top she jumped from: she passes in front of it instead of landing back on it.
        self.ignore = ignore

    def _horizontal(self, scene, x, y):
        """Allow adjacent-monitor travel; constrain only exposed outer edges."""
        screens = _screens(scene)
        active = [screen for screen in screens if screen.y <= y <= screen.bottom]
        if not active:
            active = [screen_for(scene, (x, y))]
        intervals = sorted((screen.x, screen.right) for screen in active)
        merged = []
        for left, right in intervals:
            if merged and left <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        left, right = next(((left, right) for left, right in merged if left <= x <= right),
                           min(merged, key=lambda bounds: max(bounds[0] - x, 0, x - bounds[1])))
        margin = min(self.height * (.49 if self.pose == "lie" else .22), (right - left) / 2)
        bounded_x = max(left + margin, min(right - margin, x))
        return bounded_x, bounded_x != x

    def advance(self, scene, dt):
        if not math.isfinite(float(dt)) or dt < 0:
            raise ValueError("Physics step must be finite and non-negative")
        if self.contact:
            return self.contact
        remaining = min(2., float(dt))
        surfaces = [surface for surface in supporting_surfaces(scene, height=self.height, pose=self.pose)
                    if surface.window_id != self.ignore]
        half_width = footprint(self.height, self.pose) / 2
        # A dropped avatar already on/below a monitor floor settles immediately.
        x, y = self.position
        screen = screen_for(scene, (x, y))
        if y >= screen.bottom - 6 and self.velocity[1] >= 0:
            x, _ = self._horizontal(scene, x, screen.bottom - 6)
            floor = next(surface for surface in surfaces if surface.window_id.startswith("screen-floor:")
                         and surface.left <= x <= surface.right and surface.y == screen.bottom - 6)
            self._land(scene, floor, x, self.velocity[1])
            return self.contact
        # Also recognise an exact ledge release without introducing a tiny bounce.
        if self.velocity[1] >= 0:
            for surface in surfaces:
                if abs(surface.y - y) <= .5 and surface.left + half_width <= x <= surface.right - half_width:
                    self._land(scene, surface, x, self.velocity[1])
                    return self.contact
        while remaining > 1e-9:
            step = min(remaining, 1 / 120)
            remaining -= step
            x0, y0 = self.position
            vx, vy = self.velocity
            attenuation = math.exp(-self.drag * step)
            x1 = x0 + vx * (1 - attenuation) / self.drag
            x1, hit_wall = self._horizontal(scene, x1, y0)
            terminal_time = max(0., (self.terminal - vy) / self.gravity)
            accelerated_time = min(step, terminal_time)
            y1 = y0 + vy * accelerated_time + .5 * self.gravity * accelerated_time ** 2
            y1 += self.terminal * (step - accelerated_time)
            next_vy = min(self.terminal, vy + self.gravity * step)
            hits = []
            if y1 >= y0:
                for surface in surfaces:
                    if y0 - .001 <= surface.y <= y1 + .001:
                        # Downward crossing time. Substeps ensure the drag arc
                        # differs from this segment by considerably < 1 pixel.
                        fraction = max(0., min(1., (surface.y - y0) / max(1e-9, y1 - y0)))
                        cross_x = x0 + (x1 - x0) * fraction
                        floor = surface.window_id.startswith("screen-floor:")
                        margin = min(half_width, (surface.right - surface.left) / 2) if not floor else 0
                        if surface.left + margin <= cross_x <= surface.right - margin:
                            hits.append((fraction, surface, cross_x))
            if hits:
                fraction, surface, cross_x = min(hits, key=lambda item: item[0])
                self.elapsed += step * fraction
                self._land(scene, surface, cross_x, vy + self.gravity * step * fraction)
                return self.contact
            self.position = (x1, y1)
            self.velocity = (0. if hit_wall else vx * attenuation, next_vy)
            self.elapsed += step
        return None

    def _land(self, scene, surface, x, impact_speed):
        self.contact = _contact(scene, surface, x)
        self.position = self.contact.point
        self.impact = max(0., min(1., impact_speed / (self.height * 3.8)))
        self.velocity = (0., 0.)


def predict_landing(point, scene, *, height=440, pose="sit", velocity=(0, 0)):
    """Short deterministic preview; the actual trajectory rechecks live ledges."""
    body = FallingBody(point, height=height, pose=pose, velocity=velocity)
    # One advance recomputes geometry only once, then sweeps at 120 Hz. Avoid
    # rebuilding the same static ledges 240 times for every mouse-move hint.
    for _ in range(3):
        contact = body.advance(scene, 2.)
        if contact:
            return contact
    return None
