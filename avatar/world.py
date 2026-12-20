"""Desktop geometry in logical pixels. No captures, text contents or input."""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self): return self.x + self.w
    @property
    def bottom(self): return self.y + self.h
    @property
    def center(self): return (self.x + self.w / 2, self.y + self.h / 2)
    def contains(self, x, y): return self.x <= x <= self.right and self.y <= y <= self.bottom
    def finite(self): return all(math.isfinite(v) for v in (self.x,self.y,self.w,self.h)) and self.w > 0 and self.h > 0


@dataclass(frozen=True)
class Window:
    id: str
    rect: Rect
    label: str = "window"
    foreground: bool = False


@dataclass(frozen=True)
class Surface:
    window_id: str
    left: float
    right: float
    y: float
    label: str = "window"
    fraction: float = .5


@dataclass
class DesktopScene:
    screens: list[Rect] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)  # front to back
    cursor: tuple[float,float] = (0,0)
    input_idle_s: float = 0
    captured_at: float = 0
    custom_surfaces: list[Surface] = field(default_factory=list)
    fullscreen: bool = False  # the foreground window covers a whole display (a game, a film)

    def supports(self, *, body_width=100, headroom=200):
        """Only exposed top-edge segments can support the character."""
        result = []
        for index, window in enumerate(self.windows[:64]):
            r = window.rect
            screen = next((s for s in self.screens if s.contains(*r.center)), None)
            if screen is None or r.y - screen.y < headroom:
                continue
            segments = [(max(r.x,screen.x), min(r.right,screen.right))]
            for other in self.windows[:index]:
                o = other.rect
                if not o.y <= r.y + 2 <= o.bottom:
                    continue
                clipped = []
                for lo, hi in segments:
                    if o.right <= lo or o.x >= hi:
                        clipped.append((lo,hi))
                    else:
                        if lo < o.x: clipped.append((lo,o.x))
                        if hi > o.right: clipped.append((o.right,hi))
                segments = clipped
            result.extend(Surface(window.id,lo,hi,r.y,window.label,((lo+hi)/2-r.x)/r.w) for lo,hi in segments if hi-lo >= body_width)
        for surface in self.custom_surfaces[:16]:
            screen=next((s for s in self.screens if s.contains((surface.left+surface.right)/2,surface.y)),None)
            if screen and surface.right-surface.left>=body_width and surface.y-screen.y>=headroom:
                result.append(surface)
        return result[:80]

    def window(self, identity):
        window=next((w for w in self.windows if w.id == identity), None)
        if window:return window
        surface=next((s for s in self.custom_surfaces if s.window_id==identity),None)
        return Window(identity,Rect(surface.left,surface.y,surface.right-surface.left,1),surface.label) if surface else None


def physical_to_logical(rect, mappings):
    """Transform relative to the containing monitor, including negative origins."""
    for physical, logical in mappings:
        if physical.contains(*rect.center):
            sx, sy = logical.w/physical.w, logical.h/physical.h
            return Rect(logical.x+(rect.x-physical.x)*sx, logical.y+(rect.y-physical.y)*sy, rect.w*sx, rect.h*sy)
    return rect
