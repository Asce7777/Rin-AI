"""Interruptible desktop choreography and attachments.

The Director moves her: walking, running, climbing a window's side, walking along its top,
hopping down, falling, landing, resting poses and gestures. What she chooses to do when left
alone is decided by ``avatar.life.Mind``; this module only carries it out.
"""
from dataclasses import dataclass
from collections import deque
import math
import random
import time

from avatar.life import Mind
from avatar.motion import bounded
from avatar.resting import EXTRA_ANIMATIONS, SITTING, LYING, rest_pose, headroom_ratio
from avatar.physics import FallingBody, screen_for, supporting_surfaces, footprint

ANIMATIONS = {"idle","walk","run","climb","sit","lie","sleep","wave","stretch","yawn","peek","dance","celebrate","shrug","inspect","hop","reach"}
ANIMATIONS |= EXTRA_ANIMATIONS
ANIMATIONS |= {"fall", "land"}
LOOPING = {"idle","walk","run","climb","sit","lie","sleep","dance","inspect"}
WALK_SPEED, RUN_SPEED, CLIMB_SPEED = .42, 1.05, .39       # body heights per second


@dataclass
class Beat:
    action: str
    duration: float
    target: tuple[float,float] | None = None
    window_id: str | None = None
    fraction: float = .5
    from_fraction: float | None = None      # set for a walk along the top of ``window_id``
    launch: float = 0.                      # speed she already has, as a multiple of this beat's average


def _travel_screen(scene,point):
    """Prefer the display under the travelling support point's x coordinate.

    During a route between unequal monitor floors the interpolated point can
    briefly be below the shorter display. Choosing solely by rectangle distance
    would select the taller neighbour before the point actually crossed over.
    """
    containing=next((screen for screen in scene.screens if screen.contains(*point)),None)
    if containing:return containing
    candidates=[screen for screen in scene.screens if screen.x<=point[0]<=screen.right]
    if candidates:
        return min(candidates,key=lambda screen:max(screen.y-point[1],0,point[1]-screen.bottom))
    return screen_for(scene,point)


def _horizontal_span(scene,point,height,pose,floor=None):
    """Margins belong to the outside of joined displays, not their seam.

    ``floor`` (a display's bottom edge) keeps only displays whose floor is level with it:
    a walk along the floor must not carry on into the air, or the wall, of a neighbour.
    """
    x,y=point
    headroom=height*headroom_ratio(pose)
    intervals=sorted((screen.x,screen.right) for screen in scene.screens
                     if screen.finite() and screen.y<=y and screen.bottom>=y-headroom
                     and (floor is None or abs(screen.bottom-floor)<=2))
    if not intervals:
        screen=screen_for(scene,point)
        return screen.x,screen.right
    merged=[]
    for left,right in intervals:
        if merged and left<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(right,merged[-1][1]))
        else:merged.append((left,right))
    return next(((left,right) for left,right in merged if left<=x<=right),
                min(merged,key=lambda bounds:max(bounds[0]-x,0,x-bounds[1])))


def gait_for(distance,height,*,hurry=False):
    """(action, seconds) for covering ``distance`` pixels on foot: a walk, or a run when it is far."""
    running=hurry or distance>height*2.6
    speed=height*(RUN_SPEED if running else WALK_SPEED)
    return ("run" if running else "walk"),max(.4,min(9.,distance/speed))


class Director:
    def __init__(self, *, clock=time.monotonic, seed=None):
        self.clock, self.rng = clock, random.Random(seed)
        self.action = "idle"
        self.started = self.clock()
        self.until = float("inf")
        self.position = None  # support point, not the transparent window corner
        self.origin = None
        self.target = None
        self.queue = deque(maxlen=8)
        self.attachment = None
        self.fraction = .5
        self.autonomy = True
        self.last_interaction = self.clock()
        self.mind = Mind(clock=self.clock, rng=self.rng)
        self.facing = 1
        self.manual_until = 0
        self.attention = None
        self.attention_until = 0
        self.last_phase = "idle"
        self.reason = "settled"
        self.rest_pose = "idle"
        self.held = False
        self.falling = None
        self.landing_pose = None
        self.landing_impact = 0.
        self.landing_floor = False
        self._last_tick = None
        self._tick_dt = 1 / 60
        self._tick_origin = None
        self._support_velocity = (0., 0.)
        self._height = 440.
        self._scene = None
        self._ledge = None            # (from fraction, to fraction) while walking along a window top
        self._edge_margin = None      # distance kept from the outer screen edge, eased between poses
        self._after_landing = None    # what to carry on with once she has landed
        self._route = None            # (window id, its rectangle) while she is on her way up onto a window
        self._launch = 0.             # see Beat.launch

    # The time of her next unprompted move belongs to her mind; kept here for callers and tests.
    @property
    def next_idle(self):
        return self.mind.next_at

    @next_idle.setter
    def next_idle(self, value):
        self.mind.next_at = value

    @property
    def resting(self):
        """True when nothing is in progress: no route, fall, gesture or carry."""
        return (self.until == float("inf") and self.target is None and self._ledge is None and not self.queue
                and self.falling is None and self.landing_pose is None and not self.held)

    def _start(self, beat, now):
        self.action, self.started, self.until = beat.action, now, now+beat.duration
        self.origin = self.position
        self.target = beat.target
        self._launch = beat.launch
        self.attachment, self.fraction = beat.window_id, beat.fraction
        self._ledge = None
        if beat.from_fraction is not None and beat.window_id:
            self._ledge = (beat.from_fraction, beat.fraction)
            self.fraction = beat.from_fraction
            if abs(beat.fraction-beat.from_fraction)>1e-6:
                self.facing = 1 if beat.fraction > beat.from_fraction else -1
        if beat.action in SITTING | LYING | {"idle"}:
            self.rest_pose=rest_pose(beat.action)
        if self.position and self.target and abs(self.target[0]-self.position[0])>3:
            self.facing = 1 if self.target[0] > self.position[0] else -1

    def airborne(self, scene=None):
        """Nothing under her: off a window, not carried or already falling, and above her display's floor."""
        scene = scene or self._scene
        if scene is None or self.position is None or self.attachment or self.held or self.falling is not None:
            return False
        return self.position[1] < _travel_screen(scene, self.position).bottom - 8

    def _come_down(self, then):
        """Part-way up a climb there is nothing to stand on: drop first, then carry on with ``then``."""
        if not self.airborne():
            return False
        self.release(self.position, self._scene, height=self._height, pose="sit", manual=False)
        self._after_landing = then
        return True

    def play(self, action, duration=6, *, manual=True):
        if action not in ANIMATIONS:
            raise ValueError("Unknown 3D animation")
        now = self.clock()
        # A wave must not cancel gravity and leave her suspended in mid-air.
        if self.falling is not None or self.landing_pose is not None:
            return
        if self._come_down(lambda: self.play(action, duration, manual=manual)):
            return
        variants={"sit":{"wave":"sit_wave","stretch":"sit_stretch","pet":"sit_giggle","peek":"inspect"},
                  "lie":{"wave":"lie_wave","stretch":"lie_stretch","pet":"lie_peek","peek":"lie_peek"}}
        action=variants.get(self.rest_pose,{}).get(action,action)
        if self.attachment and action in LYING and self.rest_pose!="lie" and self._scene is not None:
            # Up on a window she lies down only where she fits: she walks to such a spot first,
            # and where there is none she stays as she is rather than rolling off the edge.
            span,x=self.ledge_span(self._scene,self._height,pose="lie"),self.position[0]
            if span is None:return
            if not span[0]-2<=x<=span[1]+2:
                if self.stroll(max(span[0],min(span[1],x)),self._scene,height=self._height,manual=manual):
                    self.queue[-1]=Beat(action,bounded(duration,.5,120),window_id=self.attachment,fraction=self.queue[-1].fraction)
                return
        self.queue.clear()
        if manual:self._after_landing=None
        keep = self.attachment if action not in {"walk","run","climb","hop"} else None
        duration=bounded(duration,.5,120)
        self._start(Beat(action,duration,window_id=keep,fraction=self.fraction),now)
        if manual:
            self.manual_until = now+min(duration,30)
        self.reason = "requested" if manual else "idle variation"

    def pickup(self):
        self.held=True
        self.falling=None
        self.landing_pose=None
        self.landing_floor=False
        self._after_landing=None
        self.queue.clear()
        self.mind.touched("pickup")
        self._start(Beat("held",float("inf")),self.clock())
        self.reason="being carried"

    def place(self,point,pose,window_id,fraction=.5):
        self.held=False
        self.falling=None
        self.landing_pose=None
        self.landing_floor=False
        self._after_landing=None
        self.position=tuple(point)
        self.queue.clear()
        now=self.clock()
        self._start(Beat(pose,float("inf"),window_id=window_id,fraction=fraction),now)
        self.manual_until=now+15
        self.last_interaction=now
        self.next_idle=now+self.rng.uniform(30,55)
        self.mind.quiet_until=now+12
        self.reason="placed by you"

    def release(self, point, scene, *, height=440, pose="sit", velocity=(0, 0), manual=True, ignore=None):
        """Let go at the actual grab position; live physics chooses a support.

        ``pose`` selects the rest after the landing recovery. It never creates
        a platform and never teleports her to a predicted landing coordinate.
        ``ignore`` names the window top she is jumping off, so she clears it.
        """
        now = self.clock()
        body = FallingBody(point, height=height, pose=pose, velocity=velocity, ignore=ignore)
        self.held = False
        self.queue.clear()
        self._after_landing = None
        self.falling = body
        self.landing_pose = None
        self.landing_impact = 0.
        self.landing_floor = False
        self.position = body.position
        self.rest_pose = body.pose
        self._start(Beat("fall", float("inf")), now)
        if manual:
            self.manual_until = now + 15
            self.last_interaction = now
            self.next_idle = now + self.rng.uniform(12, 24)
            self.mind.quiet_until = now + 10
        self._last_tick = now
        self.reason = "falling to an exposed supporting surface"
        return self.position

    def hop_off(self, scene, *, height=440, direction=None, manual=False):
        """Jump down from the window she is on; gravity finds the next ledge or the floor."""
        if not self.attachment or self.position is None:
            return False
        direction = 1 if (direction or self.facing) > 0 else -1
        self.facing = direction
        self.release(self.position, scene, height=height, pose="sit", manual=manual, ignore=self.attachment,
                     velocity=(direction*height*.50, -height*.85))
        self.reason = "hopping down from a window"
        return True

    def _frame(self, scene, now, *, velocity=None, grounded=None):
        if velocity is None:
            velocity = tuple((value - old) / max(.001, self._tick_dt)
                             for value, old in zip(self.position, self._tick_origin or self.position))
            velocity = tuple(max(-4000., min(4000., value)) for value in velocity)
        focus = self.attention if now < self.attention_until else scene.cursor
        gaze = (0, 0)
        if focus:
            gaze = (max(-1, min(1, (focus[0] - self.position[0]) / 500)),
                    max(-1, min(1, (self.position[1] - self._height*.7 - focus[1]) / 450)))
        return {"action": self.action, "elapsed": max(0, now-self.started),
                "position": self.position, "facing": self.facing, "gaze": gaze,
                "travelling": (self.target is not None or self._ledge is not None) and self.action in {"walk","run"},
                "attached": bool(self.attachment), "reason": self.reason,
                "boredom": 0 if self.held else min(1, max(0, (now-self.last_interaction-25)/180)),
                "velocity": velocity, "grounded": (self.falling is None and self.action not in {"held","fall","climb","hop"}) if grounded is None else grounded,
                "fallSpeed": max(0., min(1., velocity[1] / max(1., getattr(self.falling, "height", 440.) * 3.8))),
                "fallProgress": min(1., max(0., (now-self.started)/.65)) if self.action == "fall" else 0.,
                "landingImpact": self.landing_impact if self.action == "land" else 0.,
                "landingPose": self.landing_pose or self.rest_pose,"landingFloor":self.landing_floor}

    def _advance_fall(self, scene, now, dt):
        body = self.falling
        contact = body.advance(scene, dt)
        self.position = body.position
        if abs(body.velocity[0]) > 20:
            self.facing = 1 if body.velocity[0] > 0 else -1
        if contact:
            self.landing_pose = body.pose
            self.landing_impact = body.impact
            self.landing_floor = contact.floor
            self.falling = None
            self._start(Beat("land", .68, window_id=None if contact.floor else contact.surface.window_id,
                             fraction=contact.fraction), now)
            self.reason = "soft landing on the desktop floor" if contact.floor else "soft landing on an exposed window ledge"
            if self.landing_impact > .8:
                self.mind.touched("hard_landing")
        return self._frame(scene, now, velocity=body.velocity, grounded=contact is not None)

    def _set_off(self, beat, now):
        """Begin a walk. From sitting or lying she gets to her feet first, where she is, instead of
        sliding along while she rises. Returns the seconds that takes."""
        if self.rest_pose=="idle":
            self._start(beat,now)
            return 0.
        rise=.9 if self.rest_pose=="lie" else .6
        self._start(Beat("idle",rise,window_id=self.attachment if beat.window_id else None,fraction=self.fraction),now)
        self.queue.append(beat)
        return rise

    def move_to(self, point, *, speed=180, arrival="idle", window_id=None, fraction=.5, manual=True):
        now=self.clock()
        speed=bounded(speed,40,700)
        if self._come_down(lambda:self.move_to(point,speed=speed,arrival=arrival,window_id=window_id,fraction=fraction,manual=manual)):
            return
        gait="run" if speed>self._height*.65 else "walk"
        self.falling=None
        self.landing_pose=None
        self._after_landing=None
        self.queue.clear()
        start=self.position or point
        distance=math.dist(start,point)
        attached=self.attachment
        if attached and abs(start[1]-point[1])>80:
            landing=(start[0],point[1])
            self._start(Beat("climb",max(.8,min(7,abs(start[1]-point[1])/110)),landing),now)
            self.queue.append(Beat(gait,max(.5,min(8,abs(start[0]-point[0])/speed)),point))
        elif attached:
            self._start(Beat(gait,max(.5,min(8,distance/speed)),point),now)
        else:
            duration,launch=max(.5,min(8,distance/speed)),0.
            if self.action in {"walk","run"} and self.target is not None and self._tick_origin is not None and distance>1:
                # Already on the move (chasing the pointer, say): keep the speed she has towards the
                # new place instead of stopping dead and setting off again.
                along=sum((now_-was)*(to-now_) for now_,was,to in zip(start,self._tick_origin,point))/(distance*max(.001,self._tick_dt))
                if along>0:
                    duration=max(.1,min(duration,3*distance/along))
                    launch=min(3.,along*duration/distance)
            self._set_off(Beat(gait,duration,point,launch=launch),now)
        # A resting arrival has no end: she stays until she, or you, decide otherwise.
        self.queue.append(Beat(arrival,float("inf") if arrival in {"idle","sit","lie"} else 120,window_id=window_id,fraction=fraction))
        if manual:self.manual_until=now+3
        self.reason="requested destination" if manual else "going for a walk"

    def floor_span(self, scene, height=None):
        """The stretch of desktop floor she can walk along from where she stands."""
        height=height or self._height
        screen=_travel_screen(scene,self.position or (0,0))
        left,right=_horizontal_span(scene,(self.position or (screen.x,0))[0:1]+(screen.bottom-6,),height,"idle",floor=screen.bottom)
        margin=min(height*.24,(right-left)/2)
        return left+margin,right-margin

    def ledge_span(self, scene, height=None, pose=None):
        """Where on her current window top she may stand or rest: (left x, right x), or None."""
        if not self.attachment or self.position is None:
            return None
        height=height or self._height
        half=footprint(height,pose or self.rest_pose)/2
        for surface in supporting_surfaces(scene,height=height,pose=pose or self.rest_pose):
            if surface.window_id==self.attachment and surface.left<=self.position[0]<=surface.right:
                left,right=surface.left+half+4,surface.right-half-4
                return (left,right) if right-left>height*.35 else None
        return None

    def _room_to_lie(self, scene, height):
        """The floor always has room; a window top only where a lying body fits under her."""
        if not self.attachment:
            return True
        span=self.ledge_span(scene,height,pose="lie")
        return span is not None and span[0]-2<=self.position[0]<=span[1]+2

    def can_stroll(self, scene, height=None):
        """A walk along the window top needs room to stand up under the top of the screen."""
        height=height or self._height
        if self.ledge_span(scene,height) is None:
            return False
        screen=_travel_screen(scene,self.position)
        return self.position[1]-screen.y>=height*headroom_ratio("idle")+2

    def stroll(self, x, scene, *, height=None, manual=False):
        """Walk along the top of the window she is on, then settle again."""
        height=height or self._height
        span=self.ledge_span(scene,height)
        window=scene.window(self.attachment) if self.attachment else None
        if span is None or window is None or not self.can_stroll(scene,height):
            return False
        now=self.clock()
        x=max(span[0],min(span[1],x))
        goal=(x-window.rect.x)/window.rect.w
        gait,duration=gait_for(abs(x-self.position[0]),height)
        pose="lie" if self.rest_pose=="lie" else "sit"
        self.queue.clear()
        rise=self._set_off(Beat(gait,duration,window_id=self.attachment,fraction=goal,from_fraction=self.fraction),now)
        self.queue.append(Beat(pose,float("inf"),window_id=self.attachment,fraction=goal))
        if manual:self.manual_until=now+rise+duration+1
        self.reason="walking along a window ledge"
        return True

    def perch(self, surface, *, pose="sit", height=440, at=None, manual=True):
        """Walk to a window's side, climb it, step onto its top, walk to a spot and settle."""
        if pose not in {"sit","lie","inspect","sleep"}:
            raise ValueError("Unsupported perch pose")
        now=self.clock()
        scene=self._scene
        if self.attachment and scene is not None and self.attachment==surface.window_id:
            # Already up there: move along it, or simply change how she is resting.
            if at is None or not self.stroll(at,scene,height=height,manual=manual):
                self.play(pose,120,manual=manual)
            return
        if self.attachment and scene is not None and self.attachment!=surface.window_id:
            # She is up on another window: get down first, then carry on from the floor.
            self.hop_off(scene,height=height,manual=manual)
            self._after_landing=lambda:self.perch(surface,pose=pose,height=height,at=at,manual=manual)
            return
        window=scene.window(surface.window_id) if scene is not None else None
        if window is not None and (abs(window.rect.y-surface.y)>3 or surface.left<window.rect.x-3 or surface.right>window.rect.right+3):
            return                  # a ledge remembered from before its window moved: there is nothing there now
        if pose in LYING and surface.right-surface.left<footprint(height,pose)+8:
            pose="sit"              # too short a top to stretch out on: sit there instead of rolling off
        if self._come_down(lambda:self.perch(surface,pose=pose,height=height,at=at,manual=manual)):
            return
        self.falling=None
        self.landing_pose=None
        self._after_landing=None
        middle=(surface.left+surface.right)/2
        start=self.position or (middle,surface.y+height)
        half=footprint(height,pose)/2
        low,high=surface.left+half+4,surface.right-half-4
        if window is None or low>high:
            # Without the window's own rectangle only the surface midpoint is known.
            side,entry,goal,walk=1,middle,middle,False
        else:
            goal=max(low,min(high,middle if at is None else at))
            left,right=_horizontal_span(scene,(start[0],start[1]),height,"idle")
            sides=[]
            for sign,edge in ((1,surface.right),(-1,surface.left)):
                column=edge+sign*height*.13
                inside=left+height*.22<=column<=right-height*.22
                sides.append((not inside,abs(column-start[0]),sign,edge))
            _,_,side,edge=min(sides)
            entry=max(low,min(high,edge-side*(half+6)))
            screen=_travel_screen(scene,(entry,surface.y))
            standing=surface.y-screen.y>=height*headroom_ratio("idle")+2
            walk=standing and abs(goal-entry)>height*.25
            if not walk:goal=entry
        edge=surface.right if side>0 else surface.left
        column=edge+side*height*.13
        approach=(column,start[1])
        fraction=lambda x:(x-window.rect.x)/window.rect.w if window is not None and window.rect.w else surface.fraction
        self.queue.clear()
        gait,duration=gait_for(abs(column-start[0]),height)
        self._set_off(Beat(gait,duration,approach),now)
        self.queue.append(Beat("climb",max(.7,min(6,abs(start[1]-surface.y)/(height*CLIMB_SPEED))),(column,surface.y+height*.55)))
        self.queue.append(Beat("hop",.85,(entry,surface.y)))
        if walk:
            stride,seconds=gait_for(abs(goal-entry),height)
            self.queue.append(Beat(stride,seconds,window_id=surface.window_id,fraction=fraction(goal),from_fraction=fraction(entry)))
        self.queue.append(Beat(pose,float("inf") if pose in {"sit","lie"} else 120,window_id=surface.window_id,fraction=fraction(goal)))
        # The route is fixed screen coordinates; the tick gives it up if this window moves or goes.
        self._route=(surface.window_id,window.rect) if window is not None else None
        if manual:self.manual_until=now+12
        self.reason="climbing to a visible window ledge"

    def notice(self, point, *, expression="curious", duration=8):
        self.attention=point
        self.attention_until=self.clock()+duration

    def tick(self, scene, phase="idle", *, height=440, engaged=False):
        now=self.clock()
        self._height=height
        self._scene=scene
        self._tick_dt=max(0., min(2., now-self._last_tick)) if self._last_tick is not None else 1/60
        self._last_tick=now
        self._tick_origin=self.position
        screen=screen_for(scene,self.position or (0,0))
        if self.position is None:
            self.position=(screen.right-height*.40,screen.bottom-6)
        self.mind.observe(self,scene,now,self._tick_dt,height)
        if self.held:
            return self._frame(scene,now,velocity=(0,0),grounded=False)
        if self.falling is not None:
            return self._advance_fall(scene,now,self._tick_dt)
        # Waiting for the wake word is time off: she may roam unless she is set to stay calm.
        off_duty=phase=="sleeping" and self.autonomy and self.mind.pace.off_duty
        busy=engaged or phase in {"processing","speaking"} or (phase=="sleeping" and not off_duty)
        if phase=="sleeping" and not off_duty and self.resting and self.action!="sleep":
            span=self.ledge_span(scene,height,pose="lie") if self.attachment else None
            if self._room_to_lie(scene,height):
                self._start(Beat("sleep",float("inf"),window_id=self.attachment,fraction=self.fraction),now)
            elif span is not None:
                # Sitting too near the end of a window top to stretch out: move along it first.
                self.stroll(max(span[0],min(span[1],self.position[0])),scene,height=height,manual=True)
        if busy:
            self.last_interaction=now
            self.next_idle=max(self.next_idle,now+(4 if phase!="sleeping" else 20))
            self.mind.plan.clear();self.mind.play_until=0
            if self.action in {"walk","run","climb","dance","stretch","yawn"} and now>=self.manual_until:
                self.queue.clear()
                if self.attachment:
                    # Stopped part-way along a window top: sit where she is.
                    self._start(Beat("sit",float("inf"),window_id=self.attachment,fraction=self.fraction),now)
                elif self.position[1]<screen.bottom-height*.15:
                    self.release(self.position,scene,height=height,pose=self.rest_pose)
                    return self._advance_fall(scene,now,0)
                else:
                    self._start(Beat("idle",float("inf")),now)
                self.reason="attending to the conversation"
        if self._route is not None:
            pending=next((beat for beat in self.queue if beat.window_id),None)
            if self.attachment or pending is None or pending.window_id!=self._route[0]:
                self._route=None        # she is up there, or the route was replaced by something else
            else:
                window,was=scene.window(self._route[0]),self._route[1]
                if window is None or max(abs(window.rect.x-was.x),abs(window.rect.y-was.y),abs(window.rect.w-was.w))>3:
                    # The window she was heading for has gone or moved. Climbing on where it used to be,
                    # then jumping to wherever it went, is worse than giving the trip up.
                    self._route=None
                    self.queue.clear()
                    if window is not None:self.notice(window.rect.center,duration=3)
                    if self.position[1]<screen.bottom-height*.15:
                        self.release(self.position,scene,height=height,pose="sit",manual=False)
                        self.reason="the window she was climbing moved away; dropping back down"
                        return self._advance_fall(scene,now,0)
                    self._start(Beat("idle",float("inf")),now)
                    self.reason="the window she was heading for moved away"
        if self.attachment:
            if self._ledge is not None:
                progress=max(0,min(1,(now-self.started)/max(.001,self.until-self.started)))
                eased=progress*progress*(3-2*progress)
                self.fraction=self._ledge[0]+(self._ledge[1]-self._ledge[0])*eased
            window=scene.window(self.attachment)
            supports=supporting_surfaces(scene,height=height,pose=self.landing_pose or self.rest_pose)
            goal_x=window.rect.x+window.rect.w*self.fraction if window else 0
            half_width=footprint(height,self.landing_pose or self.rest_pose)/2
            exposed=any(s.window_id==self.attachment and s.left+half_width<=goal_x<=s.right-half_width for s in supports)
            if window is None or not exposed:
                self.release(self.position,scene,height=height,pose=self.landing_pose or self.rest_pose,
                             velocity=self._support_velocity)
                self.reason="support moved away or became covered; falling to the next exposed surface"
                return self._advance_fall(scene,now,0)
            else:
                goal=(window.rect.x+window.rect.w*self.fraction,window.rect.y)
                self._support_velocity=tuple(max(-height,min(height,(value-old)/max(.001,self._tick_dt)))
                                             for value,old in zip(goal,self.position))
                # A supporting ledge and its contact point move together. An
                # eased positional lag would leave her hovering beside it.
                self.position=goal
        elif self.target is not None and self.origin is not None:
            progress=max(0,min(1,(now-self.started)/max(.001,self.until-self.started)))
            # Ease in and out; a beat that replaces a walk under way starts at the speed she had.
            eased=progress*progress*(3-2*progress)+self._launch*progress*(1-progress)**2
            self.position=tuple(a+(b-a)*eased for a,b in zip(self.origin,self.target))
        # A directed path may have crossed onto another monitor this frame.
        # Every arrival, floor and final clamp must use its current display.
        screen=_travel_screen(scene,self.position)
        if now>=self.until:
            if self.landing_pose is not None:
                pose=self.landing_pose
                self.landing_pose=None
                self._start(Beat(pose,float("inf"),window_id=self.attachment,fraction=self.fraction),now)
                self.reason="settled after landing"
                if self._after_landing is not None:
                    resume,self._after_landing=self._after_landing,None
                    resume()
            elif self.queue:
                self._start(self.queue.popleft(),now)
            elif phase=="sleeping" and not off_duty and self._room_to_lie(scene,height):
                self._start(Beat("sleep",float("inf"),window_id=self.attachment,fraction=self.fraction),now)
            else:
                keep=self.attachment
                if not keep and self.position[1]<screen.bottom-height*.15:
                    self.release(self.position,scene,height=height,pose=self.rest_pose,manual=False)
                    self.reason="settling onto a supporting surface"
                    return self._advance_fall(scene,now,0)
                self._start(Beat(self.rest_pose if self.rest_pose in {"sit","lie"} else "sit" if keep else "idle",float("inf"),window_id=keep,fraction=self.fraction),now)
        if (not busy and now>=self.manual_until and self.falling is None and self.landing_pose is None
                and (self.autonomy or self.mind.wanted or self.mind.plan or now<self.mind.play_until)):
            self.mind.act(self,scene,now,height,screen)
            if self.falling is not None:
                return self._advance_fall(scene,now,0)
        # Keep the whole head on-screen. Perched poses use the seat as support.
        if not self.attachment:
            support_pose=self.landing_pose or self.action
            # A perch's final hop folds into its queued contact pose. Using
            # standing headroom here would pin it above a low ledge, then
            # produce a visible vertical jump when the sitting beat begins.
            if self.action=="hop" and self.target is not None and self.queue:
                arrival=next((beat for beat in self.queue if beat.action in SITTING|LYING),self.queue[0])
                if arrival.window_id and arrival.action in SITTING|LYING and self.queue[0].from_fraction is None:
                    support_pose=arrival.action
            min_y=min(screen.bottom-6,screen.y+height*headroom_ratio(support_pose))
            left,right=_horizontal_span(scene,self.position,height,support_pose)
            # Lying down needs more room than standing. Ease between the two so that lying
            # down near a screen edge slides her inward instead of snapping her there.
            lying=self.action in LYING or (self.action in {"fall","land"} and (self.landing_pose or self.rest_pose)=="lie")
            wanted=height*(.49 if lying else .22)
            step=height*.9*self._tick_dt
            self._edge_margin=wanted if self._edge_margin is None else self._edge_margin+max(-step,min(step,wanted-self._edge_margin))
            margin=min(self._edge_margin,(right-left)/2)
            self.position=(max(left+margin,min(right-margin,self.position[0])),max(min_y,min(screen.bottom-6,self.position[1])))
            # Off a window, going nowhere and above the floor: nothing holds her up, so she falls.
            if self.target is None and self.landing_pose is None and self.position[1]<screen.bottom-8:
                self.release(self.position,scene,height=height,pose=self.rest_pose,manual=False)
                self.reason="nothing under her; falling to the next supporting surface"
                return self._advance_fall(scene,now,0)
        return self._frame(scene,now)
