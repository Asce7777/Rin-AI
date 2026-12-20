"""Pure direct-interaction geometry, mask validation and landing previews.

Releasing the pointer predicts a real supporting surface below the character.
Session rest spots remain available for explicitly authored geometry, but a
mouse release never fabricates one at an arbitrary screen coordinate.
"""
from dataclasses import dataclass
from collections import deque
import math
import uuid
from avatar.world import Rect,Window,Surface
from avatar.resting import headroom_ratio
from avatar.physics import predict_landing


class ReleaseVelocity:
    """Estimate a gentle toss from the last 120 ms of actual pointer movement.

    Stopping before release produces no throw. Duplicate timestamps, isolated
    jumps and stale events cannot create an enormous or non-finite velocity.
    Coordinates and output use logical pixels, matching the Qt desktop scene.
    """
    def __init__(self, window_s=.12, idle_s=.08):
        self.window_s=float(window_s)
        self.idle_s=float(idle_s)
        if not math.isfinite(self.window_s) or not math.isfinite(self.idle_s) or not 0<self.window_s<=.5 or not 0<=self.idle_s<=self.window_s:
            raise ValueError("Velocity history must be finite, positive and at most 500 ms")
        self.samples=deque(maxlen=32)
        self.last_movement=None

    def clear(self):
        self.samples.clear()
        self.last_movement=None

    def sample(self,point,when):
        try:
            x,y=map(float,point)
            when=float(when)
        except (TypeError,ValueError):
            self.clear();return False
        if not all(math.isfinite(value) for value in (x,y,when)):
            self.clear();return False
        if self.samples:
            previous,px,py=self.samples[-1]
            if when<previous:
                return False
            distance=math.hypot(x-px,y-py)
            interval=when-previous
            if distance>1200 or (interval>0 and distance>100 and distance/interval>12000):
                self.clear()  # a pointer warp is not a physical throw
            elif interval>max(.25,self.window_s*2):
                self.clear()
            elif when==previous:
                self.samples[-1]=(when,x,y)
                if distance>=.4:self.last_movement=when
                return True
            elif distance>=.4:
                self.last_movement=when
        self.samples.append((when,x,y))
        while len(self.samples)>2 and self.samples[0][0]<when-self.window_s:
            self.samples.popleft()
        return True

    def velocity(self,now,height=440):
        now=float(now);height=float(height)
        if not math.isfinite(now) or not math.isfinite(height) or height<=0:
            return (0.,0.)
        if self.last_movement is None or not 0<=now-self.last_movement<=self.idle_s:
            return (0.,0.)
        samples=[sample for sample in self.samples if now-self.window_s<=sample[0]<=now]
        if len(samples)<2 or samples[-1][0]-samples[0][0]<.008:
            return (0.,0.)
        # Recency-weighted least-squares is much less sensitive to event timing
        # than the final two pointer events, especially at high display rates.
        weights=[.5+max(0.,1-(now-sample[0])/self.window_s) for sample in samples]
        total=sum(weights)
        centre_t=sum(weight*(sample[0]-now) for weight,sample in zip(weights,samples))/total
        denominator=sum(weight*(sample[0]-now-centre_t)**2 for weight,sample in zip(weights,samples))
        if denominator<1e-10:return (0.,0.)
        result=[]
        for axis in (1,2):
            centre=sum(weight*sample[axis] for weight,sample in zip(weights,samples))/total
            result.append(sum(weight*(sample[0]-now-centre_t)*(sample[axis]-centre)
                              for weight,sample in zip(weights,samples))/denominator)
        return (max(-height*1.5,min(height*1.5,result[0])),
                max(-height*1.15,min(height*2.,result[1])))


class Reversals:
    """Counts back-and-forth pointer movement: ``sample`` is True once it has reversed direction
    ``turns`` times within ``within`` seconds, each leg at least ``travel`` pixels long."""
    def __init__(self,turns=3,within=1.6,travel=10):
        self.turns,self.within,self.travel=int(turns),float(within),float(travel)
        self.anchor=None;self.direction=0;self.times=deque(maxlen=16)

    def clear(self):
        self.anchor=None;self.direction=0;self.times.clear()

    def sample(self,x,when):
        try:x=float(x);when=float(when)
        except (TypeError,ValueError):return False
        if not math.isfinite(x) or not math.isfinite(when):
            self.clear();return False
        if self.anchor is None:
            self.anchor=x;return False
        delta=x-self.anchor
        if abs(delta)<self.travel:return False
        direction=1 if delta>0 else -1
        self.anchor=x
        if self.direction and direction!=self.direction:self.times.append(when)
        self.direction=direction
        while self.times and when-self.times[0]>self.within:self.times.popleft()
        if len(self.times)>=self.turns:
            self.clear();return True
        return False


def mask_rectangles(payload,width,height):
    """Validate WebChannel masks without importing any optional GUI libraries."""
    if not isinstance(payload,dict):raise ValueError("Invalid hit mask")
    sw,sh=payload.get("w"),payload.get("h")
    if type(sw)is not int or type(sh)is not int or not 1<=sw<=128 or not 1<=sh<=128:
        raise ValueError("Invalid hit mask dimensions")
    runs=payload.get("runs")
    if not isinstance(runs,list) or len(runs)>2048:raise ValueError("Hit mask is too complex")
    result=[]
    for run in runs:
        if not isinstance(run,list) or len(run)!=3 or any(type(v)is not int for v in run):raise ValueError("Invalid hit mask row")
        y,x0,x1=run
        if not 0<=y<sh or not 0<=x0<x1<=sw:raise ValueError("Invalid hit mask bounds")
        left=max(0,math.floor(x0*width/sw)-1);top=max(0,math.floor(y*height/sh)-1)
        right=min(width,math.ceil(x1*width/sw)+1);bottom=min(height,math.ceil((y+1)*height/sh)+1)
        result.append((left,top,right-left,bottom-top))
    return result


def stroke_zone(rectangles,share=.45):
    """Window rows (top, bottom) where rubbing the pointer back and forth counts as a pat.

    It is the top part of her silhouette, not of her window: sitting on the floor or lying
    down, her head is in the lower half of the window and a fixed band would miss all of her.
    """
    if not rectangles:return None
    top=min(rect[1] for rect in rectangles);bottom=max(rect[1]+rect[3] for rect in rectangles)
    return top,top+(bottom-top)*share


@dataclass
class RestSpot:
    id: str
    x: float
    y: float
    width: float
    window_id: str | None = None
    relative_x: float = 0
    relative_y: float = 0


class RestSpots:
    def __init__(self):
        self.spots=[]  # session-scoped HWND attachments, never stale across restarts

    def create(self,point,scene,height):
        x,y=point
        owner=next((w for w in scene.windows if w.rect.contains(x,y+2)),None)
        spot=RestSpot("rest:"+uuid.uuid4().hex,x,y,height*1.1)
        if owner:
            spot.window_id=owner.id
            spot.relative_x=(x-owner.rect.x)/owner.rect.w
            spot.relative_y=(y-owner.rect.y)/owner.rect.h
        self.spots.append(spot)
        self.spots=self.spots[-16:]
        return spot

    def refresh(self,scene):
        live=[];surfaces=[]
        for spot in self.spots:
            if spot.window_id:
                owner=scene.window(spot.window_id)
                if owner is None:
                    continue
                spot.x=owner.rect.x+owner.rect.w*spot.relative_x
                spot.y=owner.rect.y+owner.rect.h*spot.relative_y
                covering=next((w for w in scene.windows if w.rect.contains(spot.x,spot.y+2)),None)
                if covering and covering.id!=owner.id:
                    live.append(spot);continue
            live.append(spot)
            surfaces.append(Surface(spot.id,spot.x-spot.width/2,spot.x+spot.width/2,spot.y,"your chosen object",.5))
        self.spots=live
        scene.custom_surfaces=surfaces


def clamp_drop(point,scene,height,pose):
    if not all(math.isfinite(float(v)) for v in point):
        raise ValueError("Drop position must be finite")
    screen=next((s for s in scene.screens if s.contains(*point)),None)
    if screen is None:
        screen=min(scene.screens,key=lambda s:math.dist(s.center,point)) if scene.screens else Rect(0,0,1920,1080)
    margin=height*(.49 if pose=="lie" else .22)
    margin=min(margin,screen.w/2)
    top=min(screen.bottom-6,screen.y+height*headroom_ratio(pose))
    return (max(screen.x+margin,min(screen.right-margin,point[0])),max(top,min(screen.bottom-6,point[1])))


def drop_target(point,scene,height,pose,*,force_custom=False,velocity=(0,0)):
    """Prediction only: View must release at ``release_point``, not ``point``.

    ``force_custom`` is retained for source compatibility with older callers;
    Control no longer turns a release coordinate into an invisible platform.
    """
    contact=predict_landing(point,scene,height=height,pose=pose,velocity=velocity)
    return {"point":contact.point if contact else tuple(point),
            "release_point":tuple(point),"surface":contact.surface if contact and not contact.floor else None,
            "fraction":contact.fraction if contact else .5,"custom":False,
            "floor":bool(contact and contact.floor),"velocity":tuple(velocity),
            "fall_distance":max(0,contact.point[1]-point[1]) if contact else 0}
