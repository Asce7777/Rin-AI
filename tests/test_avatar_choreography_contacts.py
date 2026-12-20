"""Choreography contact continuity at low ledges and connected monitor seams."""
import pytest

from avatar.behavior import Director
from avatar.world import DesktopScene,Rect,Window


@pytest.mark.parametrize("pose,y",[("sit",300),("lie",200)])
def test_low_ledge_arrival_hop_reaches_its_contact_before_the_rest_pose_starts(pose,y):
    now=[0.];director=Director(clock=lambda:now[0],seed=1);director.autonomy=False
    scene=DesktopScene([Rect(0,0,1920,1040)],[Window("ledge",Rect(200,y,1000,600))])
    director.tick(scene)
    surface=next(surface for surface in scene.supports(headroom=0) if surface.window_id=="ledge")
    director.perch(surface,pose=pose)
    last_hop=None;arrival=None
    for _ in range(1800):
        now[0]+=1/120;frame=director.tick(scene)
        if frame["action"]=="hop":last_hop=frame["position"]
        elif last_hop is not None and frame["action"]==pose:
            arrival=frame["position"];break
    assert last_hop is not None and arrival is not None
    assert abs(last_hop[1]-y)<.2
    assert arrival[1]==pytest.approx(y)
    assert abs(arrival[1]-last_hop[1])<.2


def test_floor_walk_across_a_shared_monitor_seam_has_no_interior_margin_jump():
    now=[0.];director=Director(clock=lambda:now[0]);director.autonomy=False
    scene=DesktopScene([Rect(-1600,0,1600,1040),Rect(0,0,1920,1040)])
    director.position=(-200,1034);director.move_to((200,1034))
    points=[]
    for _ in range(180):
        now[0]+=1/60;points.append(director.tick(scene)["position"])
    assert points[-1]==(200,1034)
    assert all(point[1]==1034 for point in points)
    assert max(b[0]-a[0] for a,b in zip(points,points[1:]))<6
    assert all(a[0]<=b[0] for a,b in zip(points,points[1:]))


@pytest.mark.parametrize("origin,target",[((1500,1034),(2500,1434)),((2500,1434),(1500,1034))])
def test_cross_monitor_route_arrival_uses_the_new_display_floor_in_the_same_tick(origin,target):
    now=[0.];director=Director(clock=lambda:now[0]);director.autonomy=False
    scene=DesktopScene([Rect(0,0,1920,1040),Rect(1920,0,1920,1440)])
    director.position=origin;director.tick(scene);director.move_to(target)
    now[0]=10
    frame=director.tick(scene)
    assert frame["position"]==target
    assert frame["action"]=="idle"


def test_walk_still_keeps_a_margin_at_the_outer_desktop_edge():
    now=[0.];director=Director(clock=lambda:now[0]);director.autonomy=False
    scene=DesktopScene([Rect(0,0,1920,1040)])
    director.position=(1200,1034);director.move_to((1919,1034))
    now[0]=10
    assert director.tick(scene)["position"][0]==pytest.approx(1920-440*.22)
