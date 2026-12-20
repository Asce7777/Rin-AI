"""Actual supporting geometry and frame-rate independent release trajectories."""
import math
import pytest

from avatar.behavior import Director
from avatar.physics import FallingBody, supporting_surfaces, predict_landing
from avatar.pickup import drop_target, ReleaseVelocity
from avatar.world import DesktopScene, Rect, Surface, Window


def scene(*windows, screens=None):
    return DesktopScene(screens or [Rect(0, 0, 1920, 1040)], list(windows))


def finish(body, desktop, dt=1/60):
    for _ in range(math.ceil(5/dt)):
        contact=body.advance(desktop,dt)
        if contact:
            return contact
    pytest.fail("Gravity did not find a supporting monitor floor")


def test_release_stays_at_the_grab_point_and_accelerates_before_contact():
    desktop=scene(Window("ledge",Rect(200,650,1000,300)))
    body=FallingBody((500,400))
    assert body.position==(500,400)
    assert body.advance(desktop,.1) is None
    assert body.position[1]==pytest.approx(412.76,abs=.002)
    assert body.velocity[1]==pytest.approx(255.2)
    first=body.position[1]
    body.advance(desktop,.1)
    assert body.position[1]-first>20
    contact=finish(body,desktop)
    assert contact.point==(500,650) and contact.surface.window_id=="ledge"
    assert not contact.floor and 0<body.impact<=1


def test_first_exposed_surface_below_wins_and_surfaces_above_are_not_magnetic():
    desktop=scene(Window("upper",Rect(200,400,1000,150)),Window("lower",Rect(200,700,1000,200)))
    assert predict_landing((600,450),desktop).surface.window_id=="lower"
    assert predict_landing((600,350),desktop).surface.window_id=="upper"


def test_fall_ignores_occluded_and_virtual_release_surfaces():
    desktop=scene(Window("front",Rect(0,0,1920,1040)),Window("behind",Rect(200,600,1000,400)))
    desktop.custom_surfaces=[Surface("rest:fake",200,1200,500)]
    contact=predict_landing((600,350),desktop)
    assert contact.floor and contact.point==(600,1034)
    assert all(surface.window_id!="rest:fake" for surface in supporting_surfaces(desktop))


def test_lying_width_is_checked_at_the_actual_crossing_coordinate():
    desktop=scene(Window("narrow",Rect(400,600,250,400)))
    assert predict_landing((520,350),desktop,pose="sit").surface.window_id=="narrow"
    assert predict_landing((520,350),desktop,pose="lie").floor
    # Enough total width is insufficient if the centre is at an exposed edge.
    desktop=scene(Window("wide",Rect(200,600,1000,400)))
    assert predict_landing((220,350),desktop,pose="sit").floor


def test_swept_collision_cannot_tunnel_through_a_ledge_on_a_slow_frame():
    desktop=scene(Window("ledge",Rect(200,600,1000,350)))
    body=FallingBody((600,350),velocity=(0,800))
    contact=body.advance(desktop,.7)
    assert contact and body.position==(600,600)


def test_free_flight_is_equivalent_at_30_60_and_144_hz():
    desktop=scene()
    positions=[]
    for fps in (30,60,144):
        body=FallingBody((600,400),velocity=(450,-120))
        for _ in range(round(.5*fps)):
            body.advance(desktop,1/fps)
        positions.append(body.position)
    for position in positions[1:]:
        assert position==pytest.approx(positions[0],abs=.002)


def test_throw_is_bounded_and_stops_at_the_outer_monitor_edge():
    body=FallingBody((1800,400),velocity=(1e12,1e12))
    assert body.velocity==(660,880)
    contact=finish(body,scene())
    assert contact.floor and contact.point[0]<=1920-440*.22
    assert all(math.isfinite(value) for value in body.position+body.velocity)


def test_negative_monitors_and_spanning_windows_have_real_collision_surfaces():
    desktop=scene(Window("spanning",Rect(-1000,450,1600,300)),
                  screens=[Rect(-1600,-200,1600,1000),Rect(0,0,1920,1040)])
    assert predict_landing((-700,100),desktop).point==(-700,450)
    assert predict_landing((300,400),desktop).surface.window_id=="spanning"
    assert predict_landing((-1400,400),desktop).point==(-1400,794)


def test_horizontal_throw_can_cross_a_connected_monitor_seam():
    desktop=scene(screens=[Rect(-1920,0,1920,1040),Rect(0,0,1920,1040)])
    body=FallingBody((-30,400),velocity=(500,0))
    contact=finish(body,desktop)
    assert contact.floor and contact.point[0]>0


def test_changed_windows_are_rechecked_during_the_actual_fall():
    body=FallingBody((600,400))
    assert body.advance(scene(Window("old",Rect(200,650,1000,300))),.1) is None
    contact=finish(body,scene(Window("new",Rect(200,800,1000,150))))
    assert contact.surface.window_id=="new" and contact.point[1]==800


def test_landing_preview_never_changes_the_release_point_or_creates_a_rest():
    target=drop_target((600,350),scene(Window("one",Rect(200,650,1000,300))),440,"sit",force_custom=True)
    assert target["release_point"]==(600,350)
    assert target["point"]==(600,650) and target["fall_distance"]==300
    assert not target["custom"]


def test_director_lands_recovers_and_resumes_the_requested_rest():
    now=[0.]
    director=Director(clock=lambda:now[0],seed=1);director.autonomy=False
    desktop=scene(Window("one",Rect(200,650,1000,300)))
    director.pickup();director.release((600,350),desktop,pose="lie")
    first=director.tick(desktop)
    assert first["action"]=="fall" and first["position"]==(600,350)
    actions=[]
    for _ in range(180):
        now[0]+=1/60;frame=director.tick(desktop,phase="speaking",engaged=True);actions.append(frame["action"])
    assert {"fall","land","lie"}<=set(actions)
    assert director.position==(600,650) and director.attachment=="one"
    assert frame["grounded"] and frame["landingPose"]=="lie"


def test_pickup_during_fall_cancels_gravity_without_replaying_a_landing():
    now=[0.];director=Director(clock=lambda:now[0]);desktop=scene()
    director.release((600,350),desktop)
    now[0]=.1;director.tick(desktop)
    director.pickup();held=director.position
    now[0]=20
    assert director.tick(desktop)["action"]=="held" and director.position==held
    assert director.falling is None and director.landing_pose is None


def test_losing_a_support_during_recovery_starts_a_fresh_fall():
    now=[0.];director=Director(clock=lambda:now[0]);director.autonomy=False
    desktop=scene(Window("one",Rect(200,600,1000,350)))
    director.release((600,600),desktop)
    assert director.tick(desktop)["action"]=="land"
    now[0]+=.1
    frame=director.tick(scene())
    assert frame["action"]=="fall" and not frame["attached"]
    assert director.position==(600,600)


def test_invalid_or_non_finite_release_values_fail_before_animation():
    for point,velocity in [((math.nan,0),(0,0)),((0,0),(math.inf,0)),((0,),(0,0))]:
        with pytest.raises(ValueError):FallingBody(point,velocity=velocity)
    body=FallingBody((500,400))
    for dt in (-1,math.inf,math.nan):
        with pytest.raises(ValueError):body.advance(scene(),dt)


@pytest.mark.parametrize("rate",[30,60,144])
def test_throw_sampler_recovers_pointer_speed_at_different_event_rates(rate):
    sampler=ReleaseVelocity()
    for step in range(rate+1):
        when=step/rate
        sampler.sample((600+300*when,500-150*when),when)
    assert sampler.velocity(1.,440)==pytest.approx((300,-150))
    assert len(sampler.samples)<=32


def test_pointer_stopped_before_release_has_no_residual_throw():
    sampler=ReleaseVelocity()
    sampler.sample((500,500),0);sampler.sample((530,520),.06)
    sampler.sample((530,520),.15)
    assert sampler.velocity(.15)==(0,0)
    # A release event at the same position must not reset the idle timer.
    sampler.sample((530,520),.16)
    assert sampler.velocity(.16)==(0,0)


def test_same_timestamps_and_stale_pointer_events_do_not_create_spikes():
    sampler=ReleaseVelocity()
    sampler.sample((500,500),0);sampler.sample((510,510),0)
    assert sampler.velocity(0)==(0,0)
    sampler.sample((520,520),.02)
    assert sampler.velocity(.02)==pytest.approx((500,500))
    assert sampler.sample((0,0),-.1) is False
    assert sampler.velocity(.02)==pytest.approx((500,500))


def test_pointer_warps_clear_velocity_and_extreme_normal_drag_is_capped():
    sampler=ReleaseVelocity()
    sampler.sample((500,500),0);sampler.sample((505,500),.02)
    sampler.sample((5000,5000),.03)
    assert sampler.velocity(.03)==(0,0)
    sampler.clear()
    sampler.sample((0,0),0);sampler.sample((100,100),.1)
    assert sampler.velocity(.1,200)==pytest.approx((300,400))
    sampler.sample((math.nan,0),.11)
    assert not sampler.samples and sampler.velocity(.11)==(0,0)


def test_floor_landing_pose_fits_the_monitor_without_a_lateral_recovery_snap():
    now=[0.];director=Director(clock=lambda:now[0]);director.autonomy=False
    desktop=scene()
    director.release((1800,350),desktop,pose="lie",velocity=(600,0))
    positions=[]
    for _ in range(180):
        now[0]+=1/60;frame=director.tick(desktop)
        if frame["action"] in {"land","lie"}:positions.append(frame["position"])
    assert positions and all(point==positions[0] for point in positions)
    assert positions[0][0]<=1920-440*.49
    assert frame["landingFloor"]
