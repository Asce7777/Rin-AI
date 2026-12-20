"""Direct interaction placement and pose contracts; no injected desktop input."""
import math
import pytest
from avatar.world import Rect,Window,DesktopScene
from avatar.pickup import RestSpots,drop_target,clamp_drop
from avatar.behavior import Director
from avatar.resting import contact_anchor
from avatar.pickup import mask_rectangles
from avatar.frame_gate import FrameGate


def scene(*windows):
    return DesktopScene([Rect(0,0,1920,1040)],list(windows))


def test_drop_snaps_to_visible_ledge_and_preserves_horizontal_grab_position():
    s=scene(Window("one",Rect(200,500,1000,400)))
    target=drop_target((400,480),s,440,"sit")
    assert not target["custom"]
    assert target["point"]==(400,500)
    assert target["fraction"]==pytest.approx(.2)


def test_hidden_ledge_does_not_capture_a_drop_and_control_does_not_invent_a_platform():
    s=scene(Window("front",Rect(0,0,1920,1040)),Window("behind",Rect(200,500,1000,400)))
    assert drop_target((400,480),s,440,"sit")["floor"]
    s=scene(Window("one",Rect(200,500,1000,400)))
    assert not drop_target((400,480),s,440,"sit",force_custom=True)["custom"]


def test_lying_drop_requires_enough_width_and_headroom():
    s=scene(Window("narrow",Rect(400,500,250,400)))
    assert drop_target((520,500),s,440,"lie")["floor"]
    assert drop_target((520,500),s,440,"sit")["surface"].window_id=="narrow"
    point=clamp_drop((5,5),s,440,"lie")
    assert point[0]>=440*.49 and point[1]>=440*.35
    with pytest.raises(ValueError):clamp_drop((float("nan"),0),s,440,"sit")


def test_drop_mapping_handles_negative_monitors_and_outside_desktop():
    s=DesktopScene([Rect(-1600,-200,1600,1000),Rect(0,0,1920,1040)])
    x,y=clamp_drop((-1500,-100),s,440,"sit")
    assert -1600<=x<=0 and -200<y<=800
    x,y=clamp_drop((9999,9999),s,440,"lie")
    assert x<=1920 and y<=1040


def test_object_rest_spot_tracks_parent_window_move_resize_and_closure():
    spots=RestSpots();s=scene(Window("one",Rect(200,300,1000,600)))
    spot=spots.create((700,600),s,440)
    spots.refresh(s)
    assert spot.window_id=="one" and s.window(spot.id)
    moved=scene(Window("one",Rect(400,400,800,400)));spots.refresh(moved)
    assert (spot.x,spot.y)==(800,600)
    assert moved.window(spot.id).rect.center[0]==800
    spots.refresh(scene())
    assert not spots.spots


def test_object_rest_spot_hides_when_its_window_is_covered():
    spots=RestSpots();s=scene(Window("one",Rect(200,300,1000,600)))
    spot=spots.create((700,600),s,440);spots.refresh(s)
    covered=scene(Window("cover",Rect(0,0,1920,1040)),Window("one",Rect(200,300,1000,600)))
    spots.refresh(covered)
    assert spots.spots and not covered.custom_surfaces
    assert covered.window(spot.id) is None


def test_rest_spot_storage_is_bounded_and_floor_spots_do_not_need_a_window():
    spots=RestSpots();s=scene()
    for i in range(50):spots.create((500+i,1000),s,440)
    spots.refresh(s)
    assert len(spots.spots)==16 and len(s.custom_surfaces)==16
    assert all(p.window_id is None for p in spots.spots)


def test_pickup_suppresses_autonomy_until_placement_and_resting_gestures_resume_pose():
    clock=[100.];d=Director(clock=lambda:clock[0],seed=2)
    d.position=(500,600);d.next_idle=0
    d.pickup();clock[0]+=300
    assert d.tick(scene(),"speaking")["action"]=="held"
    s=scene(Window("one",Rect(200,500,1000,400)))
    d.place((500,500),"lie","one",.3)
    assert not d.held
    d.play("wave",2)
    assert d.action=="lie_wave" and d.attachment=="one"
    clock[0]+=3
    assert d.tick(s)["action"]=="lie"
    d.place((500,500),"sit","one",.3);d.play("pet",2)
    assert d.action=="sit_giggle"
    clock[0]+=3
    assert d.tick(s)["action"]=="sit"


def test_pickup_stops_a_previous_choreography_without_replaying_it():
    d=Director(seed=2);s=scene(Window("one",Rect(200,500,1000,400)))
    d.tick(s);d.perch(s.supports()[0]);assert d.queue
    d.pickup();assert not d.queue and d.action=="held"
    d.place((500,500),"sit","one",.3)
    assert not d.queue and d.action=="sit"


def test_hit_mask_only_captures_rendered_silhouette_runs_and_stays_in_bounds():
    boxes=mask_rectangles({"w":10,"h":10,"runs":[[2,4,6],[3,4,6]]},500,400)
    assert boxes==[(199,79,102,42),(199,119,102,42)]
    assert mask_rectangles({"w":10,"h":10,"runs":[]},500,400)==[]
    assert mask_rectangles({"w":1,"h":1,"runs":[[0,0,1]]},500,400)==[(0,0,500,400)]


@pytest.mark.parametrize("value",[{},[],{"w":9999,"h":1,"runs":[]},{"w":10,"h":10,"runs":[[1,-1,5]]},{"w":10,"h":10,"runs":[[11,0,5]]},{"w":10,"h":10,"runs":[[1,7,5]]}])
def test_invalid_mask_never_expands_click_target_to_the_desktop(value):
    with pytest.raises(ValueError):mask_rectangles(value,500,400)


def test_gestures_keep_matching_contact_anchors():
    assert contact_anchor("sit_wave")==contact_anchor("sit")
    assert contact_anchor("lie_stretch")==contact_anchor("lie")
    assert contact_anchor("floor_sit")>contact_anchor("sit")


def test_stalled_renderer_cannot_accumulate_an_unbounded_queue_of_frames():
    gate=FrameGate();sent=[];callbacks=[]
    def dispatch(value,done):sent.append(value);callbacks.append(done)
    for i in range(10000):gate.send(i,dispatch)
    assert sent==[0]
    callbacks[0]()
    assert gate.send(10001,dispatch)
    assert sent==[0,10001]


def test_late_callback_from_old_renderer_does_not_unlock_a_new_pending_frame():
    gate=FrameGate();callbacks=[]
    def dispatch(value,done):callbacks.append(done)
    gate.send(1,dispatch);gate.reset();gate.send(2,dispatch)
    callbacks[0]()
    assert gate.pending
    callbacks[1]()
    assert not gate.pending
