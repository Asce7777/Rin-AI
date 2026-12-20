"""Native body contracts, scene geometry and explicit interaction authorization.

No live UI Automation, desktop capture, browser, microphone or network access.
"""
import json
import math
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest

from avatar.world import Rect, Window, DesktopScene, physical_to_logical
from avatar.behavior import Director, ANIMATIONS
from avatar.native import NativeService
from avatar.settings import Settings, ROOT
from avatar.interaction import ButtonController, validate_intent, SAFE_LABEL, BLOCKED_APP, BLOCKED_TITLE


def scene(*windows):
    return DesktopScene([Rect(0,0,1920,1040)],list(windows),cursor=(500,500))


def test_ledges_are_visible_clipped_and_have_headroom():
    s=scene(Window("front",Rect(500,100,600,600)),Window("back",Rect(200,400,1200,500)))
    ledges=s.supports(body_width=150,headroom=250)
    assert [(l.window_id,l.left,l.right) for l in ledges]==[("back",200,500),("back",1100,1400)]
    assert ledges[0].fraction==pytest.approx(.125)
    assert not scene(Window("max",Rect(0,0,1920,1040))).supports()


def test_dpi_mapping_handles_negative_origin_and_monitor_local_scaling():
    physical=Rect(-2560,0,2560,1440);logical=Rect(-1706,0,1706,960)
    value=physical_to_logical(Rect(-1280,300,600,300),[(physical,logical)])
    assert value.x==pytest.approx(-853)
    assert value.y==pytest.approx(200)
    assert value.w==pytest.approx(399.84375)
    assert physical_to_logical(Rect(9000,0,10,10),[(physical,logical)]).x==9000


def test_attachment_tracks_window_then_returns_to_floor_when_it_closes():
    clock=[100.]
    d=Director(clock=lambda:clock[0],seed=2);d.autonomy=False
    d.position=(500,400)
    d.attachment="one";d.fraction=.5;d.action="sit"
    frame=d.tick(scene(Window("one",Rect(500,500,600,400))))
    assert frame["attached"] and frame["position"][0]>500
    before=d.position
    clock[0]+=.02
    d.tick(scene(Window("one",Rect(700,600,600,300))))
    assert d.position[0]>before[0] and d.position[1]>before[1]
    d.tick(scene())
    assert not d.attachment and d.action=="fall"
    clock[0]+=2
    d.tick(scene())
    assert d.position[1]==1034 and d.action=="land"
    clock[0]+=.7
    assert d.tick(scene())["action"]=="sit"


def test_perch_choreography_finishes_on_the_chosen_surface():
    clock=[0.]
    d=Director(clock=lambda:clock[0],seed=2);d.autonomy=False
    s=scene(Window("one",Rect(200,500,900,400)))
    d.tick(s);d.perch(s.supports()[0],pose="lie")
    visited=[]
    for _ in range(1200):
        clock[0]+=.02;f=d.tick(s);visited.append(f["action"])
    assert {"walk","climb","hop","lie"}<=set(visited)
    assert d.attachment=="one" and d.action=="lie"
    assert d.position[1]==pytest.approx(500)


def test_conversation_interrupts_autonomous_travel_and_a_calm_rin_sleeps_until_woken():
    clock=[0.]
    d=Director(clock=lambda:clock[0],seed=2);s=scene()
    d.mind.liveliness="calm"
    d.tick(s);d.move_to((400,1034));d.manual_until=0
    assert d.tick(s,engaged=True)["action"]=="idle"
    d.play("sleep",120,manual=False)
    clock[0]+=100;d.next_idle=0
    assert d.tick(s,phase="sleeping")["action"]=="sleep"
    clock[0]+=200
    assert d.tick(s,phase="sleeping")["action"]=="sleep"


def test_gestures_on_a_ledge_keep_attachment_and_leaving_climbs_down_first():
    clock=[0.]
    d=Director(clock=lambda:clock[0],seed=2)
    d.position=(500,500);d.attachment="one"
    d.play("wave",3)
    assert d.attachment=="one"
    d.move_to((800,1034))
    assert d.action=="climb" and not d.attachment
    assert [b.action for b in d.queue]==["walk","idle"]


def test_fully_occluded_ledge_is_released_instead_of_floating_over_another_app():
    d=Director(seed=2);d.autonomy=False;d.position=(600,500);d.attachment="back";d.action="sit"
    f=d.tick(scene(Window("front",Rect(0,0,1920,1040)),Window("back",Rect(300,500,600,400))))
    assert not f["attached"] and f["action"]=="fall"


def test_window_geometry_ignores_transparent_full_screen_monitoring_overlays(monkeypatch):
    import sys
    import avatar.environment as environment
    import ctypes
    import win32con
    rects={1:(0,0,1920,1080),2:(200,400,1200,900),3:(0,0,1920,1080)}
    def enum(callback,extra):
        for hwnd in (1,2,3):callback(hwnd,extra)
    monkeypatch.setitem(sys.modules,"win32gui",SimpleNamespace(GetForegroundWindow=lambda:2,IsWindowVisible=lambda h:True,IsIconic=lambda h:False,
        GetClassName=lambda h:"NormalWindow",GetWindowLong=lambda h,s:win32con.WS_EX_TRANSPARENT if h==1 else 0,
        GetWindowText=lambda h:"Monitoring HUD" if h==1 else "An application",GetWindowRect=lambda h:rects[h],EnumWindows=enum))
    monkeypatch.setattr(ctypes,"windll",SimpleNamespace(dwmapi=SimpleNamespace(DwmGetWindowAttribute=lambda *a:0),user32=SimpleNamespace(GetLastInputInfo=lambda *a:False)))
    s=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert [w.id for w in s.windows]==["2","3"]
    assert s.supports()[0].window_id=="2"


def test_autonomy_can_be_disabled_and_animation_values_are_validated():
    clock=[100.]
    d=Director(clock=lambda:clock[0],seed=2);d.autonomy=False
    d.next_idle=0
    assert d.tick(scene())["action"]=="idle"
    with pytest.raises(ValueError):d.play("execute-code")
    with pytest.raises(ValueError):d.play("wave",float("nan"))
    for action in ANIMATIONS:
        d.play(action,1)
        f=d.tick(scene())
        assert all(math.isfinite(v) for v in f["position"])


def test_fast_desktop_routes_run_and_normal_routes_walk():
    clock=[100.]
    d=Director(clock=lambda:clock[0],seed=2);d.autonomy=False
    d.tick(scene(),height=440)
    d.move_to((400,1034),speed=450)
    assert d.action=='run' and d.target==(400,1034)
    assert d.tick(scene())['travelling']
    d.move_to((800,1034),speed=180)
    assert d.action=='walk'
    d.play('run',3)
    assert not d.tick(scene())['travelling']
    with pytest.raises(ValueError):d.move_to((400,1034),speed=float('nan'))


def test_desktop_move_speed_reaches_presentation_and_rejects_nonfinite_values():
    from avatar.presentation import Presentation
    p=Presentation(440);p.command('move',{'position':'bottom-left','speed':450})
    assert p.status()['move_speed']==450
    with pytest.raises(ValueError):p.command('move',{'speed':float('inf')})


def test_native_command_queue_has_a_bound_and_shutdown_resolves_pending_work():
    service=NativeService(Settings())
    futures=[service.submit("animate",{"name":"wave"}) for _ in range(17)]
    assert service.commands.qsize()==16
    with pytest.raises(RuntimeError,match="queue is full"):futures[-1].result()
    service.stop()
    assert all(f.done() for f in futures)
    assert service.status()["renderer"]=="native3d"


@pytest.mark.parametrize("label,prompt",[("Play (k)","Please click play"),("Pause","pause the video"),("Next video","press next"),("Maximize","maximize this window")])
def test_button_request_must_name_a_supported_button(label,prompt):
    validate_intent(prompt,label)


@pytest.mark.parametrize("label,prompt",[("Send","click send"),("Play","read my screen"),("Pause","press play"),("Play","don't click play"),("Purchase","click purchase"),("Play","what happens when I click play?"),("Play","can you explain how to click play?")])
def test_unrequested_or_out_of_scope_button_actions_fail(label,prompt):
    with pytest.raises(ValueError):validate_intent(prompt,label)


def test_sensitive_windows_are_outside_the_playback_button_scope():
    for app in ["Code.exe","ChatGPT.exe","powershell.exe","WindowsTerminal.exe","Bitwarden.exe"]:
        assert BLOCKED_APP.search(app)
    assert BLOCKED_TITLE.search("Sign in to Example")
    assert BLOCKED_TITLE.search("Payment checkout")


def fake_controller(tmp_path,monkeypatch):
    import avatar.interaction as module
    class Store:
        def __init__(self,path):self.path=path
        def save(self,value):self.path.write_text(value)
        def load(self):return self.path.read_text() if self.path.exists() else None
    monkeypatch.setattr(module,"TokenStore",Store)
    clock=[100.]
    calls=[]
    def worker(action,payload=None):
        calls.append(action)
        if action=="inspect":return {"window":{"hwnd":123},"buttons":[{"label":"Play","bounds":[0,0,20,20]}]}
        if action=="probe":return {"center":[10,10]}
        return {"verification":"InvokePattern accepted"}
    controller=ButtonController(replace(Settings(),directory=tmp_path),worker=worker,clock=lambda:clock[0])
    return controller,clock,calls


def test_button_animation_precedes_revalidated_one_shot_invocation(tmp_path,monkeypatch):
    controller,clock,calls=fake_controller(tmp_path,monkeypatch)
    snapshot=controller.inspect()
    result=controller.invoke(snapshot["snapshot"],"0","click play",animate=lambda p:calls.append(("animated",p)))
    assert calls==["inspect","probe",("animated",[10,10]),"invoke"]
    assert result["invoked"]
    with pytest.raises(ValueError,match="unavailable"):
        controller.invoke(snapshot["snapshot"],"0","click play")


def test_expired_or_unrequested_targets_never_animate_or_invoke(tmp_path,monkeypatch):
    controller,clock,calls=fake_controller(tmp_path,monkeypatch)
    snapshot=controller.inspect()
    with pytest.raises(ValueError):controller.invoke(snapshot["snapshot"],"0","hello")
    assert calls==["inspect"]
    clock[0]+=31
    with pytest.raises(ValueError,match="expired"):controller.invoke(snapshot["snapshot"],"0","click play")
    assert calls==["inspect"]
    with pytest.raises(ValueError):controller.invoke("../../elsewhere","0","click play")


def test_changed_button_fails_before_visual_success_or_invocation(tmp_path,monkeypatch):
    controller,clock,calls=fake_controller(tmp_path,monkeypatch)
    snapshot=controller.inspect()
    def changed(action,payload):raise RuntimeError("The button moved or changed")
    controller.worker=changed
    with pytest.raises(RuntimeError,match="moved"):
        controller.invoke(snapshot["snapshot"],"0","click play",animate=lambda p:pytest.fail("Animated a stale target"))


def test_archived_prototype_glb_has_real_meshes_and_its_original_motion_clips():
    data=(ROOT/"assets/rin/models/rin-technician.glb").read_bytes()
    magic,version,length=struct.unpack_from("<4sII",data)
    assert magic==b"glTF" and version==2 and length==len(data)
    json_size,kind=struct.unpack_from("<II",data,12)
    assert kind==0x4e4f534a
    gltf=json.loads(data[20:20+json_size])
    assert len(gltf["meshes"])>80
    assert len(gltf["skins"])==8
    assert all(len(skin["joints"])>=2 for skin in gltf["skins"])
    assert {a["name"] for a in gltf["animations"]}==ANIMATIONS-{"run"}
    names={n.get("name") for n in gltf["nodes"]}
    assert {"Head","Hips","ShoulderL","KneeR","Instrument"}<=names
    for animation in gltf["animations"]:
        assert len(animation["channels"])>40
        for sampler in animation["samplers"]:
            assert gltf["accessors"][sampler["input"]]["count"]==gltf["accessors"][sampler["output"]]["count"]
    buffer_size=gltf["buffers"][0]["byteLength"]
    for view in gltf["bufferViews"]:
        assert view.get("byteOffset",0)+view["byteLength"]<=buffer_size
