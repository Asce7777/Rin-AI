"""Visible DWM support bounds with mocked Win32 APIs; no live GUI queries."""
import ctypes
import sys
from types import SimpleNamespace
import pytest

import avatar.environment as environment
from avatar.world import Rect


def setup_desktop(monkeypatch,*,frame=(208,408,1192,892),result=0,cloaked=0,handle=0x123400001234):
    fallback=[];calls=[]
    def get_rect(hwnd):
        fallback.append(hwnd)
        return (200,400,1200,900)
    def query(hwnd,attribute,pointer,size):
        calls.append((hwnd.value,attribute,size))
        if isinstance(result,Exception):raise result
        if attribute==14:
            ctypes.cast(pointer,ctypes.POINTER(ctypes.c_uint32)).contents.value=cloaked
        elif attribute==9 and frame is not None:
            value=ctypes.cast(pointer,ctypes.POINTER(environment._FrameRect)).contents
            value.left,value.top,value.right,value.bottom=frame
        return result
    native=SimpleNamespace(dwmapi=SimpleNamespace(DwmGetWindowAttribute=query),
                           user32=SimpleNamespace(GetLastInputInfo=lambda *_:False))
    monkeypatch.setattr(ctypes,"windll",native,raising=False)
    monkeypatch.setattr(environment,"os",SimpleNamespace(name="nt"))
    monkeypatch.setitem(sys.modules,"win32con",SimpleNamespace(GWL_EXSTYLE=-20,
        WS_EX_TRANSPARENT=0x20,WS_EX_NOACTIVATE=0x08000000,WS_EX_TOOLWINDOW=0x80))
    monkeypatch.setitem(sys.modules,"win32gui",SimpleNamespace(GetForegroundWindow=lambda:handle,
        IsWindowVisible=lambda _:True,IsIconic=lambda _:False,GetClassName=lambda _:"OrdinaryWindow",
        GetWindowLong=lambda *_:0,GetWindowText=lambda _:"An application",GetWindowRect=get_rect,
        EnumWindows=lambda callback,extra:callback(handle,extra)))
    return fallback,calls,native


def test_visible_dwm_frame_excludes_invisible_resize_borders(monkeypatch):
    fallback,calls,_=setup_desktop(monkeypatch)
    desktop=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert desktop.windows[0].rect==Rect(208,408,984,484)
    assert desktop.supports()[0].y==408
    assert not fallback
    assert all(hwnd==0x123400001234 for hwnd,_,_ in calls)
    assert calls==[(0x123400001234,14,4),(0x123400001234,9,16)]


def test_physical_dwm_bounds_are_mapped_after_query_on_a_negative_dpi_monitor(monkeypatch):
    setup_desktop(monkeypatch,frame=(-1800,450,-300,1350))
    mapping=[(Rect(-2560,0,2560,1440),Rect(-1706,0,1706,960))]
    desktop=environment.collect_scene([mapping[0][1]],(0,0),mappings=mapping)
    rect=desktop.windows[0].rect
    assert rect.x==pytest.approx(-1199.53125)
    assert rect.y==300 and rect.h==600
    assert rect.w==pytest.approx(999.609375)


@pytest.mark.parametrize("result,frame",[(0x80070005,(208,408,1192,892)),
    (OSError("DWM unavailable"),(208,408,1192,892)),(0,None),(0,(1200,900,200,400))])
def test_failed_or_invalid_dwm_bounds_fall_back_to_window_rect(monkeypatch,result,frame):
    fallback,_,_=setup_desktop(monkeypatch,result=result,frame=frame)
    desktop=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert desktop.windows[0].rect==Rect(200,400,1000,500)
    assert fallback==[0x123400001234]


def test_missing_dwm_api_still_collects_window_geometry(monkeypatch):
    fallback,_,native=setup_desktop(monkeypatch)
    native.dwmapi=SimpleNamespace()
    desktop=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert desktop.windows[0].rect==Rect(200,400,1000,500) and fallback


def test_cloaked_windows_are_excluded_before_frame_bounds_are_read(monkeypatch):
    fallback,calls,_=setup_desktop(monkeypatch,cloaked=3)
    desktop=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert not desktop.windows and not fallback
    assert [attribute for _,attribute,_ in calls]==[14]


def test_failed_cloak_query_does_not_trust_undefined_output(monkeypatch):
    fallback,_,_=setup_desktop(monkeypatch,result=0x80070005,cloaked=1)
    desktop=environment.collect_scene([Rect(0,0,1920,1040)],(0,0),mappings=[])
    assert desktop.windows and fallback
