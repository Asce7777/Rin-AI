"""Native notification lifecycle tested with fakes; no desktop hooks installed."""
import ctypes
import gc
import threading
import weakref
import pytest

import avatar.scene_events as events


class Function:
    def __init__(self,function):
        self.function=function

    def __call__(self,*args):
        return self.function(*args)


class User32:
    def __init__(self,*,fail_at=None):
        self.installed=[]
        self.callbacks={}
        self.removed=[]
        self.processes={}
        self.roots={}
        self.fail_at=fail_at
        self.fail_unhook=False
        self.SetWinEventHook=Function(self.install)
        self.UnhookWinEvent=Function(self.unhook)
        self.GetWindowThreadProcessId=Function(self.process)
        self.GetAncestor=Function(lambda hwnd,flag:self.roots.get(hwnd,hwnd))

    def install(self,first,last,module,callback,pid,thread,flags):
        self.installed.append((first,last,module,pid,thread,flags))
        if len(self.installed)==self.fail_at:return 0
        handle=0x123456780000+len(self.installed)
        self.callbacks[handle]=(first,last,callback)
        return handle

    def unhook(self,handle):
        if self.fail_unhook:return 0
        self.removed.append(handle)
        self.callbacks.pop(handle,None)
        return 1

    def process(self,hwnd,pointer):
        ctypes.cast(pointer,ctypes.POINTER(ctypes.c_uint32)).contents.value=self.processes.get(hwnd,999)
        return 12

    def emit(self,event,hwnd=0xABCD00001234,object_id=0,child_id=0):
        for hook,(first,last,callback) in list(self.callbacks.items()):
            if first<=event<=last:
                callback(hook,event,hwnd,object_id,child_id,12,1000)


@pytest.fixture
def watcher():
    api=User32();watcher=events.SceneEvents(user32=api,process_id=123)
    yield api,watcher
    api.fail_unhook=False
    assert watcher.close()


def test_native_hook_signatures_preserve_64_bit_handles_and_skip_own_process(watcher):
    api,watcher=watcher
    assert watcher.active and watcher.complete and len(api.callbacks)==7
    assert api.SetWinEventHook.restype is ctypes.c_void_p
    assert api.UnhookWinEvent.argtypes==[ctypes.c_void_p]
    assert all(flags==events.WINEVENT_SKIPOWNPROCESS for *_,flags in api.installed)
    assert all(pid==thread==0 and module is None for _,_,module,pid,thread,_ in api.installed)
    watcher.consume();api.emit(events.EVENT_OBJECT_LOCATIONCHANGE)
    assert watcher.consume()
    assert all(handle>2**32 for handle in watcher._hooks)


def test_many_geometry_events_coalesce_into_one_dirty_refresh(watcher):
    api,watcher=watcher
    assert watcher.consume() and not watcher.consume()
    before=watcher.generation
    for _ in range(1000):api.emit(events.EVENT_OBJECT_LOCATIONCHANGE)
    assert watcher.generation==before+1000
    assert watcher.consume() and not watcher.consume()


@pytest.mark.parametrize("event",[events.EVENT_SYSTEM_FOREGROUND,events.EVENT_SYSTEM_MOVESIZESTART,
    events.EVENT_SYSTEM_MOVESIZEEND,events.EVENT_SYSTEM_MINIMIZESTART,events.EVENT_SYSTEM_MINIMIZEEND,
    events.EVENT_OBJECT_CREATE,events.EVENT_OBJECT_DESTROY,events.EVENT_OBJECT_SHOW,events.EVENT_OBJECT_HIDE,
    events.EVENT_OBJECT_REORDER,events.EVENT_OBJECT_CLOAKED,events.EVENT_OBJECT_UNCLOAKED])
def test_window_visibility_zorder_and_lifecycle_changes_invalidate(watcher,event):
    api,watcher=watcher;watcher.consume()
    api.emit(event)
    assert watcher.consume()


def test_child_elements_caret_and_own_process_events_do_not_trigger_refresh(watcher):
    api,watcher=watcher;watcher.consume()
    for object_id,child_id in [(-8,0),(-4,0),(0,1)]:
        api.emit(events.EVENT_OBJECT_LOCATIONCHANGE,object_id=object_id,child_id=child_id)
    own=0x100000000123;api.processes[own]=123
    api.emit(events.EVENT_OBJECT_LOCATIONCHANGE,hwnd=own)
    child=0x100000000456;api.roots[child]=0x100000000789
    api.emit(events.EVENT_OBJECT_LOCATIONCHANGE,hwnd=child)
    assert not watcher.consume()


def test_desktop_switch_with_no_window_handle_still_invalidates(watcher):
    api,watcher=watcher;watcher.consume()
    api.emit(events.EVENT_SYSTEM_DESKTOPSWITCH,hwnd=None)
    assert watcher.consume()
    api.emit(events.EVENT_OBJECT_LOCATIONCHANGE,hwnd=None)
    assert not watcher.consume()


def test_destroyed_handle_and_native_lookup_failures_safely_invalidate(watcher):
    api,watcher=watcher;watcher.consume()
    destroyed=0x123400000000;api.roots[destroyed]=0;api.processes[destroyed]=0
    api.emit(events.EVENT_OBJECT_DESTROY,hwnd=destroyed)
    assert watcher.consume()
    def failed(*_):raise OSError("Already destroyed")
    api.GetAncestor.function=failed
    api.emit(events.EVENT_OBJECT_DESTROY,hwnd=destroyed)
    assert watcher.consume()


def test_partial_hook_failure_keeps_polling_and_cleanup_usable():
    api=User32(fail_at=2);watcher=events.SceneEvents(user32=api)
    try:
        assert watcher.active and not watcher.complete and watcher.error
        assert watcher.consume() and not watcher.consume()
        api.emit(events.EVENT_SYSTEM_FOREGROUND)
        assert watcher.consume()
    finally:
        assert watcher.close()
    assert not api.callbacks and len(api.removed)==6


def test_unavailable_native_api_degrades_without_optional_gui_dependencies():
    watcher=events.SceneEvents(user32=object())
    assert not watcher.active and watcher.error
    assert watcher.consume() and not watcher.consume()
    assert watcher.close()


def test_close_is_idempotent_and_keeps_callback_pinned_until_native_unhook(watcher):
    api,watcher=watcher
    assert events._PINNED[id(watcher)] is watcher
    api.fail_unhook=True
    assert not watcher.close()
    assert watcher._callback is not None and events._PINNED[id(watcher)] is watcher
    before=watcher.generation
    api.emit(events.EVENT_OBJECT_LOCATIONCHANGE)
    assert watcher.generation==before
    api.fail_unhook=False
    assert watcher.close() and watcher.close()
    assert id(watcher) not in events._PINNED and watcher._callback is None
    assert len(api.removed)==7 and not api.callbacks


def test_wrong_thread_cannot_unhook_an_active_gui_thread_registration(watcher):
    api,watcher=watcher;result=[]
    thread=threading.Thread(target=lambda:result.append(watcher.close()))
    thread.start();thread.join()
    assert result==[False] and watcher.active and not api.removed
    assert watcher.close()


def test_native_callback_is_pinned_even_if_python_caller_loses_its_reference():
    api=User32();watcher=events.SceneEvents(user32=api)
    reference=weakref.ref(watcher);identity=id(watcher)
    del watcher;gc.collect()
    assert reference() is events._PINNED[identity]
    assert reference().close()
    gc.collect()
    assert reference() is None
