"""Read-only Windows notifications for invalidating cached desktop geometry.

Create and close ``SceneEvents`` on the Qt GUI thread. Out-of-context WinEvent
callbacks are delivered by that thread's existing Windows message loop. They
only coalesce geometry/visibility changes; no capture, window text, accessibility
content or input injection occurs here. Keep periodic polling as a fallback.

API contracts:
https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwineventhook
https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-unhookwinevent
https://learn.microsoft.com/en-us/windows/win32/winauto/event-constants
"""
import ctypes
import os
import threading


EVENT_SYSTEM_FOREGROUND = 0x0003
EVENT_SYSTEM_MOVESIZESTART = 0x000A
EVENT_SYSTEM_MOVESIZEEND = 0x000B
EVENT_SYSTEM_MINIMIZESTART = 0x0016
EVENT_SYSTEM_MINIMIZEEND = 0x0017
EVENT_SYSTEM_DESKTOPSWITCH = 0x0020
EVENT_OBJECT_CREATE = 0x8000
EVENT_OBJECT_DESTROY = 0x8001
EVENT_OBJECT_SHOW = 0x8002
EVENT_OBJECT_HIDE = 0x8003
EVENT_OBJECT_REORDER = 0x8004
EVENT_OBJECT_LOCATIONCHANGE = 0x800B
EVENT_OBJECT_CLOAKED = 0x8017
EVENT_OBJECT_UNCLOAKED = 0x8018
WINEVENT_OUTOFCONTEXT = 0x0000
WINEVENT_SKIPOWNPROCESS = 0x0002
OBJID_WINDOW = 0
CHILDID_SELF = 0
GA_ROOT = 2

_SYSTEM_EVENTS = {EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_MOVESIZESTART,
                  EVENT_SYSTEM_MOVESIZEEND, EVENT_SYSTEM_MINIMIZESTART,
                  EVENT_SYSTEM_MINIMIZEEND, EVENT_SYSTEM_DESKTOPSWITCH}
_OBJECT_EVENTS = {EVENT_OBJECT_CREATE, EVENT_OBJECT_DESTROY, EVENT_OBJECT_SHOW,
                  EVENT_OBJECT_HIDE, EVENT_OBJECT_REORDER, EVENT_OBJECT_LOCATIONCHANGE,
                  EVENT_OBJECT_CLOAKED, EVENT_OBJECT_UNCLOAKED}
_EVENTS = _SYSTEM_EVENTS | _OBJECT_EVENTS
_RANGES = ((EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND),
           (EVENT_SYSTEM_MOVESIZESTART, EVENT_SYSTEM_MOVESIZEEND),
           (EVENT_SYSTEM_MINIMIZESTART, EVENT_SYSTEM_MINIMIZEEND),
           (EVENT_SYSTEM_DESKTOPSWITCH, EVENT_SYSTEM_DESKTOPSWITCH),
           (EVENT_OBJECT_CREATE, EVENT_OBJECT_REORDER),
           (EVENT_OBJECT_LOCATIONCHANGE, EVENT_OBJECT_LOCATIONCHANGE),
           (EVENT_OBJECT_CLOAKED, EVENT_OBJECT_UNCLOAKED))

# Win32 DWORD/LONG remain 32 bits on 64-bit Windows. Both HWND and
# HWINEVENTHOOK are pointer-sized; c_int would truncate their upper bits.
_DWORD = ctypes.c_uint32
_LONG = ctypes.c_int32
_HANDLE = ctypes.c_void_p
_CALLBACK = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_WIN_EVENT_PROC = _CALLBACK(None, _HANDLE, _DWORD, _HANDLE,
                            _LONG, _LONG, _DWORD, _DWORD)

# The OS holds a raw function pointer. Pin the owning instance until every
# native hook is removed, including partial setup/unhook failure scenarios.
_PINNED = {}


def _bind(api, name, arguments, result, *, required=True):
    function = getattr(api, name, None)
    if function is None:
        if required:
            raise OSError(f"Windows API {name} is unavailable")
        return None
    function.argtypes = arguments
    function.restype = result
    return function


def _pointer_value(value):
    return getattr(value, "value", value) or 0


class SceneEvents:
    """Coalesced dirty generation; no event queue and no background thread.

    ``consume`` is True initially and once per group of relevant events.
    Hook failure leaves the object usable with the caller's polling fallback.
    ``active`` reports any installed hooks, and ``complete`` reports all seven.
    ``close`` must run on the thread that constructed the object, as required
    by UnhookWinEvent. Its bool return permits clean shutdown verification.
    """
    def __init__(self, *, user32=None, callback_factory=None, process_id=None):
        self._owner_thread = threading.get_ident()
        self._process_id = os.getpid() if process_id is None else int(process_id)
        self._lock = threading.Lock()
        self._generation = 1
        self._consumed = 0
        self._closed = False
        self._hooks = []
        self._callback = None
        self._unhook = None
        self._window_pid = None
        self._ancestor = None
        self.error = None
        if user32 is None and os.name != "nt":
            return
        try:
            api = user32 if user32 is not None else ctypes.WinDLL("user32", use_last_error=True)
            install = _bind(api, "SetWinEventHook", [_DWORD, _DWORD, _HANDLE,
                            _WIN_EVENT_PROC, _DWORD, _DWORD, _DWORD], _HANDLE)
            self._unhook = _bind(api, "UnhookWinEvent", [_HANDLE], _LONG)
            self._window_pid = _bind(api, "GetWindowThreadProcessId",
                                     [_HANDLE, ctypes.POINTER(_DWORD)], _DWORD, required=False)
            self._ancestor = _bind(api, "GetAncestor", [_HANDLE, _DWORD], _HANDLE, required=False)
            self._callback = (callback_factory or _WIN_EVENT_PROC)(self._on_event)
            flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS
            failures = 0
            for first, last in _RANGES:
                handle = install(first, last, None, self._callback, 0, 0, flags)
                if handle:
                    self._hooks.append(handle)
                    _PINNED[id(self)] = self
                else:
                    failures += 1
            if failures:
                self.error = f"{failures} desktop geometry event hook(s) unavailable; polling fallback remains active"
        except (OSError, AttributeError, TypeError, ValueError) as exc:
            self.error = f"Desktop geometry event hooks unavailable: {exc}"
            # Successful earlier hooks remain pinned and useful. The caller
            # continues periodic geometry polling even when hooks are partial.

    @property
    def generation(self):
        with self._lock:
            return self._generation

    @property
    def active(self):
        return bool(self._hooks) and not self._closed

    @property
    def complete(self):
        return len(self._hooks) == len(_RANGES) and not self._closed

    def invalidate(self):
        with self._lock:
            if not self._closed:
                self._generation += 1

    def consume(self):
        with self._lock:
            dirty = self._generation != self._consumed
            self._consumed = self._generation
            return dirty

    def _on_event(self, hook, event, hwnd, object_id, child_id, event_thread, event_time):
        # Never let a Python exception cross the unmanaged callback boundary.
        try:
            if self._closed or event not in _EVENTS:
                return
            if event in _OBJECT_EVENTS and (object_id != OBJID_WINDOW or child_id != CHILDID_SELF):
                return
            hwnd = _pointer_value(hwnd)
            if not hwnd:
                if event == EVENT_SYSTEM_DESKTOPSWITCH:
                    self.invalidate()
                return
            # SKIPOWNPROCESS already excludes native own-process events. This
            # redundant ID check also protects direct/fake callback delivery.
            if self._window_pid:
                process = _DWORD()
                self._window_pid(hwnd, ctypes.byref(process))
                if process.value == self._process_id:
                    return
            if self._ancestor:
                ancestor = _pointer_value(self._ancestor(hwnd, GA_ROOT))
                if ancestor and ancestor != hwnd:
                    return  # child-widget movement cannot alter a desktop ledge
            self.invalidate()
        except BaseException:
            # Destroyed HWNDs can become invalid before the async callback.
            # A refresh is safe and prevents retaining their old support.
            self.invalidate()

    def close(self):
        if threading.get_ident() != self._owner_thread:
            self.error = "Desktop event hooks must be closed on their creating GUI thread"
            return False
        with self._lock:
            self._closed = True
        remaining = []
        for handle in self._hooks:
            try:
                if not self._unhook(handle):
                    remaining.append(handle)
            except (OSError, AttributeError, TypeError, ValueError):
                remaining.append(handle)
        self._hooks = remaining
        if remaining:
            self.error = "Some desktop event hooks could not be removed; callback remains pinned"
            return False
        _PINNED.pop(id(self), None)
        self._callback = None
        return True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
