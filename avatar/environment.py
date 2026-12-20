"""Read-only desktop geometry provider used by Rin's application.

No pixel capture, document contents, keyboard hooks, or stored window titles.
Each window is reduced to its rectangle and a broad app category ("browser",
"editor", "media", ...) taken from its program's file name, so she can react to
the kind of thing in front without knowing what is in it.
UI actions live in a separate explicitly requested accessibility tool.
"""
import os
import time
import ctypes
from avatar.world import DesktopScene, Rect, Window, physical_to_logical


CATEGORIES = {
    "browser": {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc", "zen"},
    "editor": {"code", "cursor", "devenv", "pycharm64", "idea64", "clion64", "rider64", "webstorm64", "notepad++",
               "sublime_text", "zed", "windsurf"},
    "terminal": {"windowsterminal", "powershell", "pwsh", "cmd", "conhost", "wezterm-gui", "alacritty"},
    "media": {"spotify", "vlc", "wmplayer", "mpv", "mpc-hc64", "itunes", "musicbee", "foobar2000", "applemusic",
              "tidal", "microsoft.media.player"},
    "chat": {"discord", "slack", "teams", "ms-teams", "telegram", "whatsapp", "signal", "zoom"},
    "creative": {"blender", "photoshop", "krita", "gimp-2.10", "gimp-3", "clipstudiopaint", "aseprite", "figma",
                 "illustrator", "afterfx", "resolve", "unity", "unrealeditor", "godot"},
    "office": {"winword", "excel", "powerpnt", "onenote", "notepad", "obsidian", "notion", "acrobat"},
    "files": {"explorer"},
}
_BY_PROGRAM = {name: category for category, names in CATEGORIES.items() for name in names}
_labels = {}


def app_category(program, title=""):
    """A broad category for a window, from its program's file name; the title is only a fallback."""
    name = str(program or "").lower().removesuffix(".exe")
    if name in _BY_PROGRAM:
        return _BY_PROGRAM[name]
    return "browser" if any(x in str(title).lower() for x in ("chrome", "edge", "firefox", "youtube")) else "window"


def _window_label(hwnd, title):
    """Category for one window handle, remembered so its process is looked up once."""
    cached = _labels.get(hwnd)
    if cached is not None:
        return cached
    program = ""
    try:
        import psutil
        import win32process
        program = psutil.Process(win32process.GetWindowThreadProcessId(hwnd)[1]).name()
    except Exception:       # an elevated or vanished process: fall back to the title
        pass
    label = app_category(program, title)
    if len(_labels) >= 256:
        _labels.clear()
    _labels[hwnd] = label
    return label


class _FrameRect(ctypes.Structure):
    _fields_=[("left",ctypes.c_int32),("top",ctypes.c_int32),
              ("right",ctypes.c_int32),("bottom",ctypes.c_int32)]


def _dwm_reader():
    try:
        reader=ctypes.windll.dwmapi.DwmGetWindowAttribute
        reader.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32]
        reader.restype=ctypes.c_int32  # HRESULT; HWND must remain pointer-sized
        return reader
    except (OSError,AttributeError):
        return None


def _dwm_value(reader,hwnd,attribute,value):
    if reader is None:
        return False
    try:
        return reader(ctypes.c_void_p(hwnd),attribute,ctypes.byref(value),ctypes.sizeof(value))==0
    except (OSError,AttributeError,TypeError,ValueError):
        return False


def _visible_window_rect(hwnd,get_window_rect,reader):
    """Visible physical frame bounds, without invisible resize/shadow borders.

    Microsoft documents DWMWA_EXTENDED_FRAME_BOUNDS as physical screen pixels;
    callers map the result to Qt logical pixels after retrieving it. A missing,
    failed or empty DWM result falls back to GetWindowRect.
    https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect
    """
    bounds=_FrameRect()
    if _dwm_value(reader,hwnd,9,bounds) and bounds.right>bounds.left and bounds.bottom>bounds.top:
        return Rect(bounds.left,bounds.top,bounds.right-bounds.left,bounds.bottom-bounds.top)
    return Rect(*_xywh(get_window_rect(hwnd)))


def monitor_mappings(screens, names=None):
    if os.name != "nt":
        return []
    import win32api
    monitors=[win32api.GetMonitorInfo(m[0]) for m in win32api.EnumDisplayMonitors()]
    if names and len(names)==len(screens):
        by_name={name:screen for name,screen in zip(names,screens)}
        matched=[(Rect(*_xywh(m["Monitor"])),by_name[m["Device"]]) for m in monitors if m.get("Device") in by_name]
        if len(matched)==len(monitors):
            return matched
    physical=[Rect(*_xywh(m["Monitor"])) for m in monitors]
    return list(zip(sorted(physical,key=lambda r:(r.x,r.y)),sorted(screens,key=lambda r:(r.x,r.y))))


def collect_scene(screens, cursor, *, excluded_handles=(), names=None, mappings=None):
    scene = DesktopScene(screens=list(screens), cursor=cursor, captured_at=time.monotonic())
    if os.name != "nt":
        return scene
    from ctypes import wintypes
    import win32gui
    foreground = win32gui.GetForegroundWindow()
    mappings = mappings if mappings is not None else monitor_mappings(screens,names)
    dwm=_dwm_reader()
    def visit(hwnd, _):
        if hwnd in excluded_handles or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        cls = win32gui.GetClassName(hwnd)
        # GPU/monitoring HUDs can be full-screen, visible, transparent top-level
        # windows. Treating their rectangles as opaque hides every real ledge.
        import win32con
        extended = win32gui.GetWindowLong(hwnd,win32con.GWL_EXSTYLE)
        if extended & (win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW):
            return
        if cls in {"Progman","WorkerW","Shell_TrayWnd","Shell_SecondaryTrayWnd","tooltips_class32","Qt6QWindowToolSaveBits"}:
            return
        title = win32gui.GetWindowText(hwnd)
        if not title or title.startswith("Rin Desktop") or title == "VTube Studio":
            return
        cloaked = ctypes.c_uint32()
        if _dwm_value(dwm,hwnd,14,cloaked) and cloaked.value:
            return
        rect = physical_to_logical(_visible_window_rect(hwnd,win32gui.GetWindowRect,dwm),mappings)
        if rect.w < 180 or rect.h < 120 or not rect.finite():
            return
        # Retain only an app-class label; the raw document/window title is dropped.
        scene.windows.append(Window(str(hwnd),rect,_window_label(hwnd,title),hwnd==foreground))
        if hwnd==foreground and win32gui.GetWindowLong(hwnd,-16) & 0x00C00000 != 0x00C00000:    # GWL_STYLE, WS_CAPTION
            # A captionless foreground window that covers a whole display: a game, a film, F11.
            scene.fullscreen=any(rect.x<=logical.x+2 and rect.y<=logical.y+2 and rect.right>=logical.right-2
                                 and rect.bottom>=logical.bottom-2 for _,logical in mappings)
    win32gui.EnumWindows(visit,None)
    scene.windows = scene.windows[:64]
    class LastInput(ctypes.Structure):
        _fields_ = [("size",wintypes.UINT),("time",wintypes.DWORD)]
    value = LastInput(ctypes.sizeof(LastInput),0)
    if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(value)):
        scene.input_idle_s = ((ctypes.windll.kernel32.GetTickCount() - value.time) & 0xffffffff)/1000
    return scene


def _xywh(bounds):
    x,y,right,bottom=bounds
    return x,y,right-x,bottom-y
