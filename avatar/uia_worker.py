"""Isolated UIA implementation used by Rin's explicit desktop button tool.

Not imported by microphone, playback or renderer threads. No coordinate fallback.
"""
import json
import sys


def window_info():
    import win32gui
    import win32process
    import psutil
    from avatar.interaction import BLOCKED_APP, BLOCKED_TITLE
    hwnd=win32gui.GetForegroundWindow()
    _,pid=win32process.GetWindowThreadProcessId(hwnd)
    process=psutil.Process(pid)
    title=win32gui.GetWindowText(hwnd)
    if BLOCKED_APP.search(process.name()) or BLOCKED_TITLE.search(title):
        raise ValueError("This application is outside the desktop button control's scope")
    return {"hwnd":hwnd,"pid":pid,"created":process.create_time(),"app":process.name(),"title":title[:160]}


def candidates(window):
    from pywinauto import Desktop
    from avatar.interaction import SAFE_LABEL, simple_label
    root=Desktop(backend="uia").window(handle=window["hwnd"]).wrapper_object()
    buttons=[]
    # Enumerate only buttons, rather than reading document text, edit fields or values.
    for control in root.descendants(control_type="Button")[:300]:
        try:
            label=control.element_info.name.strip()
            if not SAFE_LABEL.fullmatch(simple_label(label)) or not control.is_visible() or not control.is_enabled():
                continue
            _=control.iface_invoke  # require a real Invoke pattern
            rect=control.rectangle()
            if rect.width()<=0 or rect.height()<=0:
                continue
            record={"label":label,"runtime_id":list(control.element_info.runtime_id or []),
                    "automation_id":control.element_info.automation_id,"bounds":[rect.left,rect.top,rect.right,rect.bottom]}
            buttons.append((record,control))
            if len(buttons)>=60:
                break
        except Exception:
            continue
    return buttons


def run(action, packet):
    window=window_info()
    if action=="inspect":
        return {"window":window,"buttons":[record for record,_ in candidates(window)]}
    previous=packet["window"]
    if any(window[k]!=previous[k] for k in ("hwnd","pid","created","title")):
        raise ValueError("The foreground application changed; inspect again")
    expected=packet["button"]
    matches=[(record,control) for record,control in candidates(window)
             if all(record[k]==expected[k] for k in ("label","runtime_id","automation_id","bounds"))]
    if len(matches)!=1:
        raise ValueError("The button moved or changed; inspect again")
    record,control=matches[0]
    if action=="probe":
        x0,y0,x1,y1=record["bounds"]
        return {"center":[(x0+x1)/2,(y0+y1)/2]}
    if action!="invoke":
        raise ValueError("Unknown accessibility operation")
    # Do not steal focus: another app appearing cancels, rather than redirecting a click.
    if window_info()!=window:
        raise ValueError("The foreground application changed; action canceled")
    control.iface_invoke.Invoke()
    return {"verification":"InvokePattern accepted"}


if __name__=="__main__":
    try:
        import comtypes
        comtypes.CoInitialize()
        result={"ok":True,"data":run(sys.argv[1],json.load(sys.stdin))}
    except Exception as exc:
        result={"ok":False,"error":str(exc)[:500]}
    print(json.dumps(result),flush=True)
