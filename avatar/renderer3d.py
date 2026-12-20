"""Local Three.js/Qt renderer, authoring workshop and transparent desktop host.

Window observation reads geometry only. All choreography runs on Qt's thread;
the voice/audio thread only sends bounded motion envelopes over loopback.
"""
import base64
import json
import math
import os
import re
import shutil
from pathlib import Path
from queue import Empty
import sys
import time

from PySide6.QtCore import Qt, QTimer, QUrl, QObject, Slot
from PySide6.QtGui import QColor, QCursor, QIcon, QPixmap, QPainter
from PySide6.QtWidgets import QApplication, QWidget, QSystemTrayIcon, QMenu
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor
from PySide6.QtWebChannel import QWebChannel

from avatar.settings import ROOT
from avatar.behavior import Director, ANIMATIONS
from avatar.environment import collect_scene, monitor_mappings
from avatar.world import Rect, DesktopScene, physical_to_logical
from avatar.presentation import placement, POSITIONS
from avatar.motion import EXPRESSIONS, bounded
from avatar.pickup import RestSpots
from avatar.resting import contact_anchor, SITTING
from avatar.frame_gate import FrameGate
from avatar.scene_events import SceneEvents

ASSETS = ROOT / "assets" / "rin"
# Things you can ask her to go and do, from the tray, the right-click menu, voice or the app.
ACTIVITY_MENU = (("Explore the desktop", "explore"), ("Come to my pointer", "come"), ("Chase my pointer", "play"),
                 ("Climb onto a window", "climb"), ("Run around", "dash"), ("Dance", "dance"), ("Take a nap", "nap"))


class TargetPulse(QWidget):
    """A temporary instrument-ring target marker. Always passes real input through."""
    def __init__(self, point):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Rin Desktop Target")
        self.setGeometry(round(point[0]-45),round(point[1]-45),90,90)
        self.started=time.monotonic()
        self.timer=QTimer(self);self.timer.timeout.connect(self.update);self.timer.start(20)
        QTimer.singleShot(1700,self.close)
        self.show()

    def closeEvent(self,event):
        self.timer.stop()       # a closed marker is kept until the next one replaces it; it must not keep ticking
        event.accept()

    def paintEvent(self,event):
        from PySide6.QtGui import QPen
        age=time.monotonic()-self.started
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color=QColor("#e4ad55");color.setAlpha(round(210*max(0,1-age/1.7)))
        painter.setPen(QPen(color,2));painter.setBrush(Qt.BrushStyle.NoBrush)
        radius=14+8*(.5+.5*math.sin(age*9));painter.drawEllipse(round(45-radius),round(45-radius),round(radius*2),round(radius*2))
        painter.drawLine(45,12,45,23);painter.drawLine(45,67,45,78);painter.drawLine(12,45,23,45);painter.drawLine(67,45,78,45)


class LocalOnly(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        url = info.requestUrl()
        allowed = url.scheme() in {"qrc", "data", "about", "blob"}
        if url.isLocalFile():
            try:
                Path(url.toLocalFile()).resolve().relative_to(ASSETS.resolve())
                allowed = True
            except ValueError:
                pass
        info.block(not allowed)


class Page(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, line, source):
        if level==QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            if not hasattr(self,'js_errors'):self.js_errors=[]
            if len(self.js_errors)<20:self.js_errors.append(message[:1200])
        if message.startswith("THREE.WebGLProgram: Program Info Log:"):
            lines=[value.strip() for value in message.partition(": Program Info Log:")[2].strip("\0\n\r ").splitlines() if value.strip()]
            if lines and all(re.fullmatch(r"C:\\fakepath\([^)]*\): warning X4122: sum of .+ cannot be represented accurately in double precision",value) for value in lines):
                if not getattr(self,"precision_notice",False):
                    print("[3D] Studio shader compiled; ANGLE reported benign X4122 round-off notices.",flush=True)
                    self.precision_notice=True
                return
        print(f"[3D] {message} ({Path(source).name}:{line})", flush=True)

    def acceptNavigationRequest(self, url, kind, main_frame):
        return url.isLocalFile() and Path(url.toLocalFile()).resolve() == (ASSETS/"web/index.html").resolve()


class Bridge(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner

    @Slot()
    def ready(self):
        owner = self.owner
        if owner.closing:return
        owner.ready = True
        owner.frame_gate.reset()
        if owner.workshop and os.environ.get("RIN_CONTROL_PARENT_PID"):
            print("[CONTROL] workshop_ready", flush=True)
        palette_path = ASSETS/"design/palette.json"
        if palette_path.exists():
            try:
                palette = json.loads(palette_path.read_text(encoding="utf-8"))
                owner.page().runJavaScript(f"window.rin.configure({json.dumps(palette)})")
            except (ValueError, OSError):
                pass
        if owner.service:
            owner.service.report(connected=True, error=None)
            owner.presentation.report(receiving=True, error=None)
        if owner.export_on_ready:
            QTimer.singleShot(1000, lambda: owner.page().runJavaScript("window.rin.export()") if not owner.closing else None)
        if owner.capture_path:
            QTimer.singleShot(1800, owner.capture)

    @Slot(str)
    def modelInfo(self, value):
        try:
            info=json.loads(value)
            if self.owner.service:
                self.owner.service.report(model=str(info['model'])[:80],model_asset=str(info['asset'])[:180],
                    facial_controls=str(info['facialControls'])[:100],source_triangles=int(info['triangles']))
        except (ValueError,KeyError,TypeError):pass

    @Slot(str)
    def saveModel(self, encoded):
        if self.owner.closing:return
        try:
            if len(encoded)>86_000_000:
                raise ValueError("Model exceeds 64 MB export limit")
            content=base64.b64decode(encoded, validate=True)
            if len(content)>64_000_000:
                raise ValueError("Model exceeds 64 MB export limit")
            if len(content)<12 or content[:4]!=b"glTF" or int.from_bytes(content[8:12],"little")!=len(content):
                raise ValueError("Invalid binary glTF export")
            destination=ASSETS/"models/rin-technician.glb"
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary=destination.with_suffix(".glb.tmp")
            temporary.write_bytes(content)
            temporary.replace(destination)
            print(f"[3D] Exported {destination} ({len(content)} bytes)",flush=True)
        except (ValueError, OSError) as exc:
            self.failed(str(exc))

    @Slot()
    def copyNativeModel(self):
        """Copy the exact master without a large base64 IPC allocation."""
        if self.owner.closing or not self.owner.workshop:return
        from avatar.model import current_model
        _,source=current_model()
        destination=ASSETS/"models/rin-native-export.glb"
        temporary=destination.with_suffix(".glb.tmp")
        try:
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,temporary)
            temporary.replace(destination)
            print(f"[3D] Copied source rig to {destination}",flush=True)
        except OSError as exc:self.failed(str(exc))

    @Slot(str)
    def savePalette(self, value):
        if not self.owner.workshop:
            return
        try:
            colors=json.loads(value)
            import re
            allowed={"jacket","lining","trim","hair","teal","skin","dark","eyes","sole"}
            if not isinstance(colors,dict) or not set(colors)<=allowed or not all(isinstance(v,str) and re.fullmatch(r"#[0-9a-fA-F]{6}",v) for v in colors.values()):
                raise ValueError("Invalid costume palette")
            temporary=ASSETS/"design/palette.json.tmp"
            temporary.write_text(json.dumps(colors,indent=2),encoding="utf-8")
            temporary.replace(ASSETS/"design/palette.json")
        except (ValueError, OSError) as exc:
            self.failed(str(exc))

    @Slot(str)
    def hitMask(self, value):
        if not getattr(self.owner,"touch",None):return
        try:self.owner.touch.region(json.loads(value))
        except (TypeError,ValueError):pass

    @Slot(str)
    def metrics(self, value):
        try:
            stats=json.loads(value)
            if self.owner.presentation:
                self.owner.presentation.report(render_fps=round(float(stats["fps"]),1),triangles=int(stats["triangles"]))
        except (ValueError, KeyError, TypeError):
            pass

    @Slot(float)
    def contact(self,anchor):
        # Measured from the same articulated pose that was just drawn. Keeping
        # the support under the animated feet/seat avoids independent easing.
        if math.isfinite(anchor) and .02<=anchor<=1.15:
            self.owner.pose_anchor=anchor
            self.owner.pose_anchor_at=time.monotonic()

    @Slot(str)
    def failed(self, error):
        print(f"[3D] {error[:500]}",flush=True)
        if self.owner.service:
            self.owner.service.report(error=error[:500])
            self.owner.presentation.report(error=error[:500])


class View(QWebEngineView):
    def __init__(self, *, workshop=False, settings=None, presentation=None, service=None, stop=None,
                 export=False, capture_path=None, preview_action="idle", preview_view="body", preview_angle=0, preview_mood="neutral", preview_time=1.2, offscreen=False, preview_quality="runtime"):
        super().__init__()
        if offscreen:self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
        self.workshop, self.settings, self.presentation, self.service, self.stop = workshop, settings, presentation, service, stop
        self.export_on_ready, self.capture_path, self.preview_action = export, capture_path, preview_action
        self.preview_mood=preview_mood if preview_mood in EXPRESSIONS else "neutral"
        self.preview_time=bounded(preview_time,0,120)
        self.closing=False
        self.ready=False
        self.frame_gate=FrameGate()
        self.renderer_failures=0
        self.director=Director()
        if settings is not None:self.director.mind.liveliness=settings.liveliness
        self.aside=False
        self.aside_changed=0
        self.shown=True
        self.revision=-1
        self.last_environment=0
        self.palette_seen=0
        self.last_anchor=.982
        self.pose_anchor=None
        self.pose_anchor_at=0
        self.scene_events=SceneEvents() if service else None
        self.scene_dirty=True
        self.scene=DesktopScene([])
        self.rest_spots=RestSpots()
        self.touch=None
        self.previous_drag_x=0
        self.drag_sway=0
        self.setWindowTitle("Rin 3D Character Workshop" if workshop else "Rin Desktop 3D")
        if not workshop:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        else:self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setStyleSheet("background: transparent;")
        # The profile must outlive its page, including deferred widget teardown.
        # App ownership avoids profile-before-page QObject sibling destruction.
        self.profile=QWebEngineProfile(QApplication.instance())  # off-the-record
        self.interceptor=LocalOnly(self.profile)
        self.profile.setUrlRequestInterceptor(self.interceptor)
        page=Page(self.profile,self)
        self.web_page=page
        page.destroyed.connect(self.profile.deleteLater)
        page.setBackgroundColor(QColor(0,0,0,0))
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,False)
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls,True)
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture,True)
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,False)
        self.setPage(page)
        page.renderProcessTerminated.connect(self.renderer_crashed)
        self.channel=QWebChannel(page)
        self.bridge=Bridge(self)
        self.channel.registerObject("bridge",self.bridge)
        page.setWebChannel(self.channel)
        url=QUrl.fromLocalFile(str(ASSETS/"web/index.html"))
        # Her own shadows roughly double the drawing work; RIN_AVATAR_SHADOWS=0 turns them off.
        shadows="" if os.environ.get("RIN_AVATAR_SHADOWS","1").lower() not in {"0","false","no"} else "shadows=0"
        if workshop:
            url.setQuery(f"workshop=1&view={preview_view}&angle={preview_angle}&quality={preview_quality}"+("&"+shadows if shadows else ""))
        elif shadows:
            url.setQuery(shadows)
        self.load(url)
        self.resize(1060,800) if workshop else self.resize(506,440)
        if workshop and QApplication.primaryScreen():
            area=QApplication.primaryScreen().availableGeometry()
            self.move(area.x()+max(0,(area.width()-1060)//2),area.y()+max(0,min(round(area.height()*.32),area.height()-830)))
        self.timer=QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        QApplication.instance().aboutToQuit.connect(self.dispose)
        self.timer.timeout.connect(self.tick)
        if service:
            from avatar.touch import TouchTarget
            self.touch=TouchTarget(self)
            if offscreen:
                self.touch.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
                self.touch.hint.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,True)
            self.timer.start(max(1,1000//settings.fps))
            self.make_tray()
            if offscreen:self.tray.hide()
        self.show()

    def dispose(self):
        if self.closing:return
        self.closing=True;self.ready=False;self.frame_gate.reset()
        if hasattr(self,"timer"):self.timer.stop()
        self.web_page.setWebChannel(None)
        self.web_page.deleteLater()

    def closeEvent(self,event):
        self.dispose()
        super().closeEvent(event)

    def make_tray(self):
        pixmap=QPixmap(48,48);pixmap.fill(Qt.GlobalColor.transparent)
        painter=QPainter(pixmap);painter.setRenderHint(QPainter.RenderHint.Antialiasing);painter.setBrush(QColor("#e4ad55"));painter.setPen(Qt.PenStyle.NoPen);painter.drawEllipse(5,5,38,38);painter.setBrush(QColor("#202c49"));painter.drawEllipse(17,1,34,34);painter.end()
        self.tray=QSystemTrayIcon(QIcon(pixmap),self);menu=QMenu()
        self.tray_menu=menu
        QApplication.instance().setWindowIcon(QIcon(pixmap))
        self.touch.setWindowIcon(QIcon(pixmap))
        menu.addAction("Rin · Observatory Technician").setEnabled(False)
        for text,action in [("Show Rin","show"),("Hide Rin","hide")]:
            menu.addAction(text,lambda checked=False,a=action:self.presentation.command(a,{}))
        self.roam_action=menu.addAction("Explore and fidget when idle");self.roam_action.setCheckable(True);self.roam_action.setChecked(True);self.roam_action.toggled.connect(lambda on:self.presentation.command("roam",{"enabled":on}))
        positions=menu.addMenu("Move to")
        for position in sorted(POSITIONS):
            positions.addAction(position.replace("-"," ").title(),lambda checked=False,p=position:self.presentation.command("move",{"position":p}))
        sizes=menu.addMenu("Body size")
        for height in (280,360,440,560,720):
            sizes.addAction(f"{height} px",lambda checked=False,h=height:self.presentation.command("resize",{"height":h}))
        poses=menu.addMenu("Animation")
        for name in sorted(ANIMATIONS):
            poses.addAction(name.title(),lambda checked=False,n=name:self.director.play(n,12))
        expressions=menu.addMenu("Expression")
        for name in sorted(EXPRESSIONS):
            expressions.addAction(name.title(),lambda checked=False,n=name:self.service.motion.set_expression(n,15))
        asks=menu.addMenu("Rin, go...")
        for text,name in ACTIVITY_MENU:
            asks.addAction(text,lambda checked=False,n=name:self.ask(n))
        lively=menu.addMenu("How lively she is")
        self.liveliness_actions={}
        for text,level in (("Calm · mostly rests","calm"),("Lively · explores","lively"),("Playful · always up to something","playful")):
            action=lively.addAction(text,lambda checked=False,l=level:self.set_liveliness(l));action.setCheckable(True)
            action.setChecked(level==self.director.mind.liveliness);self.liveliness_actions[level]=action
        menu.addAction("Sit on a visible window",lambda:self.enqueue("perch",{"pose":"sit"}))
        self.touch_action=menu.addAction("Click and drag Rin")
        self.touch_action.setCheckable(True);self.touch_action.setChecked(True)
        self.touch_action.toggled.connect(lambda enabled:self.touch.set_enabled(enabled))
        menu.addAction("Open character workshop",self.open_workshop)
        menu.addAction("Quit desktop body",self.quit_host)
        self.tray.setContextMenu(menu);self.tray.setToolTip("Rin · Observatory Technician · 3D");self.tray.show()
        self.presentation.command("roam",{"enabled":True})

    def enqueue(self, action, data):
        self.service.submit(action,data)

    def ask(self, name):
        """Have her start something now, even if she was told to stay put or has just been set down."""
        self.director.mind.ask(name)
        self.director.manual_until=0

    def set_liveliness(self, level):
        self.director.mind.liveliness=level
        for name,action in getattr(self,"liveliness_actions",{}).items():
            action.blockSignals(True);action.setChecked(name==level);action.blockSignals(False)

    def renderer_crashed(self,status,code):
        if self.closing:return
        self.ready=False;self.frame_gate.reset()
        self.renderer_failures+=1
        if self.touch:
            self.touch.cancel_pickup();self.touch.have_mask=False;self.touch.hide()
        if self.service:
            self.service.report(connected=False,error=f"3D renderer exited ({code}); reloading")
            self.presentation.report(receiving=False,error="Reloading 3D renderer")
        delay=min(15000,1000*2**min(self.renderer_failures,4))
        QTimer.singleShot(delay,lambda:self.reload() if not self.closing and (not self.stop or not self.stop.is_set()) else None)

    def place_drop(self,target,pose,velocity=(0,0)):
        # The preview is only a hint. Release at the held point and let live
        # swept contacts choose a support, including windows moved mid-fall.
        point=target.get("release_point",self.touch.support_point())
        self.director.release(point,self.scene,height=self.height(),pose=pose,velocity=velocity)
        self.service.motion.set_expression("surprised",.65,manual=False)
        self.presentation.report(last_drop={"pose":pose,"custom_rest_spot":False,
            "release_point":list(point),"predicted_landing":list(target["point"]),
            "velocity":list(velocity),"falling":True})

    def open_workshop(self):
        # A separate window in the same local process, independent of input passthrough.
        if self.closing:return
        if getattr(self,"workshop_view",None) is None:
            self.workshop_view=View(workshop=True)
            self.workshop_view.destroyed.connect(self.workshop_closed)
        self.workshop_view.show();self.workshop_view.raise_();self.workshop_view.activateWindow()

    def workshop_closed(self,*_):
        self.workshop_view=None

    def quit_host(self):
        from avatar.transport import request_shutdown
        request_shutdown(self.settings,self.stop)

    def capture(self):
        # Only the application-owned WebGL canvas, never desktop/window capture.
        if self.closing:return
        self.page().runJavaScript("window.rin.preview("+json.dumps({"action":self.preview_action,"elapsed":self.preview_time,"expression":self.preview_mood,"motion":{"EyeOpenLeft":1,"EyeOpenRight":1}})+")")
        def save(encoded):
            if encoded and not self.closing:
                Path(self.capture_path).write_bytes(base64.b64decode(encoded))
                print(f"[3D] Preview saved to {self.capture_path}",flush=True)
        QTimer.singleShot(400,lambda:self.page().runJavaScript("window.rin.capture()",save) if not self.closing else None)

    def command(self, action, data):
        if action=="interaction":
            enabled=data.get("enabled",True)
            if not isinstance(enabled,bool):raise ValueError("Interaction enabled must be a boolean")
            self.touch.set_enabled(enabled)
            return {"ok":True,"interactive":enabled}
        elif action=="animate":
            self.director.play(data.get("name"),bounded(data.get("duration",8),.5,120))
        elif action=="perch":
            height=self.presentation.status()["height"]
            surfaces=self.scene.supports(body_width=height*.45,headroom=height*.62)
            if data.get("window_id"):
                surfaces=[s for s in surfaces if s.window_id==str(data["window_id"])]
            if not surfaces:
                raise ValueError("No exposed window ledge has enough room; move a window lower or choose another")
            self.director.perch(surfaces[0],pose=data.get("pose","sit"),height=height)
        elif action=="surfaces":
            from dataclasses import asdict
            return {"surfaces":[asdict(s) for s in self.scene.supports(body_width=180,headroom=260)[:24]],
                    "work_areas":[asdict(s) for s in self.scene.screens],
                    "windows":[{"id":w.id,"label":w.label,"rect":asdict(w.rect)} for w in self.scene.windows[:16]]}
        elif action=="activity":
            name=str(data.get("name") or "explore")
            self.ask(name)
            return {"ok":True,"activity":name}
        elif action=="liveliness":
            self.set_liveliness(str(data.get("name") or data.get("level") or "lively"))
            return {"ok":True,"liveliness":self.director.mind.liveliness}
        elif action=="notice":
            foreground=next((w for w in self.scene.windows if w.foreground),None)
            if foreground:
                self.director.notice(foreground.rect.center)
                self.director.mind.look_at(foreground)
            expression=data.get("expression","curious")
            self.service.motion.set_expression(expression,8,manual=False)
        elif action=="workshop":
            self.open_workshop()
        elif action=="reach":
            x=bounded(data.get("x"),-40000,40000);y=bounded(data.get("y"),-40000,40000)
            if data.get("physical"):
                screens=[Rect(s.geometry().x(),s.geometry().y(),s.geometry().width(),s.geometry().height()) for s in QApplication.screens()]
                point=physical_to_logical(Rect(x,y,.01,.01),monitor_mappings(screens,[s.name() for s in QApplication.screens()]))
                x,y=point.x,point.y
            self.director.notice((x,y),duration=4)
            self.director.play("reach",3)
            # A reach pose indicates the target; it never invokes an application.
            if hasattr(self,"target_pulse"):
                self.target_pulse.close()
            self.target_pulse=TargetPulse((x,y))
        else:
            raise ValueError("Unsupported native 3D action")
        return {"ok":True,"animation":self.director.action}

    def tick(self):
        if self.stop.is_set():
            QApplication.instance().quit();return
        if not self.ready:
            return
        now=time.monotonic();state=self.presentation.status()
        # Step aside while a full-screen app is in front; come back a moment after it leaves.
        wanted_aside=bool(self.settings.step_aside and self.scene.fullscreen and not self.touch.dragging)
        if wanted_aside!=self.aside and now-self.aside_changed>(.4 if wanted_aside else 1.5):
            self.aside=wanted_aside;self.aside_changed=now
        elif wanted_aside==self.aside:self.aside_changed=now
        visible=state['visible'] and not self.aside
        if visible!=getattr(self,'render_visible',None):
            self.render_visible=visible
            self.page().runJavaScript('window.rin.suspend('+json.dumps(not visible)+')')
        if visible!=self.shown:
            self.shown=visible;self.setVisible(visible)
        screens=[Rect(s.availableGeometry().x(),s.availableGeometry().y(),s.availableGeometry().width(),s.availableGeometry().height()) for s in QApplication.screens()]
        if not screens:
            return
        cursor=QCursor.pos()
        if self.scene_events:self.scene_dirty=self.scene_events.consume() or self.scene_dirty
        active_contact=self.touch.dragging or bool(self.director.attachment) or self.director.action in {"fall","land","climb"}
        fallback=.05 if active_contact else .7
        if now-self.last_environment>=fallback or self.scene_dirty and now-self.last_environment>=1/60:
            self.scene_dirty=False
            self.last_environment=now
            try:
                full_screens=[Rect(s.geometry().x(),s.geometry().y(),s.geometry().width(),s.geometry().height()) for s in QApplication.screens()]
                mappings=monitor_mappings(full_screens,[s.name() for s in QApplication.screens()])
                # collect_scene uses work areas for surfaces, full monitor geometry for DPI conversion.
                self.scene=collect_scene(screens,(cursor.x(),cursor.y()),excluded_handles=[int(self.winId())],mappings=mappings)
            except Exception as exc:
                self.scene=DesktopScene(screens,cursor=(cursor.x(),cursor.y()))
                self.presentation.report(environment_error=str(exc)[:200])
            palette_path=ASSETS/"design/palette.json"
            try:
                modified=palette_path.stat().st_mtime_ns
                if modified!=self.palette_seen:
                    colors=json.loads(palette_path.read_text(encoding="utf-8"))
                    self.page().runJavaScript("window.rin.configure("+json.dumps(colors)+")")
                    self.palette_seen=modified
            except (OSError,ValueError):
                pass
        self.scene.cursor=(cursor.x(),cursor.y())
        self.rest_spots.refresh(self.scene)
        height=min(state["height"],max(s.h for s in screens))
        width=round(height*1.15)
        if self.width()!=width or self.height()!=height:
            self.resize(width,int(height))
        if state["revision"]!=self.revision:
            old_position=getattr(self,"placement_key",None)
            key=(state["position"],state["monitor"],state["move_speed"],state.get("moves",0))
            if old_position!=key:
                area=screens[min(state["monitor"],len(screens)-1)]
                x,y=placement((area.x,area.y,area.right,area.bottom),width,height,state["position"],self.scene.cursor)
                point=(x+width/2,y+height*.982)
                if self.revision<0:
                    self.director.position=point
                else:
                    self.director.move_to(point,speed=state['move_speed'])
                self.placement_key=key
            self.shown=state["visible"] and not self.aside;self.setVisible(self.shown)
            if getattr(self,"was_roaming",False) and not state["roam"] and old_position==key:
                self.director.play(self.director.rest_pose,.5)
            self.director.autonomy=state["roam"]
            self.was_roaming=state["roam"]
            self.roam_action.blockSignals(True)
            self.roam_action.setChecked(state["roam"])
            self.roam_action.blockSignals(False)
            self.revision=state["revision"]
        while True:
            try:
                action,data,future,expiry=self.service.commands.get_nowait()
            except Empty:
                break
            if future.cancelled() or now>expiry:
                if not future.done():future.set_exception(TimeoutError("Avatar command expired"))
                continue
            try:
                result=self.command(action,data)
                if not future.done():future.set_result(result)
            except Exception as exc:
                if not future.done():future.set_exception(exc)
        motion=self.service.motion.sample();status=self.service.motion.status()
        if status["phase"]!=getattr(self,"last_phase",None):
            # Going to sleep is the Director's call: a calm Rin sleeps until woken, a livelier one
            # treats the wait for her wake word as time off. Waking always gets her attention.
            if getattr(self,"last_phase",None)=="sleeping":
                self.director.mind.napping=False;self.director.mind.plan.clear()
                if self.director.action=="sleep":self.director.play("sit" if self.director.attachment else "idle",1,manual=False)
            self.last_phase=status["phase"]
        if status["phase"]!="listening":
            self.service.engage(False)
        with self.service.lock:
            engaged=now<self.service.engaged_until
        if self.touch.dragging:
            self.director.position=self.touch.support_point()
            delta=self.x()-self.previous_drag_x
            self.drag_sway+=(max(-1,min(1,delta/18))-self.drag_sway)*.15
            self.previous_drag_x=self.x()
        else:self.drag_sway*=.85
        if self.touch.menu_open or self.touch.pressed:self.director.manual_until=now+2
        frame=self.director.tick(self.scene,status["phase"],height=height,engaged=engaged)
        mind=self.director.mind
        wished=mind.pop_expression()
        if wished:self.service.motion.set_expression(wished[0],wished[1],manual=False)
        # Up and about while the voice session only waits for its wake word: she looks awake,
        # and her companion stays dim to show she is not listening yet.
        off_duty=status["phase"]=="sleeping" and frame["action"]!="sleep"
        self.service.motion.roaming=off_duty
        shown_phase="idle" if off_duty else status["phase"]
        # Ease anchor changes together with pose transitions to prevent a seat snap.
        action=frame["action"]
        anchor=contact_anchor(action)
        x,y=frame["position"]
        landing_sit=action=="land" and frame.get("landingPose")=="sit"
        floor_rest=(action in SITTING or landing_sit) and any(s.contains(x,y) and y>s.bottom-height*.08 for s in screens)
        if floor_rest:anchor=.96
        if self.pose_anchor is not None and now-self.pose_anchor_at<.25:
            self.last_anchor=self.pose_anchor
        else:self.last_anchor+=(anchor-self.last_anchor)*.16
        if not self.touch.dragging:self.move(round(x-width/2),round(y-height*self.last_anchor))
        self.touch.follow()
        if state["visible"]:
            self.frame_gate.send({**frame,"motion":motion,"expression":status["expression"],"phase":shown_phase,"offDuty":off_duty,"sway":self.drag_sway,"floorRest":floor_rest,"bodyHeight":height},
                lambda value,done:self.page().runJavaScript("window.rin.update("+json.dumps(value,allow_nan=False,separators=(",",":"))+")",done))
        self.presentation.report(animation=action,attached=frame["attached"],behavior_reason=frame["reason"],support_point=[round(x),round(y)],visible_ledges=len(self.scene.supports()),observed_windows=len(self.scene.windows),renderer="native3d")
        self.presentation.report(interactive=self.touch.enabled,dragging=self.touch.dragging,custom_rest_spots=len(self.rest_spots.spots),hit_mask_ready=self.touch.have_mask,scene_events=bool(self.scene_events and self.scene_events.active))
        self.presentation.report(mouse_interactions=dict(self.touch.counts))
        self.presentation.report(grounded=frame.get("grounded",True),falling=action=="fall",landing_impact=round(frame.get("landingImpact",0),3))
        self.presentation.report(**mind.status(),aside=self.aside,foreground_app=next((w.label for w in self.scene.windows if w.foreground),None))


def run_native(settings, presentation, service, stop):
    app=QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    view=View(settings=settings,presentation=presentation,service=service,stop=stop)
    try:
        return app.exec()
    finally:
        stop.set();view.timer.stop();view.tray.hide();view.touch.shutdown()
        if view.scene_events:view.scene_events.close()
        view.close()


def workshop(*, export=False, capture_path=None, preview_action="idle", preview_view="body", preview_angle=0, preview_mood="neutral", preview_time=1.2, quit_after=0, offscreen=False):
    app=QApplication.instance() or QApplication([])
    view=View(workshop=True,export=export,capture_path=capture_path,preview_action=preview_action,preview_view=preview_view,preview_angle=preview_angle,preview_mood=preview_mood,preview_time=preview_time,offscreen=offscreen)
    if quit_after:
        QTimer.singleShot(int(quit_after*1000),app.quit)
    return app.exec()
