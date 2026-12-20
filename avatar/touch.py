"""Body-shaped desktop input layer. All input is ordinary user Qt mouse events.

The rendered alpha silhouette supplies a bounded mask; empty desktop space is
not intercepted. This layer does not generate input to any other application.
"""
import json
import math
import time
from PySide6.QtCore import Qt,QPoint,QRect,QTimer,QEvent
from PySide6.QtGui import QColor,QCursor,QPainter,QPen,QRegion
from PySide6.QtWidgets import QWidget,QMenu
from avatar.pickup import drop_target,mask_rectangles,stroke_zone,ReleaseVelocity,Reversals
from avatar.resting import contact_anchor


class DropHint(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.Tool|Qt.WindowType.FramelessWindowHint|Qt.WindowType.WindowStaysOnTopHint|Qt.WindowType.WindowTransparentForInput|Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Rin Desktop Drop Hint")
        self.text="Sit here"

    def indicate(self,point,width,pose,floor):
        self.text=("Land & lie" if pose=="lie" else "Land & sit")+(" · screen floor" if floor else " · window ledge")
        self.setGeometry(round(point[0]-width/2),round(point[1]-30),round(width),40)
        self.show();self.update()

    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#83d7cc"),2));p.drawLine(12,30,self.width()-12,30);p.drawEllipse(QPoint(self.width()//2,30),3,3)
        p.setPen(QColor("#e9e1ca"));p.drawText(QRect(0,0,self.width(),23),Qt.AlignmentFlag.AlignCenter,self.text)


class TouchTarget(QWidget):
    def __init__(self,owner):
        super().__init__()
        self.owner=owner
        # One discoverable companion window also gives accessibility tools a
        # proper target; the separate WebGL renderer stays off the taskbar.
        self.setWindowFlags(Qt.WindowType.Window|Qt.WindowType.FramelessWindowHint|Qt.WindowType.WindowStaysOnTopHint|Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Rin Desktop Interaction")
        self.setAccessibleName("Rin desktop companion")
        self.setAccessibleDescription("Click to greet. Stroke her head to pet her. Drag to carry and toss. Shift-drop to lie down. Ctrl+wheel to resize. Right-click for things to ask her.")
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Click or stroke to pet Rin · Drag to pick her up and toss her · Ctrl+wheel to resize · Right-click to ask her for something")
        self.enabled=True;self.dragging=False;self.pressed=False;self.have_mask=False;self.menu_open=False
        self.press_point=None;self.grab_offset=QPoint();self.default_pose="sit"
        self.hint=DropHint()
        self.hovered=False
        self.last_mask=0
        self.suppress_release=False
        self.release_velocity=ReleaseVelocity()
        self.last_hint=0
        self.counts={"clicks":0,"pickups":0,"drops":0,"menu_opens":0,"strokes":0,"shakes":0}
        self.stroke=Reversals(turns=3,within=1.6,travel=10)      # back-and-forth over her head, no button
        self.shake=Reversals(turns=5,within=1.3,travel=28)       # shaken about while carried
        self.pokes=[]                                            # times of recent clicks
        self.stroked_at=0;self.dizzy=False
        self.stroke_rows=None                                    # where on her a rub is a pat; follows her silhouette

    def region(self,payload):
        rectangles=mask_rectangles(payload,self.owner.width(),self.owner.height())
        self.stroke_rows=stroke_zone(rectangles)
        if self.dragging:return
        region=QRegion()
        for rect in rectangles:region=region.united(QRegion(*rect))
        self.have_mask=not region.isEmpty()
        self.last_mask=time.monotonic()
        if self.have_mask:self.setMask(region)
        self.follow()

    def follow(self):
        self.setGeometry(self.owner.geometry())
        visible=self.owner.isVisible() and self.enabled and self.have_mask and (self.dragging or time.monotonic()-self.last_mask<1.5)
        changed=self.isVisible()!=visible
        if changed:self.setVisible(visible)
        if changed and visible:self.raise_()

    def paintEvent(self,event):
        # Alpha=1 is visually imperceptible but keeps masked pixels hit-testable
        # on Windows layered windows, whose completely transparent pixels pass through.
        p=QPainter(self);p.fillRect(self.rect(),QColor(0,0,0,1))

    def enterEvent(self,event):
        self.hovered=True
        self.owner.service.motion.set_expression("attentive",1.5,manual=False)

    def leaveEvent(self,event):
        self.hovered=False

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton:
            self.menu(event.globalPosition().toPoint());event.accept();return
        if event.button()!=Qt.MouseButton.LeftButton:return
        self.pressed=True
        self.press_point=event.globalPosition().toPoint()
        self.release_velocity.clear()
        self.release_velocity.sample((self.press_point.x(),self.press_point.y()),time.monotonic())
        self.grab_offset=self.press_point-self.owner.pos()
        self.default_pose="lie" if self.owner.director.rest_pose=="lie" else "sit"
        self.owner.director.manual_until=time.monotonic()+30
        event.accept()

    def mouseMoveEvent(self,event):
        point=event.globalPosition().toPoint()
        now=time.monotonic()
        if not self.pressed:
            # Rubbing the pointer back and forth across the top of her is a head pat.
            if event.position().y()<(self.stroke_rows[1] if self.stroke_rows else self.height()*.45) and self.stroke.sample(point.x(),now) and now-self.stroked_at>4:
                self.stroked_at=now;self.counts["strokes"]+=1
                self.owner.director.mind.touched("stroke")
                self.owner.director.play("pet",4)
                self.owner.service.motion.set_expression("affectionate",6)
            return
        self.release_velocity.sample((point.x(),point.y()),now)
        if not self.dragging and (point-self.press_point).manhattanLength()>=6:
            self.dragging=True;self.owner.director.pickup();self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.counts["pickups"]+=1
        if self.dragging:
            self.owner.move(point-self.grab_offset)
            self.owner.director.position=self.support_point()
            self.follow()
            if self.shake.sample(point.x(),now):
                self.dizzy=True;self.counts["shakes"]+=1
                self.owner.service.motion.set_expression("surprised",2.5)
            pose="lie" if event.modifiers()&Qt.KeyboardModifier.ShiftModifier else self.default_pose
            if now-self.last_hint>.05:
                self.last_hint=now
                velocity=self.release_velocity.velocity(now,self.owner.height())
                target=drop_target(self.support_point(),self.owner.scene,self.owner.height(),pose,velocity=velocity)
                self.hint.indicate(target["point"],self.owner.height()*.9,pose,target["floor"])
        event.accept()

    def support_point(self):
        return (self.owner.x()+self.owner.width()/2,self.owner.y()+self.owner.height()*contact_anchor("held"))

    def mouseReleaseEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton:return
        if self.suppress_release:
            self.suppress_release=False;self.pressed=False;event.accept();return
        self.pressed=False
        if self.dragging:
            pose="lie" if event.modifiers()&Qt.KeyboardModifier.ShiftModifier else self.default_pose
            point=event.globalPosition().toPoint();now=time.monotonic()
            self.release_velocity.sample((point.x(),point.y()),now)
            velocity=self.release_velocity.velocity(now,self.owner.height())
            target=drop_target(self.support_point(),self.owner.scene,self.owner.height(),pose,velocity=velocity)
            self.dragging=False
            self.owner.place_drop(target,pose,velocity)
            self.counts["drops"]+=1
            if self.dizzy:
                self.dizzy=False
                self.owner.director.mind.touched("hard_landing")
                self.owner.service.motion.set_expression("sleepy",5)
            self.hint.hide();self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:self.respond("pet")
        event.accept()

    def mouseDoubleClickEvent(self,event):
        self.suppress_release=True
        self.respond("wave");event.accept()

    def respond(self,name):
        """A click. One is a pat; a few quick ones make her giggle; keep poking and she has had enough."""
        self.counts["clicks"]+=1
        now=time.monotonic();mind=self.owner.director.mind
        self.pokes=[t for t in self.pokes if now-t<6]+[now]
        quick=sum(1 for t in self.pokes if now-t<2.6)
        if len(self.pokes)>=6:
            self.pokes=[]
            self.owner.service.motion.set_expression("concerned",5)
            self.owner.director.play("shrug",2.2)
            self.owner.director.manual_until=now+2.2
            mind.touched("annoy")
            return
        mind.touched("pet")
        excited=quick>=3 and self.owner.director.rest_pose=="idle"
        self.owner.director.play("celebrate" if excited else name,4)
        self.owner.service.motion.set_expression("amused" if excited or name!="pet" else "affectionate",5)

    def wheelEvent(self,event):
        """Ctrl+wheel over her changes her size; a plain wheel is left alone."""
        if not event.modifiers()&Qt.KeyboardModifier.ControlModifier:
            event.ignore();return
        height=self.owner.presentation.status()["height"]+(20 if event.angleDelta().y()>0 else -20)
        self.owner.presentation.command("resize",{"height":max(240,min(760,height))})
        event.accept()

    def menu(self,point):
        self.menu_open=True
        self.counts["menu_opens"]+=1
        menu=QMenu(self)
        menu.setStyleSheet("QMenu {background:#202b3b;color:#eee3ce;border:1px solid #b88c4e;padding:8px;border-radius:8px} QMenu::item{padding:7px 20px} QMenu::item:selected{background:#43565d;border-radius:4px}")
        menu.addAction("Rin · make yourself at home").setEnabled(False)
        menu.addAction("Head pat",lambda:self.respond("pet"))
        menu.addAction("Wave",lambda:self.respond("wave"))
        menu.addSeparator()
        for label,name in [("Sit here","sit"),("Lie here","lie"),("Doze here","sleep"),("Stand up","idle")]:
            menu.addAction(label,lambda checked=False,n=name:self.owner.director.play(n,120))
        gestures=menu.addMenu("Seated gestures")
        for label,name in [("Swing your feet","sit_kick"),("Little wave","sit_wave"),("Stretch","sit_stretch"),("Giggle","sit_giggle")]:
            gestures.addAction(label,lambda checked=False,n=name:self.owner.director.play(n,7))
        gestures=menu.addMenu("Lying gestures")
        for label,name in [("Lazy wave","lie_wave"),("Kick your feet","lie_kick"),("Long stretch","lie_stretch"),("Peek up","lie_peek")]:
            gestures.addAction(label,lambda checked=False,n=name:self.owner.director.play(n,7))
        menu.addSeparator()
        from avatar.renderer3d import ACTIVITY_MENU
        asks=menu.addMenu("Rin, go...")
        for label,name in ACTIVITY_MENU:
            asks.addAction(label,lambda checked=False,n=name:self.owner.ask(n))
        lively=menu.addMenu("How lively you are")
        for label,level in (("Calm","calm"),("Lively","lively"),("Playful","playful")):
            action=lively.addAction(label,lambda checked=False,l=level:self.owner.set_liveliness(l))
            action.setCheckable(True);action.setChecked(level==self.owner.director.mind.liveliness)
        menu.addAction("Stay on this spot",lambda:self.owner.presentation.command("roam",{"enabled":False}))
        menu.addAction("Roam on your own",lambda:self.owner.presentation.command("roam",{"enabled":True}))
        menu.addAction("Character workshop",self.owner.open_workshop)
        menu.addAction("Pass all clicks through",lambda:self.set_enabled(False))
        self.owner.director.manual_until=time.monotonic()+30
        try:menu.exec(point)
        finally:
            self.menu_closed()
            menu.deleteLater()

    def menu_closed(self):
        # The menu takes the mouse: a left button held when it opened is released into the menu and
        # never reaches her, and a press left standing would keep her from acting on her own for good.
        self.menu_open=False
        if not self.dragging:self.pressed=False

    def set_enabled(self,value):
        if not value:self.cancel_pickup()
        self.enabled=value
        if hasattr(self.owner,"touch_action"):
            self.owner.touch_action.blockSignals(True);self.owner.touch_action.setChecked(value);self.owner.touch_action.blockSignals(False)
        self.hint.hide();self.follow()

    def cancel_pickup(self):
        if self.dragging:
            self.dragging=False;self.pressed=False
            target=drop_target(self.support_point(),self.owner.scene,self.owner.height(),self.default_pose)
            self.owner.place_drop(target,self.default_pose)
            self.hint.hide();self.setCursor(Qt.CursorShape.OpenHandCursor)

    def event(self,event):
        if event.type()==QEvent.Type.UngrabMouse and getattr(self,"dragging",False):
            QTimer.singleShot(0,self.cancel_pickup)
        return super().event(event)

    def shutdown(self):
        self.hint.close();self.close()
