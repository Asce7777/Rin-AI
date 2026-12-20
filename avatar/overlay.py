"""Transparent, click-through desktop renderer for VTube Studio Spout2.

Qt stays on this process's main thread. A dedicated receiver thread copies
Spout's premultiplied RGBA frames, with one latest frame (no video queue).
"""
import random
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPoint, QPropertyAnimation, QEasingCurve, QRectF
from PySide6.QtGui import QImage, QPainter, QCursor, QIcon, QColor, QPixmap
from PySide6.QtWidgets import QApplication, QWidget, QSystemTrayIcon, QMenu
from avatar.presentation import placement


class SpoutFrames:
    def __init__(self, sender, presentation, stop_event, fps=60):
        self.sender, self.presentation, self.stop_event = sender, presentation, stop_event
        self.fps = fps
        self.lock = threading.Lock()
        self.image = None
        self.thread = threading.Thread(target=self._receive, name="avatar-spout", daemon=True)
        self.thread.start()

    def _receive(self):
        import SpoutGL
        from SpoutGL.enums import GL_RGBA
        buffer = None
        dimensions = None
        last_seen = 0.0
        bounds = None
        model_id = None
        measured_at, frame_count = time.monotonic(), 0
        try:
            with SpoutGL.SpoutReceiver() as receiver:
                receiver.setReceiverName(self.sender)
                while not self.stop_event.is_set():
                    begin = time.monotonic()
                    current_model = self.presentation.status().get("model_id")
                    if current_model != model_id:
                        bounds, model_id = None, current_model
                    result = receiver.receiveImage(buffer, GL_RGBA, False, 0)
                    width, height = receiver.getSenderWidth(), receiver.getSenderHeight()
                    if receiver.isUpdated() or (width, height) != dimensions:
                        if 0 < width <= 8192 and 0 < height <= 8192 and width * height <= 16777216:
                            buffer = np.zeros((height, width, 4), dtype=np.uint8)
                            dimensions, bounds = (width, height), None
                        else:
                            buffer, dimensions = None, None
                            self.presentation.report(receiving=False, error="Spout frame exceeds the supported 16 megapixel limit")
                            self.stop_event.wait(0.5)
                        continue
                    if result and buffer is not None and receiver.isFrameNew():
                        last_seen = begin
                        # Inspect a downsampled alpha plane; no RGB chroma keying.
                        alpha = buffer[::4, ::4, 3]
                        nonzero = alpha > 8
                        fraction = float(nonzero.mean())
                        if fraction > 0.98:
                            with self.lock:
                                self.image = None
                            self.presentation.report(receiving=False, error="Choose Color Picker background and enable Transparent in capture in VTube Studio")
                        elif fraction > 0.0001:
                            ys, xs = np.nonzero(nonzero)
                            found = (max(0, int(xs.min()) * 4 - 28), max(0, int(ys.min()) * 4 - 28),
                                     min(width, (int(xs.max()) + 1) * 4 + 28), min(height, (int(ys.max()) + 1) * 4 + 28))
                            # A union prevents the model's breathing from resizing her body.
                            bounds = found if bounds is None else (min(bounds[0], found[0]), min(bounds[1], found[1]), max(bounds[2], found[2]), max(bounds[3], found[3]))
                            x0, y0, x1, y1 = bounds
                            pixels = np.ascontiguousarray(buffer[y0:y1, x0:x1])
                            image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format.Format_RGBA8888_Premultiplied).copy()
                            with self.lock:
                                self.image = image
                            frame_count += 1
                            self.presentation.report(receiving=True, error=None, source_width=width, source_height=height)
                    if begin - measured_at >= 2:
                        self.presentation.report(render_fps=round(frame_count / (begin - measured_at), 1))
                        measured_at, frame_count = begin, 0
                    if begin - last_seen > 2:
                        with self.lock:
                            self.image = None
                        self.presentation.report(receiving=False, error="Waiting for VTube Studio Spout output")
                    interval = 1 / self.fps if self.presentation.status()["visible"] else 0.2
                    self.stop_event.wait(max(0, interval - (time.monotonic() - begin)))
        except Exception as exc:
            self.presentation.report(receiving=False, error=f"Spout receiver: {exc}")
            print(f"[AVATAR] Spout receiver: {exc}", flush=True)

    def latest(self):
        with self.lock:
            return self.image

    def close(self):
        self.thread.join(timeout=2)


class DesktopAvatar(QWidget):
    def __init__(self, app, settings, presentation, service, stop_event):
        super().__init__()
        self.app, self.presentation, self.service, self.stop_event = app, presentation, service, stop_event
        self.setWindowTitle("Rin Desktop Avatar")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                            Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput |
                            Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.frames = SpoutFrames(settings.sender, presentation, stop_event, settings.fps)
        self.settings = settings
        self.animation = QPropertyAnimation(self, b"pos", self)
        self.animation.setDuration(950)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.revision = -1
        self.next_roam = time.monotonic() + 50
        self.tray = QSystemTrayIcon(self._icon(), self)
        self.tray.setToolTip("Rin · Desktop companion")
        self.menu = QMenu()
        self.status_action = self.menu.addAction("Connecting to VTube Studio…")
        self.status_action.setEnabled(False)
        self.menu.addSeparator()
        for label, action in (("Show Rin", "show"), ("Hide Rin", "hide")):
            self.menu.addAction(label, lambda _checked=False, a=action: self.presentation.command(a, {}))
        positions = self.menu.addMenu("Move to")
        for position in ("bottom-left", "bottom-right", "top-left", "top-right", "center", "cursor"):
            positions.addAction(position.replace("-", " ").title(), lambda _checked=False, p=position: self.presentation.command("move", {"position": p}))
        sizes = self.menu.addMenu("Size")
        for size in (300, 440, 600, 800):
            sizes.addAction(f"{size} px tall", lambda _checked=False, s=size: self.presentation.command("resize", {"height": s}))
        self.roam_action = self.menu.addAction("Gentle roaming")
        self.roam_action.setCheckable(True)
        self.roam_action.toggled.connect(lambda enabled: self.presentation.command("roam", {"enabled": enabled}))
        expressions = self.menu.addMenu("Expression")
        for name in ("neutral", "attentive", "curious", "amused", "concerned", "surprised"):
            expressions.addAction(name.title(), lambda _checked=False, n=name: service.motion.set_expression(n))
        gestures = self.menu.addMenu("Gesture")
        for name in ("nod", "shake", "tilt"):
            gestures.addAction(name.title(), lambda _checked=False, n=name: service.motion.set_gesture(n))
        self.menu.addSeparator()
        self.menu.addAction("Quit avatar", self.quit_host)
        self.tray.setContextMenu(self.menu)
        self.tray.show()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(max(16, round(1000 / settings.fps)))
        self.tick()

    def quit_host(self):
        from avatar.transport import request_shutdown
        request_shutdown(self.settings, self.stop_event)

    @staticmethod
    def _icon():
        pixmap = QPixmap(32, 32)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#9a85ef"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(2, 2, 28, 28)
        painter.setBrush(QColor("#f5f0ff"))
        painter.drawEllipse(10, 8, 4, 5)
        painter.drawEllipse(20, 8, 4, 5)
        painter.drawRoundedRect(12, 20, 10, 3, 1, 1)
        painter.end()
        return QIcon(pixmap)

    def tick(self):
        if self.stop_event.is_set():
            self.app.quit()
            return
        state = self.presentation.status()
        screens = self.app.screens()
        if not screens:
            return
        screen = screens[min(state["monitor"], len(screens) - 1)]
        if state["position"] == "cursor":
            screen = self.app.screenAt(QCursor.pos()) or screen
        area = screen.availableGeometry()
        height = min(state["height"], area.height())
        width = min(int(height * 0.68), area.width())
        if state["roam"] and time.monotonic() >= self.next_roam and self.service.motion.phase == "idle":
            position = random.choice(("bottom-left", "bottom-right"))
            self.presentation.command("move", {"position": position, "monitor": state["monitor"]})
            self.presentation.command("roam", {"enabled": True})
            self.next_roam = time.monotonic() + random.uniform(45, 90)
            state = self.presentation.status()
        geometry = (area.x(), area.y(), area.x() + area.width(), area.y() + area.height())
        if state["revision"] != self.revision or getattr(self, "area", None) != geometry:
            first = self.revision < 0
            self.revision, self.area = state["revision"], geometry
            self.resize(width, height)
            cursor = QCursor.pos()
            x, y = placement(geometry, width, height, state["position"], (cursor.x(), cursor.y()))
            self.animation.stop()
            if first:
                self.move(x, y)
            else:
                self.animation.setStartValue(self.pos())
                self.animation.setEndValue(QPoint(x, y))
                self.animation.start()
            self.setVisible(state["visible"])
            self.roam_action.blockSignals(True)
            self.roam_action.setChecked(state["roam"])
            self.roam_action.blockSignals(False)
        status = self.service.status()
        self.presentation.report(model_id=status.get("model_id"))
        label = f"Rin · {status['model']}" if status["connected"] else "VTube Studio disconnected · retrying"
        if state.get("error"):
            label = state["error"]
        self.status_action.setText(label)
        self.tray.setToolTip(label[:120])
        self.update()

    def paintEvent(self, event):
        image = self.frames.latest()
        if image is None or image.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        scale = min(self.width() / image.width(), self.height() / image.height())
        width, height = image.width() * scale, image.height() * scale
        painter.drawImage(QRectF((self.width() - width) / 2, self.height() - height, width, height), image)

    def shutdown(self):
        self.timer.stop()
        self.tray.hide()
        self.hide()
        self.frames.close()


def run_overlay(settings, presentation, service, stop_event):
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = DesktopAvatar(app, settings, presentation, service, stop_event)
    try:
        return app.exec()
    finally:
        stop_event.set()
        window.shutdown()
