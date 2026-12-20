"""Instrument-panel widgets for the Control Center: bracketed panels, ring gauges, and
the panel that shows Rin's model (a still by default, the live 3D model on request)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget

from .ui import button, label

ACCENT = "#5fe6dc"
AMBER = "#f0b45a"
ALERT = "#ff7a85"
TRACK = "#17303c"
TONES = {"neutral": ACCENT, "mint": ACCENT, "gold": AMBER, "error": ALERT}


class HudPanel(QFrame):
    """A panel with corner brackets drawn over its stylesheet background."""

    def __init__(self, name: str = "HudPanel", bracket: int = 14, colour: str = ACCENT):
        super().__init__()
        self.setObjectName(name)
        self._bracket, self._colour = bracket, QColor(colour)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        pen = QPen(self._colour, 2)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        w, h, b = self.width() - 1, self.height() - 1, self._bracket
        for x, y, dx, dy in ((1, 1, 1, 1), (w, 1, -1, 1), (1, h, 1, -1), (w, h, -1, -1)):
            painter.drawLine(x, y, x + dx * b, y)
            painter.drawLine(x, y, x, y + dy * b)
        painter.end()


class RingGauge(QWidget):
    """A small arc gauge. ``set_value(None)`` shows an empty track for an unknown reading."""

    def __init__(self, size: int = 46):
        super().__init__()
        self._value = None
        self._shown = 0.0               # what is drawn; it eases toward ``_value``
        self._tone = "neutral"
        self.setFixedSize(size, size)
        self.setAccessibleName("Gauge")
        self._ease = QTimer(self)
        self._ease.setInterval(30)
        self._ease.timeout.connect(self._step)

    def value(self):
        return self._value

    def tone(self) -> str:
        return self._tone

    def set_value(self, value, tone: str = "neutral") -> None:
        value = None if value is None else max(0.0, min(1.0, float(value)))
        tone = tone if tone in TONES else "neutral"
        if (value, tone) != (self._value, self._tone):
            first = self._value is None
            self._value, self._tone = value, tone
            if value is None or first or not self.isVisible():
                self._shown = value or 0.0
                self._ease.stop()
            else:
                self._ease.start()
            self.update()

    def _step(self):
        gap = (self._value or 0.0) - self._shown
        if abs(gap) < 0.004:
            self._shown = self._value or 0.0
            self._ease.stop()
        else:
            self._shown += gap * 0.22
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        thickness = max(3.0, self.width() * 0.10)
        rect = QRectF(thickness, thickness, self.width() - 2 * thickness, self.height() - 2 * thickness)
        start, sweep = 225 * 16, -270 * 16                      # a 270 degree dial opening downward
        track = QPen(QColor(TRACK), thickness)
        track.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(track)
        painter.drawArc(rect, start, sweep)
        if self._value is not None:
            colour = QColor(TONES[self._tone])
            glow = QColor(colour)
            glow.setAlpha(60)
            for pen_colour, width in ((glow, thickness * 2.0), (colour, thickness)):
                pen = QPen(pen_colour, width)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                painter.setPen(pen)
                painter.drawArc(rect, start, round(sweep * max(self._shown, 0.012)))
            painter.setPen(colour)
            font = QFont("Bahnschrift", max(7, round(self.width() * 0.20)), QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, str(round(self._value * 100)))
        painter.end()


class CharacterArtwork(QWidget):
    """The selected model's own review render, cropped to her; no renderer is running."""

    def __init__(self, image_path: Path):
        super().__init__()
        self.pixmap = QPixmap(str(image_path))
        self.setMinimumSize(110, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Preview of Rin's selected 3D model")
        self._turn = 0.0
        self._clock = QTimer(self)          # turns the backdrop's rings; runs only while this is on screen
        self._clock.setInterval(50)
        self._clock.timeout.connect(self._advance)

    def showEvent(self, event):
        super().showEvent(event)
        self._clock.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._clock.stop()

    def _advance(self):
        self._turn = (self._turn + 0.35) % 360.0
        self.update()

    def _backdrop(self, painter: QPainter):
        """The instrument stage she stands on: a glow, turning rings, a floor ellipse and a faint grid."""
        w, h = self.width(), self.height()
        centre = QPointF(w / 2, h * 0.56)
        glow = QRadialGradient(centre, max(w, h) * 0.62)
        glow.setColorAt(0.0, QColor(18, 58, 68, 150))
        glow.setColorAt(0.55, QColor(10, 28, 40, 70))
        glow.setColorAt(1.0, QColor(6, 12, 20, 0))
        painter.fillRect(self.rect(), glow)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        grid = QPen(QColor(95, 230, 220, 14), 1)
        painter.setPen(grid)
        for x in range(0, w, 30):
            painter.drawLine(x, 0, x, h)
        for y in range(0, h, 30):
            painter.drawLine(0, y, w, y)
        size = min(w, h)
        for radius, colour, style, speed in ((0.46, QColor(63, 185, 176, 70), Qt.PenStyle.DashLine, 1.0),
                                             (0.34, QColor(226, 169, 90, 80), Qt.PenStyle.SolidLine, -1.7),
                                             (0.58, QColor(63, 185, 176, 34), Qt.PenStyle.SolidLine, 0.0)):
            pen = QPen(colour, 1.2, style)
            painter.setPen(pen)
            box = QRectF(centre.x() - size * radius, centre.y() - size * radius, size * radius * 2, size * radius * 2)
            if speed:
                # An open arc reads as turning; a closed circle would look the same at every angle.
                painter.drawArc(box, round(self._turn * speed * 16), 300 * 16)
            else:
                painter.drawEllipse(box)
        floor = QRectF(w * 0.18, h * 0.90, w * 0.64, h * 0.075)
        painter.setPen(QPen(QColor(71, 201, 191, 110), 1.2))
        painter.setBrush(QColor(63, 215, 203, 26))
        painter.drawEllipse(floor)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def paintEvent(self, event):
        painter = QPainter(self)
        self._backdrop(painter)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.pixmap.isNull():
            painter.setPen(QColor("#7f9aa8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Model preview unavailable")
            return
        width, height = self.pixmap.width(), self.pixmap.height()
        source = QRectF(width * .22, height * .17, width * .62, height * .76)
        ratio = min(self.width() / source.width(), self.height() / source.height())
        target = QRectF((self.width() - source.width() * ratio) / 2, (self.height() - source.height() * ratio) / 2,
                        source.width() * ratio, source.height() * ratio)
        painter.drawPixmap(target, self.pixmap, source)


def create_live_view(parent: QWidget):
    """Rin's live model in an embedded browser view that can only read her own asset folder.

    Imported lazily: the web engine is only loaded when someone asks for the live model.
    """
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QColor as _QColor
    from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication
    from avatar.renderer3d import ASSETS, LocalOnly, Page

    view = QWebEngineView(parent)
    profile = QWebEngineProfile(QApplication.instance())      # off the record; outlives its page
    interceptor = LocalOnly(profile)
    profile.setUrlRequestInterceptor(interceptor)
    page = Page(profile, view)
    page.destroyed.connect(profile.deleteLater)
    page.setBackgroundColor(_QColor("#060c14"))
    settings = page.settings()
    settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
    settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)
    view.setPage(page)
    view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
    url = QUrl.fromLocalFile(str(ASSETS / "web/index.html"))
    url.setQuery("stage=1")
    view.load(url)
    view.rin_keepalive = (profile, interceptor, page)
    return view


class ModelStage(HudPanel):
    """Rin's model: a still render until **Load live model** starts the 3D view in this panel.

    The live view holds her full-resolution model on the graphics card, so it is opt-in and
    can be unloaded again. ``view_factory`` is replaceable for tests.
    """
    changed = Signal(bool)          # True while the live model is loaded
    desktop_requested = Signal(bool)  # True: bring her onto the desktop; False: send her home

    def __init__(self, image_path: Path, *, model_name: str = "", view_factory=create_live_view):
        super().__init__("StagePanel", bracket=18)
        self._factory = view_factory
        self._view = None
        self.setMinimumSize(QSize(300, 380))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(label("RIN // MODEL", "Eyebrow"))
        header.addStretch()
        self.caption = label(model_name.upper() or "STILL PREVIEW", "HudTag")
        header.addWidget(self.caption)
        outer.addLayout(header)
        self._stack_host = QWidget()
        self._stack = QStackedLayout(self._stack_host)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self.artwork = CharacterArtwork(image_path)
        self.artwork.setToolTip("Still preview of Rin's selected model. No 3D renderer is running.")
        self._stack.addWidget(self.artwork)
        outer.addWidget(self._stack_host, 1)
        self.status = label("Still preview. The live model loads on request.", "Small", True)
        outer.addWidget(self.status)
        # Her real presence: out on the desktop, walking about. No voice session is needed.
        self._desktop_on = False
        self.desktop_button = button("Bring Rin onto the desktop", self._toggle_desktop, "ActionButton")
        self.desktop_button.setToolTip("Rin steps out onto your desktop: she walks, climbs your windows, naps and reacts to you. "
                                       "No microphone or voice session is started.")
        outer.addWidget(self.desktop_button)
        self.desktop_state = label("She is not on the desktop.", "Small", True)
        outer.addWidget(self.desktop_state)
        actions = QHBoxLayout()
        self.load_button = button("Load live model here", self.load, "QuietButton")
        self.load_button.setToolTip("Show Rin's full 3D model in this panel, animated. Uses the graphics card while loaded.")
        self.unload_button = button("Unload", self.unload, "QuietButton")
        self.unload_button.hide()
        actions.addWidget(self.load_button, 1)
        actions.addWidget(self.unload_button)
        outer.addLayout(actions)
        self._model_name = model_name

    @property
    def live(self) -> bool:
        return self._view is not None

    def _toggle_desktop(self):
        self.desktop_requested.emit(not self._desktop_on)

    def set_desktop(self, state: dict) -> None:
        """Show where her desktop body stands (see ``rin_app.body.BodyController``)."""
        status = str(state.get("status") or "off")
        self._desktop_on = bool(state.get("wanted")) or status in {"on", "starting"} and bool(state.get("owned"))
        self.desktop_button.setText({"starting": "Coming out…", "stopping": "Heading home…"}.get(
            status, "Send Rin home" if self._desktop_on else "Bring Rin onto the desktop"))
        # Still clickable while she is coming out: a click then sends her home, so a renderer
        # that never shows up cannot leave this button stuck.
        self.desktop_button.setEnabled(status != "stopping")
        self.desktop_button.setObjectName("" if self._desktop_on and status != "starting" else "ActionButton")
        self.desktop_button.style().unpolish(self.desktop_button)
        self.desktop_button.style().polish(self.desktop_button)
        self.desktop_state.setText(str(state.get("detail") or "She is not on the desktop."))

    def load(self) -> bool:
        if self._view is not None:
            return True
        try:
            self._view = self._factory(self._stack_host)
        except Exception as error:                      # missing web engine, GPU process refused, ...
            self._view = None
            self.status.setText(f"The live model could not start ({type(error).__name__}). The still preview is shown.")
            return False
        self._stack.addWidget(self._view)
        self._stack.setCurrentWidget(self._view)
        self.load_button.hide()
        self.unload_button.show()
        self.caption.setText("LIVE")
        self.status.setText("Live model. Drag to turn her; click her to be greeted.")
        self.changed.emit(True)
        return True

    def unload(self) -> None:
        view, self._view = self._view, None
        if view is None:
            return
        self._stack.setCurrentWidget(self.artwork)
        self._stack.removeWidget(view)
        view.close()
        view.deleteLater()
        self.unload_button.hide()
        self.load_button.show()
        self.caption.setText(self._model_name.upper() or "STILL PREVIEW")
        self.status.setText("Still preview. The live model loads on request.")
        self.changed.emit(False)
