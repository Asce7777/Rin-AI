"""Native Rin Control Center. Process and settings ownership stays in controller.

The overview uses an actual local model render, so opening this window does
not start a second dense 3D renderer, a microphone stream, or the assistant.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QRectF, QSize, QTimer, QEvent
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .chat_page import ChatPage
from .hud import CharacterArtwork, HudPanel, ModelStage, RingGauge
from .jobs_page import JobsPage
from .studio_page import StudioPage
from .ui import button, label, panel, set_tone

ROOT = Path(__file__).resolve().parents[1]

STYLE = """
QWidget { color: #dcecf2; font-family: 'Segoe UI'; font-size: 13px; }
QMainWindow, QWidget#AppBody { background: #060b12; }
QWidget#Sidebar { background: #070d15; border-right: 1px solid #143242; }
QFrame#Panel { background: #0b1620; border: 1px solid #17384a; border-radius: 4px; }
QFrame#HeroPanel, QFrame#HudPanel { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #0e2c38,stop:0.55 #0b1c28,stop:1 #09141e); border: 1px solid #1d5360; border-radius: 3px; }
QFrame#StagePanel { background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #0b1d29,stop:1 #070f18); border: 1px solid #1d5360; border-radius: 3px; }
QFrame#CompanionPanel { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #0b1d29,stop:1 #09141e); border: 1px solid #1a4553; border-radius: 3px; }
QFrame#MetricPanel { background: #0a141e; border: 1px solid #17384a; border-left: 2px solid #2a8f8a; border-radius: 3px; }
QFrame#ModelPanel { background: #0b1620; border: 1px solid #17384a; border-radius: 4px; }
QLabel { background: transparent; border: none; }
QLabel#Title { font-family: 'Bahnschrift', 'Segoe UI'; font-size: 30px; font-weight: 600; letter-spacing: 1.5px; color: #eaf7fa; }
QLabel#Heading { font-family: 'Bahnschrift', 'Segoe UI'; font-size: 19px; font-weight: 600; letter-spacing: 0.6px; color: #eaf7fa; }
QLabel#Subheading { font-size: 15px; font-weight: 600; }
QLabel#Muted { color: #86a2af; font-size: 13px; }
QLabel#Small { color: #6f8b98; font-size: 12px; }
QLabel#Eyebrow { font-family: 'Bahnschrift', 'Segoe UI'; color: #5fe6dc; font-size: 11px; font-weight: 700; letter-spacing: 2.6px; }
QLabel#HudTag { font-family: 'Bahnschrift', 'Segoe UI'; color: #f0b45a; font-size: 10px; font-weight: 700; letter-spacing: 2.2px; }
QLabel#HudClock { font-family: 'Bahnschrift', 'Segoe UI'; color: #7fb3bd; font-size: 12px; font-weight: 600; letter-spacing: 2.2px; padding-top: 8px; }
QLabel#Gold { color: #f0b45a; font-size: 12px; font-weight: 600; }
QLabel#HeroTitle { font-family: 'Bahnschrift', 'Segoe UI'; font-size: 28px; font-weight: 600; letter-spacing: 0.4px; color: #f2fbfc; }
QLabel#MetricValue { font-family: 'Bahnschrift', 'Segoe UI'; font-size: 34px; font-weight: 600; color: #c9f5f0; }
QLabel#MetricValue[tone='gold'] { color: #f0b45a; }
QLabel#MetricValue[tone='mint'] { color: #5fe6dc; }
QLabel#StatusPill { font-family: 'Bahnschrift', 'Segoe UI'; color: #86a2af; background: #0c1a25; border: 1px solid #23485a; border-radius: 2px; padding: 5px 12px; font-size: 12px; font-weight: 600; letter-spacing: 1.2px; }
QLabel#StatusPill[tone='mint'] { color: #5fe6dc; background: #0b2a2d; border-color: #2a8f8a; }
QLabel#StatusPill[tone='gold'] { color: #f0b45a; background: #2a2010; border-color: #7a5a26; }
QLabel#StatusPill[tone='error'] { color: #ff9aa2; background: #2c1318; border-color: #7a3640; }
QPushButton { font-family: 'Bahnschrift', 'Segoe UI'; background: #0d1d29; border: 1px solid #25566a; border-radius: 2px; padding: 10px 14px; font-weight: 600; letter-spacing: 0.6px; color: #cfeef2; }
QPushButton:hover { background: #12303d; border-color: #5fe6dc; color: #f2fbfc; }
QPushButton:pressed { background: #0a1820; }
QPushButton:disabled { color: #4d6875; background: #0a141c; border-color: #162a36; }
QPushButton:focus { border-color: #5fe6dc; }
QPushButton#ActionButton { background: #5fe6dc; color: #04201f; border: 1px solid #a5f7ef; padding: 10px 16px; }
QPushButton#ActionButton:hover { background: #8ef3ea; color: #04201f; }
QPushButton#ActionButton:pressed { background: #3fc9bf; }
QPushButton#ActionButton:disabled { color: #3f7a76; background: #0f3336; border-color: #1c4d50; }
QPushButton#PrimaryButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #4fd8cf,stop:1 #7ff0e6); color: #04201f; border: 1px solid #a5f7ef; padding: 13px 19px; font-size: 15px; }
QPushButton#PrimaryButton:hover { background: #a5f7ef; color: #04201f; }
QPushButton#PrimaryButton:pressed { background: #3fc9bf; }
QPushButton#PrimaryButton:disabled { color: #3f7a76; background: #0f3336; border-color: #1c4d50; }
QPushButton#QuietButton { background: transparent; color: #86b6bf; border-color: transparent; padding: 7px 9px; }
QPushButton#QuietButton:hover { background: #0f2632; color: #e6fbf8; border-color: #25566a; }
QPushButton#QuietButton:disabled { background: transparent; color: #46606c; }
QPushButton#SegmentButton { background: #08121b; color: #86a2af; border: 1px solid #23485a; padding: 7px 14px; border-radius: 0px; }
QPushButton#SegmentButton:hover { color: #e6fbf8; border-color: #3aa7a1; }
QPushButton#SegmentButton:checked { background: #0f3a3c; color: #7ff0e6; border-color: #5fe6dc; }
QPushButton#AskButton { background: #0b1b27; color: #bfe9e6; border: 1px solid #23485a; padding: 7px 12px; }
QPushButton#AskButton:hover { background: #12303a; color: #ffffff; border-color: #5fe6dc; }
QPushButton#AskButton:disabled { color: #3d5562; background: #08121b; border-color: #162b37; }
QPushButton#NavButton { text-align: left; color: #86a2af; background: transparent; border: 1px solid transparent; border-left: 2px solid transparent; padding: 13px 16px; border-radius: 0px; font-size: 14px; letter-spacing: 1.2px; }
QPushButton#NavButton:hover { background: #0c1c27; color: #e6fbf8; }
QPushButton#NavButton:checked { color: #5fe6dc; background: #0b2229; border-left: 2px solid #5fe6dc; }
QComboBox { background: #08121b; border: 1px solid #25566a; border-radius: 2px; padding: 11px 32px 11px 12px; min-height: 20px; }
QComboBox:hover, QComboBox:focus { border-color: #5fe6dc; }
QComboBox#CompactCombo { padding: 6px 30px 6px 10px; font-size: 12px; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url('@ASSETS@/chevron-down.svg'); width: 12px; height: 8px; }
QComboBox QAbstractItemView { background: #0c1a25; color: #dcecf2; selection-background-color: #14424a; selection-color: #e6fffb; border: 1px solid #2a8f8a; padding: 5px; }
QCheckBox { spacing: 10px; }
QCheckBox::indicator { width: 18px; height: 18px; border: 1px solid #2f6577; border-radius: 2px; background: #08121b; }
QCheckBox::indicator:checked { background: #5fe6dc; border: 1px solid #a5f7ef; image: url('@ASSETS@/check.svg'); }
QPlainTextEdit { background: #070e16; color: #a9c6cf; border: 1px solid #17384a; border-radius: 3px; padding: 12px; selection-background-color: #14424a; font-family: 'Cascadia Mono', 'Consolas'; font-size: 12px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #08121b; width: 8px; margin: 0; border-radius: 0px; }
QScrollBar::handle:vertical { background: #1f5360; min-height: 28px; border-radius: 0px; }
QScrollBar::handle:vertical:hover { background: #2a8f8a; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #08121b; height: 8px; margin: 0; border-radius: 0px; }
QScrollBar::handle:horizontal { background: #1f5360; min-width: 28px; border-radius: 0px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }
QTableWidget::indicator { width: 17px; height: 17px; border: 1px solid #3a7486; border-radius: 2px; background: #08121b; }
QTableWidget::indicator:checked { background: #5fe6dc; border: 1px solid #a5f7ef; image: url('@ASSETS@/check.svg'); }
QTableWidget::indicator:disabled { border-color: #1a3340; background: #0a151e; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QToolTip { color: #e6fbf8; background: #0c2630; border: 1px solid #2a8f8a; padding: 6px; }
QPushButton#FilterButton { background: #08121b; border: 1px solid #1f4a5b; padding: 8px 13px; border-radius: 2px; font-size: 12px; color: #86a2af; }
QPushButton#FilterButton:hover { border-color: #5fe6dc; color: #e6fbf8; }
QPushButton#FilterButton:checked { background: #0b2a2d; border-color: #5fe6dc; color: #5fe6dc; }
QLineEdit { background: #08121b; border: 1px solid #25566a; border-radius: 2px; padding: 11px 14px; color: #dcecf2; selection-background-color: #14424a; }
QLineEdit:focus { border-color: #5fe6dc; }
QTableWidget#RecordsTable { background: #08131c; border: 1px solid #17384a; border-radius: 3px; color: #dcecf2; selection-background-color: #103a41; selection-color: #e6fffb; outline: 0; gridline-color: #122a37; }
QTableWidget#RecordsTable::item { padding: 8px 12px; border-bottom: 1px solid #122a37; }
QTableWidget#RecordsTable::item:hover { background: #0d2430; }
QTableWidget#RecordsTable::item:selected { background: #103a41; }
QHeaderView::section { font-family: 'Bahnschrift', 'Segoe UI'; background: #0a1a24; color: #5fbfb8; border: 0; border-bottom: 1px solid #1d5360; padding: 12px; font-size: 10px; font-weight: 700; letter-spacing: 1.6px; }
QTextBrowser#ChatView { background: #070e16; color: #dcecf2; border: 1px solid #17384a; border-radius: 3px; padding: 16px; font-size: 14px; selection-background-color: #14424a; }
QPlainTextEdit#ChatInput { background: #08121b; color: #dcecf2; border: 1px solid #25566a; border-radius: 2px; padding: 10px 12px; font-family: 'Segoe UI'; font-size: 14px; }
QPlainTextEdit#ChatInput:focus { border-color: #5fe6dc; }
QFrame#VitalsStrip { background: #08121b; border: 1px solid #17384a; border-radius: 3px; }
QLabel#VitalValue { font-family: 'Bahnschrift', 'Segoe UI'; color: #c9f5f0; font-size: 14px; font-weight: 600; letter-spacing: 0.4px; }
QLabel#VitalValue[tone='gold'] { color: #f0b45a; }
QLabel#VitalValue[tone='error'] { color: #ff9aa2; }
QPlainTextEdit#LegalText { background: #08121b; border: 1px solid #25566a; color: #cfe2e8; font-family: 'Segoe UI'; font-size: 13px; }
QDialog { background: #060b12; }
QMessageBox { background: #0b1620; }
QWidget#DetailBody { background: transparent; }
QFrame#JobsBanner { background: #0b1620; border: 1px solid #17384a; border-left: 2px solid #2a8f8a; border-radius: 3px; }
QFrame#JobsBanner[tone='mint'] { background: #0a2426; border-color: #2a8f8a; }
QFrame#JobsBanner[tone='gold'] { background: #221a0c; border-color: #7a5a26; }
QFrame#JobsBanner[tone='error'] { background: #261217; border-color: #7a3640; }
QLabel#Small[tone='mint'] { color: #5fe6dc; }
QLabel#Small[tone='gold'] { color: #f0b45a; }
QSpinBox, QDoubleSpinBox { background: #08121b; border: 1px solid #25566a; border-radius: 2px; padding: 8px 10px; min-width: 64px; }
QSplitter::handle { background: transparent; width: 12px; }
QTableWidget#RecordsTable QPushButton { padding: 5px 9px; }
QMenu { background: #0c1a25; border: 1px solid #2a8f8a; padding: 4px; }
QMenu::item { padding: 7px 22px; }
QMenu::item:selected { background: #14424a; color: #e6fffb; }
"""


def icon_pixmap(size: int = 96) -> QPixmap:
    """Rin's mark: a segmented instrument ring around an "R", in her teal and amber."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#071620"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QRectF(size*.04, size*.04, size*.92, size*.92))
    ring = QRectF(size*.10, size*.10, size*.80, size*.80)
    pen = QPen(QColor("#5fe6dc"), size*.065)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    for index in range(4):                         # four segments with gaps, like the companion's shell
        painter.drawArc(ring, round((index*90+12)*16), round(66*16))
    painter.setPen(QPen(QColor("#f0b45a"), size*.03))
    painter.drawArc(QRectF(size*.20, size*.20, size*.60, size*.60), 200*16, 140*16)
    painter.setPen(QColor("#e6fbf8"))
    painter.setFont(QFont("Bahnschrift", round(size*.30), QFont.Weight.DemiBold))
    painter.drawText(QRectF(0, -size*.01, size, size), Qt.AlignmentFlag.AlignCenter, "R")
    painter.end()
    return pixmap


class ControlCenter(QMainWindow):
    """UI for the controller's explicit session ownership and settings API."""
    PAGE_TITLES = (("Dashboard", "Your companion, her job applications, and what needs you."),
                   ("Chat", "Type to Rin. Same brain, memory and tools as her voice; no microphone."),
                   ("Jobs", "Pick roles. Rin applies, and tells you plainly when she needs you."),
                   ("Studio", "Rin writes short stories, films them, posts what you approve, and learns from the first day."),
                   ("Voice & audio", "Choose how Rin hears you, where her voice plays, and how talkative she is."),
                   ("Activity", "Session events and checks, all in one place."))
    DASHBOARD, CHAT, JOBS, STUDIO, AUDIO, ACTIVITY = range(6)

    def __init__(self, controller, root: Path | None = None):
        super().__init__()
        self.controller = controller
        self.root = Path(root) if root else ROOT
        self._state: dict[str, Any] = {}
        self._dirty = False
        self._populating = False
        self._closing = False
        self._allow_close = False
        self._profiles: list[dict[str, Any]] = []
        self._operations: dict[str, Any] = {}
        self._jobs: dict[str, Any] = {}
        self._voice_active = self._discord_active = self._body_active = self._camera_active = False
        self._camera: dict[str, Any] = {}
        self.setWindowTitle("Rin Control Center")
        self.setWindowIcon(QIcon(icon_pixmap()))
        self.resize(1320, 920)
        self.setMinimumSize(1000, 760)
        self.setStyleSheet(STYLE.replace('@ASSETS@', (Path(__file__).parent/'assets').as_posix()))
        self._build()
        controller.state_changed.connect(self.render_state)
        controller.log_line.connect(self.append_log)
        controller.diagnostics_ready.connect(self.show_diagnostics)
        controller.error.connect(self.show_error)
        controller.shutdown_complete.connect(self._shutdown_finished)
        controller.jobs.stopped.connect(self._jobs_stopped)
        controller.operations_changed.connect(self.render_operations)
        controller.jobs.changed.connect(self.render_jobs)
        controller.chat.message.connect(self._chat_notice)
        if getattr(controller, 'body', None) is not None:
            controller.body.changed.connect(self.render_body)
            self.render_body(controller.body.snapshot())
        if getattr(controller, 'camera', None) is not None:
            controller.camera.changed.connect(self.render_camera)
            self.render_camera(controller.camera.snapshot())
        self.render_state(controller.snapshot())
        self.mode_combo.currentIndexChanged.connect(self._update_service_controls)

    def _build(self):
        body = QWidget()
        body.setObjectName("AppBody")
        self.setCentralWidget(body)
        outer = QHBoxLayout(body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(192)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(17, 28, 17, 23)
        left.setSpacing(11)
        logo = QLabel()
        logo.setPixmap(icon_pixmap(54))
        left.addWidget(logo)
        wordmark = label("RIN")
        wordmark.setStyleSheet("font-family: 'Bahnschrift', 'Segoe UI'; font-size: 32px; font-weight: 600; letter-spacing: 9px; color: #f2fbfc;")
        left.addWidget(wordmark)
        left.addWidget(label("CONTROL CENTER", "Eyebrow"))
        left.addSpacing(27)
        left.addWidget(label("WORKSPACE", "Small"))
        self.navigation = QButtonGroup(self)
        self.navigation.setExclusive(True)
        for index, (name, _) in enumerate(self.PAGE_TITLES):
            nav = button(name.replace('&', '&&'), lambda checked=False, i=index: self.set_page(i), "NavButton")
            nav.setCheckable(True)
            self.navigation.addButton(nav, index)
            left.addWidget(nav)
        left.addStretch()
        left.addWidget(label("ON THIS COMPUTER", "Eyebrow"))
        left.addWidget(label("Shutting down stops everything Rin is doing: applications, auto-apply checks, her browser, "
                             "voice and Discord. Closing this window does the same.", "Muted", True))
        left.addSpacing(8)
        self.shutdown_button = button("Shut down Rin", self.request_shutdown)
        self.shutdown_button.setToolTip("Stop everything Rin is doing and close her.")
        left.addWidget(self.shutdown_button)
        left.addSpacing(12)
        self.sidebar_status = label("Session stopped", "Small", True)
        left.addWidget(self.sidebar_status)
        outer.addWidget(sidebar)

        content = QWidget()
        main = QVBoxLayout(content)
        main.setContentsMargins(27, 25, 27, 18)
        main.setSpacing(17)
        header = QHBoxLayout()
        headings = QVBoxLayout()
        headings.setSpacing(5)
        self.page_title = label("Dashboard", "Title")
        self.page_description = label(self.PAGE_TITLES[0][1], "Muted", True)
        headings.addWidget(self.page_title)
        headings.addWidget(self.page_description)
        header.addLayout(headings, 1)
        self.clock_label = label("", "HudClock")
        self.clock_label.setAccessibleName("Date and time")
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(15000)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start()
        self._tick_clock()
        self.status_pill = label("Stopped", "StatusPill")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self.clock_label, 0, Qt.AlignmentFlag.AlignTop)
        header.addSpacing(14)
        header.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignTop)
        main.addLayout(header)

        self.banner = QFrame()
        self.banner.setStyleSheet("QFrame { background: #261217; border: 1px solid #7a3640; border-left: 2px solid #ff7a85; border-radius: 3px; }")
        banner_layout = QHBoxLayout(self.banner)
        banner_layout.setContentsMargins(13, 9, 8, 9)
        self.banner_text = label("", wrap=True)
        banner_layout.addWidget(self.banner_text, 1)
        banner_layout.addWidget(button("Dismiss", self.banner.hide, "QuietButton"))
        self.banner.hide()
        main.addWidget(self.banner)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._overview())
        self.chat_page = ChatPage(self.controller.chat)
        self.pages.addWidget(self.chat_page)
        self.jobs_page = JobsPage(self.controller.jobs)
        self.pages.addWidget(self.jobs_page)
        self.studio_page = StudioPage(self.controller.studio)
        self.pages.addWidget(self.studio_page)
        self.pages.addWidget(self._audio_page())
        self.pages.addWidget(self._activity_page())
        main.addWidget(self.pages, 1)
        footer = QHBoxLayout()
        self.owner_label = label("Everything runs on this computer", "Small")
        footer.addWidget(self.owner_label)
        footer.addStretch()
        self.footer_status = label("Ready when you are", "Small")
        footer.addWidget(self.footer_status)
        main.addLayout(footer)
        outer.addWidget(content, 1)
        self.set_page(0)

    def _overview(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.viewport().setObjectName("AppBody")
        page = QWidget()
        page.setObjectName("AppBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(15)

        top = QHBoxLayout()
        top.setSpacing(15)
        left = QVBoxLayout()
        left.setSpacing(15)
        hero = HudPanel("HeroPanel")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(25, 21, 22, 20)
        hero_layout.setSpacing(9)
        hero_layout.addWidget(label("RIN // ONLINE", "Eyebrow"))
        self.dashboard_heading = label("A clear view of what’s next.", "HeroTitle", True)
        hero_layout.addWidget(self.dashboard_heading)
        self.dashboard_detail = label("Send Rin after jobs, talk with her, or connect her to Discord.", "Muted", True)
        hero_layout.addWidget(self.dashboard_detail)
        hero_layout.addSpacing(4)
        launch = QHBoxLayout()
        launch.setSpacing(9)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Voice", "voice")
        self.mode_combo.addItem("Discord", "tasks")
        self.mode_combo.addItem("Voice + Discord", "both")
        self.mode_combo.setAccessibleName("Services to start")
        self.mode_combo.setMinimumWidth(140)
        self.launch_button = button("Start", self._start_selected)
        self.stop_all_button = button("Stop all", lambda: self._call('stop_all'), "QuietButton")
        launch.addWidget(button("Open Jobs  →", lambda: self.set_page(self.JOBS), "PrimaryButton"))
        launch.addWidget(button("Chat with Rin", lambda: self.set_page(self.CHAT)))
        launch.addSpacing(12)
        launch.addWidget(self.mode_combo)
        launch.addWidget(self.launch_button)
        launch.addWidget(self.stop_all_button)
        launch.addStretch()
        hero_layout.addLayout(launch)
        left.addWidget(hero)

        metrics = QHBoxLayout()
        metrics.setSpacing(12)
        self.metric_values = {}
        for key, title, note, tone in (
            ('sent', 'APPLICATIONS SENT', 'Confirmed by the employer', 'mint'),
            ('needs_you', 'NEEDS YOU', 'One step from you unblocks each', 'gold'),
            ('active', 'IN PROGRESS', 'Queued or being filled in now', ''),
        ):
            card = QFrame()
            card.setObjectName('MetricPanel')
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(17, 13, 17, 14)
            card_layout.setSpacing(4)
            card_layout.addWidget(label(title, 'Small'))
            value = label('—', 'MetricValue')
            value.setProperty('tone', tone)
            self.metric_values[key] = value
            card_layout.addWidget(value)
            note_label = label(note, 'Small', True)
            card_layout.addWidget(note_label)
            metrics.addWidget(card, 1)
        left.addLayout(metrics)

        # This computer at a glance: the same readings Rin gets from her pc_status tool.
        vitals = QFrame()
        vitals.setObjectName('VitalsStrip')
        vitals_layout = QHBoxLayout(vitals)
        vitals_layout.setContentsMargins(11, 10, 11, 10)
        vitals_layout.setSpacing(8)
        vitals_layout.addWidget(label('THIS COMPUTER', 'Eyebrow'))
        vitals_layout.addStretch(1)
        self.vital_values, self.vital_gauges = {}, {}
        for key, title in (('cpu', 'CPU'), ('ram', 'MEMORY'), ('gpu', 'GPU'), ('vram', 'VIDEO MEMORY'), ('disk', 'DISK')):
            if key == 'disk':
                # No gauge here, so this gap is all that separates it from the reading before it.
                vitals_layout.addSpacing(12)
            else:
                gauge = RingGauge()
                gauge.setAccessibleName(title.capitalize() + ' gauge')
                self.vital_gauges[key] = gauge
                vitals_layout.addWidget(gauge)
            reading = QVBoxLayout()
            reading.setSpacing(1)
            reading.addWidget(label(title, 'Small'))
            value = label('—', 'VitalValue')
            self.vital_values[key] = value
            reading.addWidget(value)
            vitals_layout.addLayout(reading)
            vitals_layout.addStretch(1)
        left.addWidget(vitals)
        left.addStretch(1)
        top.addLayout(left, 3)

        model_spec = {}
        try:
            model_spec = json.loads((self.root/'assets/rin/design/runtime-model.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        model_master = self.root/model_spec.get('authoring_master', 'assets/rin/blender/production-v6/rin-articulated-v6.blend')
        review = model_master.parent/'review/runtime'
        still = review/'idle-still.png' if (review/'idle-still.png').is_file() else review/'idle.png'
        self.stage = ModelStage(still, model_name=str(model_spec.get('name', '')))
        self.artwork = self.stage.artwork
        self.stage.desktop_requested.connect(lambda on: self._body_call('start' if on else 'stop'))
        top.addWidget(self.stage, 2)
        layout.addLayout(top)

        # Rin on the desktop: what she is doing, how lively she is, and things to ask her for.
        from .body import ACTIVITIES, LIVELINESS
        companion = HudPanel("CompanionPanel", bracket=10)
        companion_layout = QVBoxLayout(companion)
        companion_layout.setContentsMargins(19, 14, 19, 14)
        companion_layout.setSpacing(10)
        heading = QHBoxLayout()
        heading.setSpacing(12)
        heading.addWidget(label('DESKTOP COMPANION', 'Eyebrow'))
        self.body_pill = label('At home', 'StatusPill')
        heading.addWidget(self.body_pill)
        self.body_detail = label('Bring Rin onto the desktop and she will walk, climb your windows, nap and react to you.', 'Muted', True)
        heading.addWidget(self.body_detail, 1)
        companion_layout.addLayout(heading)
        controls = QHBoxLayout()
        controls.setSpacing(0)
        controls.addWidget(label('HOW LIVELY', 'Small'))
        controls.addSpacing(10)
        self.liveliness_group = QButtonGroup(self)
        self.liveliness_buttons = {}
        for text, level, tip in LIVELINESS:
            segment = button(text, lambda checked=False, l=level: self._set_liveliness(l), 'SegmentButton')
            segment.setCheckable(True)
            segment.setToolTip(tip)
            self.liveliness_group.addButton(segment)
            self.liveliness_buttons[level] = segment
            controls.addWidget(segment)
        controls.addSpacing(22)
        controls.addWidget(label('ASK HER TO', 'Small'))
        controls.addSpacing(10)
        self.ask_buttons = {}
        for text, name, tip in ACTIVITIES:
            ask = button(text, lambda checked=False, n=name: self._body_call('ask', n), 'AskButton')
            ask.setToolTip(tip)
            ask.setEnabled(False)
            self.ask_buttons[name] = ask
            controls.addWidget(ask)
            controls.addSpacing(6)
        controls.addStretch(1)
        companion_layout.addLayout(controls)
        options = QHBoxLayout()
        options.setSpacing(18)
        self.body_launch_checkbox = QCheckBox('Bring her out when this app opens')
        self.body_launch_checkbox.toggled.connect(lambda on: self._save_presence(desktop_on_launch=bool(on)))
        self.body_aside_checkbox = QCheckBox('Step aside for full-screen apps')
        self.body_aside_checkbox.setToolTip('She hides while a game or a full-screen video is in front, and comes back afterwards. Applies the next time she comes out.')
        self.body_aside_checkbox.toggled.connect(lambda on: self._save_presence(step_aside=bool(on)))
        options.addWidget(self.body_launch_checkbox)
        options.addWidget(self.body_aside_checkbox)
        options.addStretch(1)
        hint = label('On her: click or stroke to pet · drag to carry or toss · right-click to ask · Ctrl+wheel to resize', 'Small')
        options.addWidget(hint)
        companion_layout.addLayout(options)
        layout.addWidget(companion)

        # Her room camera: on or off, paused or not, and what it reports. Shown only where one is set up.
        self.camera_panel = HudPanel("CompanionPanel", bracket=10)
        camera_layout = QVBoxLayout(self.camera_panel)
        camera_layout.setContentsMargins(19, 12, 19, 12)
        camera_layout.setSpacing(8)
        camera_row = QHBoxLayout()
        camera_row.setSpacing(12)
        camera_row.addWidget(label('ROOM CAMERA', 'Eyebrow'))
        self.camera_pill = label('Off', 'StatusPill')
        camera_row.addWidget(self.camera_pill)
        self.camera_detail = label('', 'Muted', True)
        camera_row.addWidget(self.camera_detail, 1)
        self.camera_pause_button = button('Pause', self._toggle_camera_pause, 'QuietButton')
        self.camera_pause_button.setToolTip('While paused the camera hands out nothing about the room: no measurements, no photos, no names.')
        self.camera_button = button('Turn on', self._toggle_camera, 'QuietButton')
        camera_row.addWidget(self.camera_pause_button)
        camera_row.addWidget(self.camera_button)
        camera_layout.addLayout(camera_row)
        camera_options = QHBoxLayout()
        camera_options.setSpacing(18)
        self.camera_launch_checkbox = QCheckBox('Turn it on when this app opens')
        self.camera_launch_checkbox.toggled.connect(lambda on: self._save_presence(camera_on_launch=bool(on)))
        camera_options.addWidget(self.camera_launch_checkbox)
        camera_options.addStretch(1)
        camera_options.addWidget(label('Rin sees who is in view and how far away things are. Its pictures stay on this computer.', 'Small'))
        camera_layout.addLayout(camera_options)
        self.camera_panel.setVisible(False)
        layout.addWidget(self.camera_panel)

        services = QHBoxLayout()
        services.setSpacing(15)
        tasks, task_layout = panel()
        task_layout.setContentsMargins(21, 18, 21, 17)
        task_layout.setSpacing(9)
        title = QHBoxLayout()
        title.addWidget(label('Discord & automations', 'Heading'), 1)
        self.task_pill = label('Checking', 'StatusPill')
        title.addWidget(self.task_pill)
        task_layout.addLayout(title)
        self.task_detail = label('Reading the current worker state…', 'Muted', True)
        self.task_detail.setMinimumHeight(38)
        task_layout.addWidget(self.task_detail)
        task_states = QHBoxLayout()
        task_states.addWidget(label('DISCORD', 'Small'))
        self.discord_status = label('Not verified', 'Subheading')
        task_states.addWidget(self.discord_status, 1)
        task_layout.addLayout(task_states)
        task_layout.addWidget(label('Optional. Job applications do not need this; they run from the Jobs page.', 'Small', True))
        task_actions = QHBoxLayout()
        self.start_tasks_button = button('Start Discord', lambda: self._call('start_tasks'))
        self.stop_tasks_button = button('Stop Discord', lambda: self._call('stop_tasks'), 'QuietButton')
        self.start_tasks_button.setToolTip('Connect Rin to Discord and run her named automations, without the local voice session or avatar.')
        task_actions.addWidget(self.start_tasks_button, 1)
        task_actions.addWidget(self.stop_tasks_button)
        task_layout.addLayout(task_actions)
        services.addWidget(tasks, 1)

        session, session_layout = panel()
        session_layout.setContentsMargins(21, 18, 21, 17)
        session_layout.setSpacing(9)
        session_layout.addWidget(label('Voice & presence', 'Heading'))
        self.session_heading = label('Ready when you are', 'Subheading')
        self.session_detail = label('', 'Muted', True)
        self.session_detail.setMinimumHeight(38)
        session_layout.addWidget(self.session_heading)
        session_layout.addWidget(self.session_detail)
        states = QHBoxLayout()
        self.voice_status = label('Microphone off', 'Small', True)
        self.avatar_status = label('Avatar closed', 'Small', True)
        states.addWidget(self.voice_status, 1)
        states.addWidget(self.avatar_status, 1)
        session_layout.addLayout(states)
        actions = QHBoxLayout()
        self.start_button = button('Start voice', lambda: self._call('start'))
        self.stop_button = button('Stop voice', lambda: self._call('stop'), 'QuietButton')
        self.stop_button.setToolTip('Stop the voice session, avatar, and workshop started by this app. Background tasks continue.')
        actions.addWidget(self.start_button, 1)
        actions.addWidget(self.stop_button)
        session_layout.addLayout(actions)
        links = QHBoxLayout()
        self.restart_button = button('Restart voice', lambda: self._call('restart'), 'QuietButton')
        links.addWidget(self.restart_button)
        links.addWidget(button('Audio setup  →', lambda: self.set_page(self.AUDIO), 'QuietButton'))
        session_layout.addLayout(links)
        services.addWidget(session, 1)
        layout.addLayout(services)

        bottom = QHBoxLayout()
        bottom.setSpacing(15)
        activity, activity_layout = panel()
        activity_layout.setContentsMargins(21, 16, 21, 16)
        activity_layout.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(label('Latest activity', 'Subheading'), 1)
        row.addWidget(button('View all  →', lambda: self.set_page(self.ACTIVITY), 'QuietButton'))
        activity_layout.addLayout(row)
        self.latest_activity = label('No activity from services started here yet.', 'Muted', True)
        self.latest_activity.setMaximumHeight(48)
        activity_layout.addWidget(self.latest_activity)
        self.health_hint = label('', 'Small', True)
        activity_layout.addWidget(self.health_hint)
        bottom.addWidget(activity, 3)
        presence, presence_layout = panel()
        presence_layout.setContentsMargins(19, 16, 19, 16)
        presence_layout.setSpacing(5)
        presence_layout.addWidget(label('Rin’s model', 'Subheading'))
        self.workshop_button = button('Open 3D workshop  ↗', lambda: self._call('open_workshop'), 'QuietButton')
        presence_layout.addWidget(self.workshop_button)
        presence_layout.addWidget(button('Open model in Blender', lambda: self._call('open_model'), 'QuietButton'))
        bottom.addWidget(presence, 2)
        layout.addLayout(bottom)
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _tick_clock(self):
        from datetime import datetime
        self.clock_label.setText(datetime.now().strftime("%a %d %b  ·  %H:%M").upper())

    def _body_call(self, name, *args):
        body = getattr(self.controller, 'body', None)
        return getattr(body, name)(*args) if body is not None and not self._closing else False

    def _save_presence(self, **values):
        """A desktop-companion preference changed: saved at once, separate from the audio page's Save."""
        if self._populating or self._closing or not hasattr(self.controller, 'save_settings'):
            return
        self.controller.save_settings(values)

    def _set_liveliness(self, level):
        self._save_presence(liveliness=level)

    def render_body(self, state: dict):
        """Where her desktop body stands: the model panel's button and the companion strip."""
        self.stage.set_desktop(state)
        status = str(state.get('status') or 'off')
        self.body_pill.setText({'on': 'On desktop', 'hidden': 'Hidden', 'starting': 'Coming out', 'stopping': 'Leaving',
                                'error': 'Needs attention'}.get(status, 'At home'))
        set_tone(self.body_pill, {'on': 'mint', 'starting': 'gold', 'stopping': 'gold', 'hidden': 'gold', 'error': 'error'}.get(status, 'neutral'))
        running = bool(state.get('running'))
        self.body_detail.setText(str(state.get('detail') or '') if status != 'off' else
                                 'Bring Rin onto the desktop and she will walk, climb your windows, nap and react to you.')
        for ask in self.ask_buttons.values():
            ask.setEnabled(running and not self._closing)
        # A body this app started is one more thing "Stop all" stops, also while it is still coming out.
        self._body_active = bool(state.get('owned'))
        self._update_stop_all()

    def _update_stop_all(self):
        state = self._state
        self.stop_all_button.setEnabled(not self._closing and (
            state.get('status', 'stopped') in {'running', 'starting', 'stopping'} or bool(state.get('task_owned'))
            or bool(state.get('workshop_open')) or bool(state.get('calibrating')) or bool(state.get('chat_active'))
            or self._body_active or self._camera_active))

    def _camera_call(self, name, *args):
        camera = getattr(self.controller, 'camera', None)
        return getattr(camera, name)(*args) if camera is not None and not self._closing else False

    def _camera_in_use(self) -> bool:
        return bool(self._camera.get('wanted')) or self._camera.get('status') == 'stopping'

    def _toggle_camera(self):
        return self._camera_call('stop' if self._camera_in_use() else 'start')

    def _toggle_camera_pause(self):
        return self._camera_call('set_privacy', not self._camera.get('privacy'))

    def render_camera(self, state: dict):
        """Her room camera: the dashboard strip, which is hidden where no camera is set up."""
        self._camera = dict(state)
        self.camera_panel.setVisible(bool(state.get('available')))
        status = str(state.get('status') or 'off')
        self.camera_pill.setText({'on': 'On', 'private': 'Paused', 'starting': 'Starting', 'stopping': 'Turning off',
                                  'error': 'Needs attention'}.get(status, 'Off'))
        set_tone(self.camera_pill, {'on': 'mint', 'private': 'gold', 'starting': 'gold', 'stopping': 'gold',
                                    'error': 'error'}.get(status, 'neutral'))
        self.camera_detail.setText(str(state.get('detail') or ''))
        running, owned = bool(state.get('running')), bool(state.get('owned'))
        self.camera_button.setText('Turn off' if self._camera_in_use() else 'Turn on')
        self.camera_button.setEnabled(status != 'stopping' and not self._closing)
        self.camera_button.setToolTip('This camera program was started outside the app. The app lets go of it and it keeps '
                                      'running; pause it to stop it handing anything out.' if running and not owned else '')
        self.camera_pause_button.setText('Resume' if state.get('privacy') else 'Pause')
        self.camera_pause_button.setEnabled(running and not self._closing)
        # A camera this app turned on is one more thing "Stop all" turns off.
        self._camera_active = owned and self._camera_in_use()
        self._update_stop_all()

    def chat_in_front(self) -> bool:
        """True when the Chat page is what the user is looking at right now."""
        return self.isActiveWindow() and not self.isMinimized() and self.pages.currentIndex() == self.CHAT

    def _chat_notice(self, message: dict):
        """A reminder or alert arrived in Chat: flash the taskbar button unless Chat is already in front.
        The tray icon shows the text itself (``rin_app.tray``)."""
        if message.get('role') == 'notice' and not self.chat_in_front():
            QApplication.alert(self)

    def _start_selected(self):
        return self._call({'tasks': 'start_tasks', 'voice': 'start', 'both': 'start_all'}.get(self.mode_combo.currentData(), 'start_tasks'))

    def _audio_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("AppBody")
        scroll.viewport().setObjectName("AppBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(17)
        devices, devices_layout = panel()
        heading = QHBoxLayout()
        heading.addWidget(label("Your audio devices", "Heading"), 1)
        self.refresh_button = button("Refresh devices", lambda: self._call('refresh_devices'), "QuietButton")
        heading.addWidget(self.refresh_button)
        devices_layout.addLayout(heading)
        devices_layout.addWidget(label("Pick the input closest to your voice. These preferences apply the next time Rin starts.", "Muted", True))
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(8)
        self.input_combo, self.output_combo = QComboBox(), QComboBox()
        self.input_combo.setAccessibleName("Microphone input")
        self.output_combo.setAccessibleName("Speaker output")
        for combo in (self.input_combo, self.output_combo):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(15)
            combo.currentIndexChanged.connect(self._mark_dirty)
        grid.addWidget(label("Microphone", "Subheading"), 0, 0)
        grid.addWidget(label("Speakers / headphones", "Subheading"), 0, 1)
        grid.addWidget(self.input_combo, 1, 0)
        grid.addWidget(self.output_combo, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        devices_layout.addLayout(grid)
        self.mic_summary = label('', 'Small', True)
        self.speaker_summary = label('', 'Small', True)
        devices_layout.addWidget(self.mic_summary)
        devices_layout.addWidget(self.speaker_summary)
        devices_layout.addWidget(label("Refreshing the list does not record audio. Rin opens the selected microphone when you start her.", "Small", True))
        measure_row = QHBoxLayout()
        measure_row.setSpacing(18)
        self.calibration_hint = label("12-second local quiet/speech level check. No recording is saved.", "Muted", True)
        measure_row.addWidget(self.calibration_hint, 1)
        self.measure_button = button("Measure microphone", self.measure_microphone)
        measure_row.addWidget(self.measure_button)
        devices_layout.addLayout(measure_row)
        layout.addWidget(devices)

        transcription, transcription_layout = panel()
        transcription_layout.addWidget(label("Transcription", "Heading"))
        transcription_layout.addWidget(label("A local model turns your speech into text. Choose a balance of speed, language support, and recognition quality.", "Muted", True))
        self.profile_combo = QComboBox()
        self.profile_combo.setAccessibleName("Local transcription profile")
        self.profile_combo.currentIndexChanged.connect(self._profile_changed)
        transcription_layout.addWidget(self.profile_combo)
        self.profile_description = label("", "Muted", True)
        self.profile_description.setMinimumHeight(38)
        transcription_layout.addWidget(self.profile_description)
        self.profile_summary = label('', 'Gold', True)
        transcription_layout.addWidget(self.profile_summary)
        self.effective_summary = label('', 'Muted', True)
        transcription_layout.addWidget(self.effective_summary)
        effective = QHBoxLayout()
        self.model_status_heading = label("CONFIGURED MODEL", "Small")
        effective.addWidget(self.model_status_heading)
        effective.addStretch()
        transcription_layout.addLayout(effective)
        self.effective_model = label("Not running", "Subheading", True)
        transcription_layout.addWidget(self.effective_model)
        self.pending_notice = label("", "Gold", True)
        transcription_layout.addWidget(self.pending_notice)
        self.cloud_checkbox = QCheckBox("Allow cloud transcription if local recognition fails")
        self.cloud_checkbox.toggled.connect(self._mark_dirty)
        transcription_layout.addWidget(self.cloud_checkbox)
        transcription_layout.addWidget(label("Optional. This sends audio to the configured cloud provider and may incur usage charges. Leave off to keep speech recognition local.", "Small", True))
        layout.addWidget(transcription)

        presence, presence_layout = panel()
        presence_layout.addWidget(label("Desktop presence", "Heading"))
        self.avatar_checkbox = QCheckBox("Show Rin's desktop avatar when the session starts")
        self.avatar_checkbox.toggled.connect(self._mark_dirty)
        presence_layout.addWidget(self.avatar_checkbox)
        presence_layout.addWidget(label("The interactive workshop is available separately from the Dashboard.", "Muted", True))
        presence_layout.addSpacing(6)
        presence_layout.addWidget(label("How talkative Rin is", "Subheading"))
        self.chattiness_combo = QComboBox()
        self.chattiness_combo.setAccessibleName("How talkative Rin is")
        for value, text in (("quiet", "Quiet · only when spoken to"),
                            ("normal", "Normal · speaks up now and then"),
                            ("chatty", "Chatty · comments and reacts often")):
            self.chattiness_combo.addItem(text, value)
        self.chattiness_combo.currentIndexChanged.connect(self._mark_dirty)
        presence_layout.addWidget(self.chattiness_combo)
        presence_layout.addWidget(label(
            "During a quiet stretch in a voice session Rin may pick the conversation back up, react to what is "
            "on your screen, or share a thought. Reminders and alerts are always spoken. Telling her "
            "“be quiet” pauses it until you talk to her again.", "Small", True))
        layout.addWidget(presence)
        save_row = QHBoxLayout()
        self.settings_notice = label("Preferences are saved on this computer.", "Muted", True)
        save_row.addWidget(self.settings_notice, 1)
        self.save_button = button("Save preferences", self.save_preferences, "PrimaryButton")
        save_row.addWidget(self.save_button)
        layout.addStretch()
        scroll.setWidget(page)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(13)
        container_layout.addWidget(scroll, 1)
        container_layout.addLayout(save_row)
        return container

    def _activity_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        checks, checks_layout = panel()
        row = QHBoxLayout()
        title = QVBoxLayout()
        title.addWidget(label("Check your setup", "Heading"))
        title.addWidget(label("Inspect devices, dependencies, and session health.", "Muted", True))
        row.addLayout(title, 1)
        self.diagnostics_button = button("Run diagnostics", self.run_diagnostics)
        row.addWidget(self.diagnostics_button)
        self.cancel_calibration_button = button("Cancel microphone check", self.cancel_calibration)
        self.cancel_calibration_button.hide()
        row.addWidget(self.cancel_calibration_button)
        checks_layout.addLayout(row)
        self.calibration_status = label("", "Gold", True)
        self.calibration_status.hide()
        checks_layout.addWidget(self.calibration_status)
        self.diagnostics_text = QPlainTextEdit()
        self.diagnostics_text.setReadOnly(True)
        self.diagnostics_text.setPlaceholderText("Diagnostic results will appear here.")
        self.diagnostics_text.setMaximumHeight(180)
        self.diagnostics_text.hide()
        checks_layout.addWidget(self.diagnostics_text)
        layout.addWidget(checks)
        logs, logs_layout = panel()
        row = QHBoxLayout()
        row.addWidget(label("Session activity", "Heading"), 1)
        row.addWidget(button("Copy log", self.copy_log, "QuietButton"))
        row.addWidget(button("Clear view", self.clear_log, "QuietButton"))
        logs_layout.addLayout(row)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setPlaceholderText("Start Rin to see session activity. No background session is started by opening this app.")
        self.log_view.setAccessibleName("Rin session log")
        logs_layout.addWidget(self.log_view, 1)
        layout.addWidget(logs, 1)
        return page

    def set_page(self, index: int):
        self.pages.setCurrentIndex(index)
        self.navigation.button(index).setChecked(True)
        self.page_title.setText(self.PAGE_TITLES[index][0])
        self.page_description.setText(self.PAGE_TITLES[index][1])
        if index == self.AUDIO:
            self._call('refresh_devices')
        self.controller.studio.set_visible(index == self.STUDIO)

    def _call(self, name: str, *args):
        try:
            return getattr(self.controller, name)(*args)
        except Exception as error:
            self.show_error(str(error))
            return False

    @staticmethod
    def _display(value: Any, default: str) -> str:
        if isinstance(value, dict):
            return str(value.get('label') or value.get('status') or default)
        return str(value or default).replace('_', ' ').capitalize()

    def render_state(self, state: dict):
        self._state = dict(state)
        status = str(state.get('status', 'stopped'))
        calibrating = bool(state.get('calibrating'))
        running, changing = status == 'running', status in {'starting', 'stopping'}
        headings = {'stopped': 'Ready when you are', 'starting': 'Rin is getting ready',
                    'running': 'Rin is here with you', 'stopping': 'Closing the session', 'error': 'Rin needs your attention'}
        self.status_pill.setText('Microphone check' if calibrating else status.capitalize())
        set_tone(self.status_pill, 'gold' if calibrating else 'mint' if running else 'gold' if changing else 'error' if status == 'error' else 'neutral')
        self.session_heading.setText('Checking your microphone' if calibrating else headings.get(status, status.capitalize()))
        defaults = {'stopped': 'Choose your audio devices, then start a conversation with Rin.',
                    'starting': 'Loading the assistant and your selected voice setup.',
                    'running': 'Your voice session is active. You can stop it here at any time.',
                    'stopping': 'Rin and her desktop avatar are closing together.',
                    'error': 'Check the activity log for details, then try again.'}
        self.session_detail.setText('The local level check is running. Follow the quiet/speech prompts in Activity.' if calibrating else str(state.get('detail') or defaults.get(status, '')))
        self.start_button.setEnabled(status in {'stopped', 'error'} and not self._closing and not calibrating)
        self.start_button.setText('Starting…' if status == 'starting' else 'Start voice')
        self.stop_button.setEnabled(status in {'starting', 'running'} and not self._closing)
        self.stop_button.setText('Stopping…' if status == 'stopping' else 'Stop voice')
        self.restart_button.setEnabled(running and not self._closing)
        self.voice_status.setText('Measuring locally' if calibrating else self._display(state.get('voice_state'), 'Stopped'))
        self.avatar_status.setText(self._display(state.get('avatar_state'), 'Closed'))
        self.sidebar_status.setText('Microphone check active' if calibrating else 'Session '+status)
        self.footer_status.setText(self.footer_status.text() if self._closing else 'Measuring microphone locally' if calibrating else 'Session active' if running else 'Loading your session…' if status == 'starting' else 'Ready when you are')
        self.workshop_button.setEnabled(not self._closing)
        settings = state.get('settings') or {}
        profiles = state.get('profiles') or [
            {'id': 'small', 'label': 'Fast · small', 'description': 'Lower model load and fast local transcription.'},
            {'id': 'turbo', 'label': 'Balanced · large-v3-turbo', 'description': 'A useful starting point for speed and recognition quality.'},
            {'id': 'distil', 'label': 'English efficient · distil-large-v3', 'description': 'An English-focused local transcription model.'},
            {'id': 'quality', 'label': 'Accuracy · large-v3', 'description': 'The full model; requires more memory and processing time.'},
            {'id': 'custom', 'label': 'Custom configuration', 'description': 'Keep the transcription configuration already in the project.'},
        ]
        self._profiles = profiles
        self._populating = True
        try:
            self._fill_combo(self.input_combo, state.get('input_devices') or [],
                             self.input_combo.currentData() if self._dirty else settings.get('input_device'))
            self._fill_combo(self.output_combo, state.get('output_devices') or [],
                             self.output_combo.currentData() if self._dirty else settings.get('output_device'))
            self._fill_combo(self.profile_combo, profiles,
                             self.profile_combo.currentData() if self._dirty else settings.get('stt_profile', 'custom'), default=False)
            self.body_launch_checkbox.setChecked(bool(settings.get('desktop_on_launch', False)))
            self.body_aside_checkbox.setChecked(bool(settings.get('step_aside', True)))
            self.camera_launch_checkbox.setChecked(bool(settings.get('camera_on_launch', True)))
            for level, segment in self.liveliness_buttons.items():
                segment.setChecked(level == settings.get('liveliness', 'lively'))
            if not self._dirty:
                self.avatar_checkbox.setChecked(bool(settings.get('show_avatar', True)))
                self.cloud_checkbox.setChecked(bool(settings.get('allow_cloud_transcription', False)))
                self.chattiness_combo.setCurrentIndex(max(0, self.chattiness_combo.findData(settings.get('chattiness', 'normal'))))
        finally:
            self._populating = False
        self._update_profile_description()
        self.mic_summary.setText(self._device_label(state.get('input_devices') or [], settings.get('input_device'), 'System default microphone'))
        self.speaker_summary.setText(self._device_label(state.get('output_devices') or [], settings.get('output_device'), 'System default speakers'))
        profile = next((p for p in profiles if p.get('id') == settings.get('stt_profile')), None)
        self.profile_summary.setText(str(profile.get('label')) if profile else 'Custom transcription configuration')
        effective = state.get('effective_stt')
        if isinstance(effective, dict):
            effective = effective.get('label') or effective.get('model') or json.dumps(effective)
        effective_text = str(effective or ('Waiting for the speech model' if running or changing else 'Not running'))
        observed = bool(state.get('observed_stt')) and running
        self.model_status_heading.setText('ACTIVE TRANSCRIPTION' if observed else 'CONFIGURED MODEL')
        self.effective_model.setText(effective_text)
        self.effective_summary.setText(('Active: ' if observed else 'Configured: ')+effective_text if running else 'Your chosen model loads when Rin starts.')
        pending = bool(state.get('pending_restart'))
        self.pending_notice.setText('Saved changes are ready. Restart Rin to apply them.' if pending else
                                    'Local first · cloud fallback enabled.' if settings.get('allow_cloud_transcription') else
                                    'Local speech recognition · cloud fallback off.')
        if not self._dirty:
            self.settings_notice.setText('Saved changes apply on the next start.' if pending else 'Preferences are saved on this computer.')
        self.save_button.setEnabled(self._dirty and not self._closing)
        self._update_calibration_controls()
        self._update_service_controls()

    def _update_service_controls(self, *_):
        state = self._state
        voice = state.get('status', 'stopped')
        task = state.get('task_status', 'unknown')
        owned = bool(state.get('task_owned'))
        self.task_pill.setText({'external': 'Running elsewhere', 'unknown': 'Not verified'}.get(task, str(task).capitalize()))
        set_tone(self.task_pill, 'mint' if task in {'running', 'external'} else 'gold' if task in {'starting', 'stopping', 'unknown'} else 'error' if task == 'error' else 'neutral')
        self.task_detail.setText(str(state.get('task_detail') or 'Checking whether Discord is connected…'))
        connection = str(state.get('discord_connection') or 'unverified')
        self.discord_status.setText({'unverified': 'Not verified', 'connected': 'Connected', 'disconnected': 'Disconnected', 'connecting': 'Connecting…'}.get(connection, connection.replace('_', ' ').capitalize()))
        self.start_tasks_button.setEnabled(task in {'stopped', 'error'} and not self._closing)
        self.start_tasks_button.setText('Starting…' if task == 'starting' else 'Start Discord')
        self.stop_tasks_button.setEnabled(owned and task in {'starting', 'running', 'unknown'} and not self._closing)
        self.stop_tasks_button.setText('Stopping…' if task == 'stopping' else 'Stop Discord')
        self.stop_tasks_button.setToolTip('This Discord session was started outside the app. Use its original window to stop it.' if task == 'external' else 'Finish active work and stop the Discord session started here.')
        active_voice = voice in {'running', 'starting', 'stopping'}
        active_tasks = task in {'running', 'starting', 'stopping', 'external'}
        self._update_stop_all()
        selected = self.mode_combo.currentData()
        voice_ready = voice in {'stopped', 'error'} and not state.get('calibrating')
        tasks_ready = task in {'stopped', 'error'}
        self.launch_button.setEnabled(not self._closing and (tasks_ready if selected == 'tasks' else voice_ready if selected == 'voice' else voice_ready or tasks_ready))
        self.sidebar_status.setText('Voice: ' + str(voice) + '\nDiscord: ' + ('running elsewhere' if task == 'external' else str(task)))
        if not state.get('calibrating'):
            text, tone = ('Needs attention', 'error') if 'error' in {voice, task} else ('Services active', 'mint') if active_voice or active_tasks else ('Ready', 'neutral')
            self.status_pill.setText(text)
            set_tone(self.status_pill, tone)
        self._voice_active, self._discord_active = active_voice, active_tasks
        self._update_headline()
        if active_tasks and not active_voice:
            self.footer_status.setText('Discord connected · local voice off')

    def _update_headline(self):
        counts = self._jobs.get('counts') or {}
        working = next((row for row in self._jobs.get('rows', []) if row['state'] == 'working'), None)
        if working:
            self.dashboard_heading.setText('Rin is applying for you.')
            self.dashboard_detail.setText((working['title'] or 'A job') + ' — ' + (working['stage'] or 'starting'))
        elif counts.get('needs_you'):
            number = counts['needs_you']
            self.dashboard_heading.setText('Rin needs you for a moment.')
            self.dashboard_detail.setText(f"{number} application{'s are' if number != 1 else ' is'} waiting on you. "
                                          f"Open Jobs to fix {'them' if number != 1 else 'it'} in one step.")
        elif self._voice_active:
            self.dashboard_heading.setText('Your companion. Your work.')
            self.dashboard_detail.setText('Rin is listening. Ask her to find or apply to jobs, or use the Jobs page.')
        else:
            self.dashboard_heading.setText('Ready when you are.')
            self.dashboard_detail.setText('Send Rin after jobs, talk with her, or connect her to Discord.')

    def render_operations(self, snapshot: dict):
        """Discord worker health. Job progress arrives separately through render_jobs."""
        self._operations = dict(snapshot)
        warnings = snapshot.get('warnings') or []
        self.health_hint.setText(str(warnings[0]) if warnings else '')
        self.render_vitals(snapshot.get('vitals') or {})

    def render_vitals(self, vitals: dict):
        """Fill the dashboard's machine readout; a reading that is unavailable stays a dash."""
        def show(key, text, tone='neutral', fraction=None):
            self.vital_values[key].setText(text)
            set_tone(self.vital_values[key], tone)
            if key in self.vital_gauges:
                self.vital_gauges[key].set_value(fraction, tone)

        def level(value, warn, alarm):
            return 'error' if value >= alarm else 'gold' if value >= warn else 'neutral'

        cpu, ram = vitals.get('cpu_percent'), vitals.get('ram_percent')
        if cpu is not None:
            show('cpu', f'{cpu:.0f}%', level(cpu, 85, 97), cpu / 100)
        else:
            show('cpu', '—')
        if ram is not None:
            show('ram', f"{vitals['ram_used_gb']:.0f} / {vitals['ram_total_gb']:.0f} GB", level(ram, 85, 95), ram / 100)
        else:
            show('ram', '—')
        gpu = (vitals.get('gpus') or [None])[0]
        if gpu and gpu.get('load_percent') is not None:
            heat = gpu.get('temperature_c')
            show('gpu', f"{gpu['load_percent']:.0f}%" + (f' · {heat:.0f}°C' if heat is not None else ''),
                 level(heat, 80, 87) if heat is not None else 'neutral', gpu['load_percent'] / 100)
        else:
            show('gpu', '—')
        if gpu and gpu.get('vram_used_gb') is not None and gpu.get('vram_total_gb'):
            used = gpu['vram_used_gb'] / gpu['vram_total_gb']
            show('vram', f"{gpu['vram_used_gb']:.0f} / {gpu['vram_total_gb']:.0f} GB", level(100 * used, 90, 98), used)
        else:
            show('vram', '—')
        disk = (vitals.get('disks') or [None])[0]
        if disk:
            show('disk', f"{disk['free_gb']:.0f} GB free", 'error' if disk['free_percent'] <= 5 else
                 'gold' if disk['free_percent'] <= 10 else 'neutral')
        else:
            show('disk', '—')

    def render_jobs(self, snapshot: dict):
        if 'error' in snapshot:
            return
        self._jobs = snapshot
        counts = snapshot.get('counts') or {}
        for key, value in self.metric_values.items():
            number = counts.get(key)
            value.setText(f'{number:,}' if isinstance(number, int) else '—')
        self._update_headline()

    def _notify_visibility(self):
        self.controller.set_dashboard_visible(self.isVisible() and not self.isMinimized())

    def showEvent(self, event):
        super().showEvent(event)
        self._notify_visibility()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._notify_visibility()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._notify_visibility()

    @staticmethod
    def _device_label(items: list[dict], selected, fallback: str) -> str:
        return str(next((item.get('label') for item in items if item.get('id') == selected), None) or selected or fallback)

    @staticmethod
    def _fill_combo(combo: QComboBox, items: list[dict], selected, default: bool = True):
        existing = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
        values = [(str(item.get('label') or item.get('id') or 'System default'), item.get('id')) for item in items]
        if default:
            selected = '' if selected is None else str(selected)
            values = [(text, '' if value is None else str(value)) for text, value in values]
        if default and not any(value is None or value == '' for _, value in values):
            values.insert(0, ('System default', ''))
        if selected not in [value for _, value in values] and selected not in (None, ''):
            values.append((str(selected)+' · unavailable', selected))
        if existing != values:
            combo.clear()
            for text, value in values:
                combo.addItem(text, value)
        index = combo.findData(selected)
        combo.setCurrentIndex(index if index >= 0 else 0)

    def _mark_dirty(self, *args):
        if self._populating:
            return
        self._dirty = True
        self.save_button.setEnabled(not self._closing)
        self.settings_notice.setText('You have unsaved preferences.')
        self._update_calibration_controls()

    def _update_calibration_controls(self):
        calibrating = bool(self._state.get('calibrating'))
        allowed = self._state.get('status', 'stopped') in {'stopped', 'error'}
        self.measure_button.setEnabled(allowed and not calibrating and not self._closing and not self._dirty)
        self.measure_button.setText('Measuring…' if calibrating else 'Measure microphone')
        self.cancel_calibration_button.setVisible(calibrating)
        self.cancel_calibration_button.setEnabled(calibrating and not self._closing)
        self.input_combo.setEnabled(not calibrating)
        self.output_combo.setEnabled(not calibrating)
        self.refresh_button.setEnabled(not calibrating and not self._closing)
        self.diagnostics_button.setEnabled(not calibrating and not self._closing)
        if calibrating:
            self.calibration_hint.setText('Measurement is running. Follow the quiet/speech prompts in Activity.')
            if not self.calibration_status.text():
                self.calibration_status.setText('Preparing microphone check. Stay quiet first, then speak when prompted below.')
            self.calibration_status.show()
        elif self._dirty:
            self.calibration_hint.setText('Save your device preferences before measuring. The local check saves no recording.')
        elif not allowed:
            self.calibration_hint.setText('Stop Rin before measuring the microphone. This keeps the two audio sessions separate.')
        else:
            self.calibration_hint.setText('12-second local quiet/speech level check. No recording is saved.')
        self.measure_button.setToolTip(self.calibration_hint.text())

    def _profile_changed(self, *args):
        self._mark_dirty()
        self._update_profile_description()

    def _update_profile_description(self):
        chosen = self.profile_combo.currentData()
        info = next((profile for profile in self._profiles if profile.get('id') == chosen), {})
        self.profile_description.setText(str(info.get('description', '')))

    def save_preferences(self):
        preferences = {'input_device': str(self.input_combo.currentData() or ''), 'output_device': str(self.output_combo.currentData() or ''),
                       'stt_profile': self.profile_combo.currentData(), 'show_avatar': self.avatar_checkbox.isChecked(),
                       'allow_cloud_transcription': self.cloud_checkbox.isChecked(),
                       'chattiness': self.chattiness_combo.currentData() or 'normal'}
        result = self._call('save_settings', preferences)
        if result is not False:
            self._dirty = False
            self.render_state(self.controller.snapshot())

    def append_log(self, line: str):
        line = str(line).rstrip()
        if not line:
            return
        self.log_view.appendPlainText(line)
        self.latest_activity.setText(line[-180:])
        if self._state.get('calibrating'):
            for phase in ('QUIET (', 'SPEECH ('):
                if phase in line:
                    self.calibration_status.setText(line[line.index(phase):])
                    self.calibration_status.show()
                    break

    def copy_log(self):
        QApplication.clipboard().setText(self.log_view.toPlainText())
        self.footer_status.setText('Activity copied to clipboard')

    def clear_log(self):
        self.log_view.clear()
        self.latest_activity.setText('Activity view cleared. Your session is unchanged.')

    def run_diagnostics(self):
        self.set_page(self.ACTIVITY)
        self.diagnostics_button.setEnabled(False)
        self.diagnostics_text.setPlainText('Checking your setup…')
        self.diagnostics_text.show()
        result = self._call('run_diagnostics')
        if result is False:
            self.diagnostics_button.setEnabled(True)

    def measure_microphone(self):
        if self._closing or self._dirty or self._state.get('calibrating') or self._state.get('status', 'stopped') not in {'stopped', 'error'}:
            return
        self.set_page(self.ACTIVITY)
        self.calibration_status.setText('Preparing microphone check. Stay quiet for 4 seconds, then speak normally for 8 seconds when prompted.')
        self.calibration_status.show()
        self.diagnostics_text.setPlainText('Local level measurements will appear here. Audio is not saved or sent to a transcription service.')
        self.diagnostics_text.show()
        result = self._call('calibrate')
        if result is False:
            self.calibration_status.setText('Microphone check could not start. See the activity log or message above.')

    def cancel_calibration(self):
        result = self._call('cancel_calibration')
        if result is not False:
            self.calibration_status.setText('Microphone check cancelled. No recording was saved.')

    def show_diagnostics(self, result: dict):
        self.diagnostics_button.setEnabled(not self._state.get('calibrating') and not self._closing)
        self.diagnostics_text.setPlainText(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        self.diagnostics_text.show()
        if 'calibration' in result:
            self.calibration_status.setText('Microphone measurement complete. No recording was saved.')
            self.calibration_status.show()

    def show_error(self, message: str):
        self.banner_text.setText(str(message))
        self.banner.show()
        self.diagnostics_button.setEnabled(not self._state.get('calibrating') and not self._closing)

    def closeEvent(self, event):
        if self._allow_close:
            event.accept()
            return
        event.ignore()
        self.request_shutdown()

    def request_shutdown(self, *_):
        """Shut Rin down completely: applications, auto-apply checks, her browser, voice and Discord.

        When she is in the middle of an application you choose whether she finishes it first.
        """
        if self._closing:
            return False
        busy = self.controller.jobs.activity()
        now = True
        if busy.get("applying"):
            choice = self._ask_shutdown(busy)
            if choice is None:
                return False
            now = choice == "now"
        self._closing = True
        self.footer_status.setText("Finishing this application, then shutting down…" if not now else "Shutting down Rin…")
        self.centralWidget().setEnabled(False)
        if not now:
            self._waiting_box = QMessageBox(QMessageBox.Icon.Information, "Shutting down Rin",
                                            "Rin is finishing the application she is on, then shutting down. "
                                            "This usually takes under a minute.", parent=self)
            stop = self._waiting_box.addButton("Stop now", QMessageBox.ButtonRole.DestructiveRole)
            stop.clicked.connect(lambda: self.controller.jobs.shut_down(now=True))
            self._waiting_box.setModal(False)
            self._waiting_box.show()
        self.controller.jobs.shut_down(now=now)
        return True

    def _ask_shutdown(self, busy: dict) -> str | None:
        """'finish', 'now', or None to stay open."""
        waiting = busy.get("waiting", 0)
        box = QMessageBox(QMessageBox.Icon.Question, "Shut down Rin?",
                          f"Rin is applying to {busy.get('title') or 'a job'} right now"
                          + (f", with {waiting} more waiting." if waiting else "."), parent=self)
        box.setInformativeText("Finish this one: she completes it, then shuts down. Anything still waiting stays in the "
                               "queue for next time.\n\nStop now: she drops it before sending. If she is already on "
                               "the Submit step she finishes that first, so nothing is left half-sent.")
        finish = box.addButton("Finish this one, then shut down", QMessageBox.ButtonRole.AcceptRole)
        stop = box.addButton("Stop now", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(finish)
        box.exec()
        return "finish" if box.clickedButton() is finish else "now" if box.clickedButton() is stop else None

    def _jobs_stopped(self):
        """Application work has ended; now close voice, Discord and the window."""
        if getattr(self, "_waiting_box", None) is not None:
            self._waiting_box.close()
            self._waiting_box = None
        if not self._closing:
            return
        self.footer_status.setText("Shutting down Rin…")
        if self._call('shutdown') is False:
            self._closing = False
            self.centralWidget().setEnabled(True)

    def _shutdown_finished(self):
        self.stage.unload()
        self._allow_close = True
        QTimer.singleShot(0, self.close)

