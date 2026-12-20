"""Small shared widget helpers so every page is built the same way."""
from __future__ import annotations

from datetime import datetime
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout


def label(text: str, kind: str = "", wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if kind:
        widget.setObjectName(kind)
    widget.setWordWrap(wrap)
    return widget


def button(text: str, callback, kind: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if kind:
        widget.setObjectName(kind)
    widget.clicked.connect(callback)
    return widget


def panel() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(23, 21, 23, 22)
    layout.setSpacing(13)
    return frame, layout


def set_tone(widget, tone: str) -> None:
    """Apply a named colour role ('mint', 'gold', 'error', 'neutral') defined once in the stylesheet."""
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def ago(timestamp) -> str:
    """'just now', '5 min ago', 'Nov 9' - for any epoch-seconds value."""
    if not isinstance(timestamp, (int, float)) or timestamp <= 0:
        return ""
    seconds = max(0, time.time() - timestamp)
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        hours = int(seconds // 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    if seconds < 7 * 86400:
        days = int(seconds // 86400)
        return f"{days} day{'s' if days != 1 else ''} ago"
    return datetime.fromtimestamp(timestamp).strftime("%b %d, %Y").replace(" 0", " ")
