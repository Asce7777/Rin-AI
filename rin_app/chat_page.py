"""The Chat page: type to Rin and read her replies. Same brain, memory and tools as voice."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocumentFragment
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QTextBrowser, QVBoxLayout, QWidget

from .ui import button, label, panel, set_tone

SUGGESTIONS = (
    ("Brief me", "Brief me on my day."),
    ("How's the PC?", "How is this computer doing right now?"),
    ("Weather", "What's the weather looking like?"),
    ("Job applications", "Where do my job applications stand?"),
)
SPEAKERS = {
    "you": ("YOU", "#a3b1bb"),
    "rin": ("RIN", "#8ee1c3"),
    "notice": ("RIN · HEADS UP", "#e5bf82"),
    "error": ("RIN · PROBLEM", "#f0a7ac"),
}
STATUS_TONES = {"ready": "mint", "thinking": "gold", "starting": "gold", "stopping": "gold", "error": "error"}
MAX_TRANSCRIPT = 400


class MessageInput(QPlainTextEdit):
    """Enter sends; Shift+Enter starts a new line."""
    submitted = Signal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class ChatPage(QWidget):
    def __init__(self, chat):
        super().__init__()
        self.chat = chat
        self.transcript: list[dict] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(13)

        frame, body = panel()
        body.setSpacing(11)
        self.view = QTextBrowser()
        self.view.setObjectName("ChatView")
        self.view.setOpenExternalLinks(True)
        self.view.setAccessibleName("Conversation with Rin")
        # One short line: Qt does not wrap placeholder text.
        self.view.setPlaceholderText("Type to Rin below. Her replies appear here; her microphone stays off.")
        body.addWidget(self.view, 1)

        chips = QHBoxLayout()
        chips.setSpacing(8)
        chips.addWidget(label("TRY", "Small"))
        for caption, text in SUGGESTIONS:
            chips.addWidget(button(caption, lambda _checked=False, text=text: self.send(text), "FilterButton"))
        chips.addStretch()
        body.addLayout(chips)

        row = QHBoxLayout()
        row.setSpacing(11)
        self.input = MessageInput()
        self.input.setObjectName("ChatInput")
        self.input.setPlaceholderText("Message Rin…  (Enter to send, Shift+Enter for a new line)")
        self.input.setAccessibleName("Message to Rin")
        self.input.setFixedHeight(74)
        self.input.setTabChangesFocus(True)
        self.input.submitted.connect(self.send_typed)
        row.addWidget(self.input, 1)
        self.send_button = button("Send", self.send_typed, "PrimaryButton")
        row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        body.addLayout(row)
        layout.addWidget(frame, 1)

        footer = QHBoxLayout()
        self.status = label("", "StatusPill")
        footer.addWidget(self.status)
        self.detail = label("", "Muted", True)
        footer.addWidget(self.detail, 1)
        self.end_button = button("End chat", self.chat.stop, "QuietButton")
        self.end_button.setToolTip("Close Rin's chat and free her model from the graphics card. "
                                   "The conversation above stays on screen.")
        footer.addWidget(self.end_button)
        footer.addWidget(button("Clear view", self.clear, "QuietButton"))
        layout.addLayout(footer)

        chat.message.connect(self.add_message)
        chat.changed.connect(self.render)
        self.render(chat.snapshot())

    # ---- sending ----------------------------------------------------------------------

    def send_typed(self):
        if self.send(self.input.toPlainText()):
            self.input.clear()

    def send(self, text: str) -> bool:
        text = (text or "").strip()
        if not text or not self.chat.send(text):
            return False
        self.add_message({"role": "you", "text": text})
        return True

    # ---- transcript -------------------------------------------------------------------

    def add_message(self, message: dict):
        role = message.get("role") if message.get("role") in SPEAKERS else "rin"
        text = str(message.get("text") or "").strip()
        if not text:
            return
        self.transcript.append({"role": role, "text": text})
        if len(self.transcript) > MAX_TRANSCRIPT:
            self.transcript = self.transcript[-MAX_TRANSCRIPT:]
            self._redraw()
        else:
            self._append(role, text)
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _append(self, role: str, text: str):
        name, colour = SPEAKERS[role]
        cursor = self.view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        heading_block = QTextBlockFormat()
        heading_block.setTopMargin(0 if self.view.document().isEmpty() else 16)
        heading = QTextCharFormat()
        heading.setForeground(QColor(colour))
        heading.setFontWeight(QFont.Weight.Bold)
        heading.setFontPointSize(8)
        heading.setFontLetterSpacing(108)
        if self.view.document().isEmpty():
            cursor.setBlockFormat(heading_block)
        else:
            cursor.insertBlock(heading_block)
        cursor.setCharFormat(heading)
        cursor.insertText(name)
        body = QTextCharFormat()
        body.setForeground(QColor("#e8f0f4" if role != "you" else "#c9d6de"))
        body_block = QTextBlockFormat()
        body_block.setTopMargin(3)
        cursor.insertBlock(body_block, body)
        if role == "you":
            cursor.insertText(text, body)   # typed text is shown exactly, never interpreted
        else:
            cursor.insertFragment(QTextDocumentFragment.fromMarkdown(text))
        self.view.setTextCursor(cursor)

    def _redraw(self):
        self.view.clear()
        for item in self.transcript:
            self._append(item["role"], item["text"])

    def clear(self):
        """Clear what is shown. Rin's memory of the conversation is unchanged."""
        self.transcript = []
        self.view.clear()

    # ---- status -----------------------------------------------------------------------

    def render(self, state: dict):
        status = str(state.get("status") or "off")
        words = {"off": "Asleep", "starting": "Waking up", "ready": "Here", "thinking": "Thinking",
                 "stopping": "Closing", "error": "Needs attention"}
        self.status.setText(words.get(status, status.capitalize()))
        set_tone(self.status, STATUS_TONES.get(status, "neutral"))
        waiting = int(state.get("waiting") or 0)
        detail = str(state.get("detail") or "")
        if status in {"starting", "thinking"} and waiting > 1:
            detail += f"  {waiting} messages waiting."
        self.detail.setText(detail)
        self.send_button.setEnabled(status != "stopping")
        self.end_button.setEnabled(bool(state.get("running")) and status != "stopping")
