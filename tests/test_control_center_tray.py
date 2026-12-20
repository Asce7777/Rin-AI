"""Background mode must be explicit and never bypass orderly shutdown."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # never a real window or tray icon

from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QWidget

from rin_app.tray import TrayController


def test_tray_close_is_opt_in_and_quit_uses_normal_window_close():
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    controller = SimpleNamespace(stop_all=Mock(), _closing=False)
    tray = TrayController(app, window, controller)
    try:
        window.show()
        event = QCloseEvent()
        assert not tray.eventFilter(window, event)
        tray.background_action.setChecked(True)
        assert tray.eventFilter(window, QCloseEvent())
        assert not window.isVisible()
        tray.open_window()
        assert window.isVisible()
        tray.stop_action.trigger()
        controller.stop_all.assert_called_once_with()
        tray.quit()
        assert not tray.background_action.isChecked()
        assert not window.isVisible()
    finally:
        tray.hide()
        window.close()


def test_closing_controller_and_other_events_are_never_hidden():
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    controller = SimpleNamespace(stop_all=Mock(), _closing=True)
    tray = TrayController(app, window, controller)
    try:
        tray.background_action.setChecked(True)
        assert not tray.eventFilter(window, QCloseEvent())
        assert not tray.eventFilter(window, QEvent(QEvent.Type.Show))
    finally:
        tray.hide()
        window.close()


def test_quitting_hidden_tray_restores_window_for_qt_last_window_lifecycle():
    app = QApplication.instance() or QApplication([])
    visibility_at_close = []

    class ClosingWindow(QWidget):
        def closeEvent(self, event):
            visibility_at_close.append(self.isVisible())
            event.accept()

    window = ClosingWindow()
    tray = TrayController(app, window, SimpleNamespace(stop_all=Mock(), _closing=False))
    try:
        tray.background_action.setChecked(True)
        window.show()
        window.close()
        assert not window.isVisible()
        assert visibility_at_close == []
        tray.quit()
        assert visibility_at_close == [True]
        assert not window.isVisible()
    finally:
        tray.hide()
        window.close()


def test_a_chat_reminder_is_shown_from_the_tray_unless_chat_is_already_in_front():
    app = QApplication.instance() or QApplication([])

    class Chat(QObject):
        message = Signal(dict)

    class Window(QWidget):
        front = False

        def chat_in_front(self):
            return self.front

    chat, window, shown = Chat(), Window(), []
    tray = TrayController(app, window, SimpleNamespace(stop_all=Mock(), _closing=False, chat=chat))
    tray.icon.showMessage = lambda title, text, *rest: shown.append((title, text))    # never a real notification
    try:
        chat.message.emit({"role": "rin", "text": "An ordinary reply."})
        chat.message.emit({"role": "notice", "text": "   "})
        assert shown == []
        chat.message.emit({"role": "notice", "text": "Hey, reminder: stretch"})
        assert shown == [("Rin", "Hey, reminder: stretch")]
        window.front = True
        chat.message.emit({"role": "notice", "text": "Hey, reminder: tea"})
        assert len(shown) == 1                                      # the Chat page is in front: it is already seen
    finally:
        tray.hide()
        window.close()
