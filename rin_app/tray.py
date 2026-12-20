"""Explicit, optional background mode for the unified desktop window."""
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


class TrayController(QObject):
    def __init__(self, app, window, controller):
        super().__init__(window)
        self.app, self.window, self.controller = app, window, controller
        self.icon = QSystemTrayIcon(window.windowIcon(), self)
        self.icon.setToolTip("Rin · Open your dashboard")
        self.menu = QMenu(window)
        self.open_action = self.menu.addAction("Open Rin")
        self.open_action.triggered.connect(self.open_window)
        self.background_action = QAction("Keep running when window closes", self.menu)
        self.background_action.setCheckable(True)
        self.menu.addAction(self.background_action)
        self.menu.addSeparator()
        self.stop_action = self.menu.addAction("Stop all managed services")
        self.stop_action.triggered.connect(controller.stop_all)
        self.quit_action = self.menu.addAction("Quit Rin")
        self.quit_action.triggered.connect(self.quit)
        self.icon.setContextMenu(self.menu)
        self.icon.activated.connect(self._activated)
        self.window.installEventFilter(self)
        chat = getattr(controller, "chat", None)
        if chat is not None:
            chat.message.connect(self._chat_message)
        self.icon.show()

    def _chat_message(self, message):
        """A reminder or alert that arrived in typed chat is also shown from the tray, so it is
        seen when the Chat page is not in front (or the window is hidden)."""
        text = str(message.get("text") or "").strip()
        in_front = getattr(self.window, "chat_in_front", None)
        if message.get("role") != "notice" or not text or (in_front is not None and in_front()):
            return
        self.icon.showMessage("Rin", text, self.icon.icon(), 10000)

    def open_window(self):
        self.window.showNormal()
        self.window.raise_()
        self.window.activateWindow()

    def _activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.open_window()

    def eventFilter(self, watched, event):
        if (watched is self.window and event.type() == QEvent.Type.Close
                and self.background_action.isChecked()
                and not getattr(self.controller, "_closing", False)):
            event.ignore()
            self.window.hide()
            return True
        return False

    def quit(self):
        self.background_action.setChecked(False)
        # Normal close owns the cooperative worker shutdown protocol.
        # Qt only emits lastWindowClosed for a visible top-level window.
        # Restore it first so quitting from a hidden tray session exits the
        # application after ControlCenter finishes its asynchronous cleanup.
        self.window.showNormal()
        self.window.close()

    def hide(self):
        self.icon.hide()


def install_tray(app, window, controller):
    if not QSystemTrayIcon.isSystemTrayAvailable():
        return None
    return TrayController(app, window, controller)
