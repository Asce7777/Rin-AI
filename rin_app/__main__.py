"""Launch Rin's native control center. No microphone opens until Start is pressed."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

from .settings import ROOT

PAGES = ("overview", "chat", "jobs", "studio", "audio", "activity")   # same order as the window's pages
# Older shortcuts asked for pages that are now part of Jobs.
PAGE_ALIASES = {"tasks": "jobs", "applications": "jobs"}


def _log_unhandled_errors(path: Path) -> None:
    """The app runs without a console, so an error in a button handler would vanish.
    Append it to a log file instead and keep the app running."""
    import time
    import traceback

    def hook(kind, value, trace):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "".join(traceback.format_exception(kind, value, trace)) + "\n")
        except OSError:
            pass
    sys.excepthook = hook


def main(argv=None):
    from PySide6.QtCore import QLockFile, QTimer, Qt
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    from PySide6.QtWidgets import QApplication, QMessageBox
    from .controller import Controller
    from .window import ControlCenter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="Capture the stopped UI and exit; no assistant/audio is started.")
    parser.add_argument("--page", choices=PAGES + tuple(PAGE_ALIASES), default="overview")
    parser.add_argument("--data-dir", type=Path, help="Separate settings directory for development checks.")
    parser.add_argument("--workshop", action="store_true", help="Open the managed workshop from the control center.")
    args = parser.parse_args(argv)
    args.page = PAGE_ALIASES.get(args.page, args.page)
    data = (args.data_dir or ROOT / ".rin").resolve()
    data.mkdir(parents=True, exist_ok=True)
    _log_unhandled_errors(data / "logs" / "app.log")
    if sys.platform == "win32":
        import ctypes
        method = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        method.argtypes, method.restype = [ctypes.c_wchar_p], ctypes.c_long
        method("Rin.ControlCenter")
    # The dashboard's live model panel uses the web engine, which needs shared GL contexts
    # to be requested before the application object exists. Nothing is loaded until asked.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Rin")
    app.setApplicationDisplayName("Rin Control Center")
    app.setOrganizationName("Rin")
    # Distinct checkouts/profiles have distinct locks and activation pipes.
    name = "rin-control-" + hashlib.sha256(str(data).casefold().encode()).hexdigest()[:20]
    lock = QLockFile(str(data / "control-center.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        socket = QLocalSocket()
        socket.connectToServer(name)
        if socket.waitForConnected(800):
            socket.write(b"workshop\n" if args.workshop else ("page:" + args.page + "\n").encode("ascii"))
            socket.flush()
            socket.waitForBytesWritten(500)
            socket.disconnectFromServer()
            return 0
        QMessageBox.information(None, "Rin is already open", "Rin Control Center is already running for this project. Open its window from the taskbar.")
        return 0
    controller = Controller(data_dir=data)
    window = ControlCenter(controller)
    app.setWindowIcon(window.windowIcon())
    if args.capture:
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    window.set_page(PAGES.index(args.page))
    # The tray is opt-in: closing the window still quits unless the user
    # deliberately enables background mode from its menu.
    tray = None
    if not args.capture:
        from .tray import install_tray
        tray = install_tray(app, window, controller)
    server = QLocalServer(app)
    QLocalServer.removeServer(name)
    server.listen(name)
    sockets = set()
    def accept():
        while server.hasPendingConnections():
            connection = server.nextPendingConnection()
            sockets.add(connection)
            buffer = bytearray()
            def read(connection=connection, buffer=buffer):
                buffer.extend(bytes(connection.readAll())[:64])
                if b"\n" not in buffer and len(buffer) < 64:
                    return
                message = bytes(buffer).split(b"\n", 1)[0]
                window.showNormal()
                window.raise_()
                window.activateWindow()
                if message == b"workshop":
                    controller.open_workshop()
                elif message in {("page:" + page).encode("ascii") for page in PAGES}:
                    window.set_page(PAGES.index(message.decode("ascii").split(":", 1)[1]))
                connection.disconnectFromServer()
            connection.readyRead.connect(read)
            connection.disconnected.connect(lambda connection=connection: (sockets.discard(connection), connection.deleteLater()))
            if connection.bytesAvailable():
                read()
    server.newConnection.connect(accept)
    app.aboutToQuit.connect(controller.emergency_close)
    # A screenshot of the window (--capture) must not switch a camera on in the room.
    QTimer.singleShot(0, lambda: controller.initialize(camera=not args.capture))
    if args.workshop and not args.capture:
        QTimer.singleShot(100, controller.open_workshop)
    if args.capture:
        def capture():
            args.capture.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(args.capture)):
                print("Could not save control-center capture", file=sys.stderr)
            window.close()
        QTimer.singleShot(1500, capture)
    try:
        return app.exec()
    finally:
        controller.emergency_close()
        if tray is not None:
            tray.hide()
        server.close()
        lock.unlock()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        import os
        folder = ROOT / ".rin"
        folder.mkdir(exist_ok=True)
        log = folder / "app-error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        message = f"Rin Control Center could not open.\n\nDetails: {log}\n\nUse this project's Python environment and requirements-avatar.txt."
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "Rin could not start", 0x10)
        else:
            print(message, file=sys.stderr)
        raise SystemExit(1)
