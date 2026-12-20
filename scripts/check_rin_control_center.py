"""Exercise the real Qt Control Center and owned 3D workshop lifecycle.

Runs an inert assistant probe: no microphone, inference, memory, personal .env
or existing avatar host. The two Qt windows remain hidden with native Windows
fonts/rendering. Captures only the Control Center widget, never the desktop.

  .venv\\Scripts\\python.exe scripts/check_rin_control_center.py
  ... --output .test_runs/control-center-lifecycle --timeout 60
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".test_runs/control-center-lifecycle")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)
    if not 5 <= args.timeout <= 180:
        parser.error("--timeout must be between 5 and 180 seconds")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication
    import psutil
    from rin_app.controller import Controller
    from rin_app.processes import ManagedProcess
    from rin_app.window import ControlCenter
    from runtime.lifecycle import ProcessLifetime

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    workers, tracked, lines, errors = [], {}, [], []
    state = {"stage": "starting", "started": time.monotonic(), "workshop_ready": False,
             "shutdown_signal": False, "close_started": None, "ready_at": None, "exit": 1, "done": False}
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "ok": False,
              "scope": "inert assistant probe plus real hidden 3D workshop; no microphone or inference"}

    def remember(pid, role):
        if pid not in tracked:
            tracked[pid] = (role, ProcessLifetime(pid))

    def factory(mode, **kwargs):
        extra_args = ("--hidden",) if mode == "workshop" else ("--descendant-pid-file", str(output / "probe-descendant.pid"))
        worker = ManagedProcess(mode, **kwargs, extra_args=extra_args)
        workers.append(worker)
        remember(worker.pid, mode)
        return worker

    controller = Controller(root=ROOT, data_dir=output / "preferences", process_factory=factory,
                            assistant_mode="lifecycle-probe")
    window = ControlCenter(controller, root=ROOT)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.show()

    def on_line(line):
        lines.append(line)
        if "[CONTROL] workshop_ready" in line:
            state["workshop_ready"] = True

    def on_shutdown():
        state["shutdown_signal"] = True

    controller.log_line.connect(on_line)
    controller.error.connect(errors.append)
    controller.shutdown_complete.connect(on_shutdown)

    def descendants():
        for worker in workers:
            if worker.poll() is not None:
                continue
            try:
                children = psutil.Process(worker.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                continue
            for child in children:
                try:
                    kind = "QtWebEngine helper" if "qtwebengine" in child.name().lower() else f"{worker.mode} descendant"
                    remember(child.pid, kind)
                except (psutil.NoSuchProcess, ProcessLookupError):
                    continue

    def finish(error=None):
        if state["done"]:
            return
        state["done"] = True
        timer.stop()
        if error:
            errors.append(str(error))
        controller.emergency_close()  # Only this check's owned worker handles.
        deadline = time.monotonic() + 3
        while any(not handle.exited() for _, handle in tracked.values()) and time.monotonic() < deadline:
            time.sleep(.02)
        process_results = [{"pid": pid, "role": role, "exited": handle.exited()} for pid, (role, handle) in tracked.items()]
        if any(not item["exited"] for item in process_results):
            errors.append("An owned process did not exit within the bounded cleanup period")
        report.update(workshop_ready=state["workshop_ready"], controller_shutdown_signal=state["shutdown_signal"],
                      window_closed=not window.isVisible(), processes=process_results, errors=errors,
                      elapsed_seconds=round(time.monotonic() - state["started"], 3))
        report["ok"] = not errors and report["workshop_ready"] and report["controller_shutdown_signal"] and report["window_closed"]
        report["capture"] = str(output / "control-center.png")
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (output / "activity.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for _, handle in tracked.values():
            handle.close()
        state["exit"] = 0 if report["ok"] else 1
        print(json.dumps(report, indent=2), flush=True)
        app.quit()

    def tick():
        try:
            if time.monotonic() - state["started"] > args.timeout:
                finish("Timed out waiting for real Qt renderer readiness or owned-process shutdown")
                return
            if errors:
                finish()
                return
            if state["stage"] == "starting":
                descendants()
                if controller.snapshot()["status"] == "running" and state["workshop_ready"]:
                    state["ready_at"] = state["ready_at"] or time.monotonic()
                    if time.monotonic() - state["ready_at"] < .25:
                        return
                    if not any(role == "QtWebEngine helper" for role, _ in tracked.values()):
                        finish("Workshop reported ready without an observed owned Qt renderer process")
                        return
                    if not window.grab().save(str(output / "control-center.png")):
                        finish("Control Center capture could not be saved")
                        return
                    state["stage"] = "closing"
                    state["close_started"] = time.monotonic()
                    window.close()  # Exercise the real closeEvent -> Controller.shutdown chain.
            elif state["shutdown_signal"] and not window.isVisible():
                if all(handle.exited() for _, handle in tracked.values()):
                    report["shutdown_ms"] = round((time.monotonic() - state["close_started"]) * 1000, 1)
                    finish()
        except Exception as exc:
            finish(f"{type(exc).__name__}: {exc}")

    timer = QTimer()
    timer.setInterval(50)
    timer.timeout.connect(tick)
    try:
        if not controller.start() or not controller.open_workshop():
            finish("Controller refused the isolated lifecycle check")
        else:
            timer.start()
            app.exec()
    finally:
        controller.emergency_close()
        controller.timer.stop()
        for _, handle in tracked.values():
            handle.close()
    return state["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
