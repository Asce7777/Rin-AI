"""Gated subprocess entry points used by the control center."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("assistant", "chat", "tasks", "workshop", "body", "audio-check", "calibrate", "lifecycle-probe"))
    parser.add_argument("--descendant-pid-file", type=Path)
    parser.add_argument("--hidden", action="store_true", help="Render the workshop without a visible desktop window")
    args = parser.parse_args()
    if sys.stdin.readline().strip() != "START":
        return 2
    if args.mode == "assistant":
        sys.argv = [str(ROOT / "main.py")]
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    elif args.mode == "chat":
        # Typed conversation: the rest of stdin is one JSON message per line. The app
        # sends ASCII-only JSON, so the pipe's text encoding does not matter.
        os.environ.update(RIN_SCREEN_AWARENESS_ENABLED="0", RIN_SCREEN_GAME_MODE="0")
        from runtime.chat_session import main as chat_main
        return chat_main(sys.stdin)
    elif args.mode == "tasks":
        # Enforce this at the import boundary as well as in the UI launcher:
        # config snapshots the environment when the Discord runtime is loaded.
        os.environ.update(RIN_SCREEN_AWARENESS_ENABLED="0", RIN_SCREEN_AWARENESS_IN_DISCORD="0",
                          RIN_SCREEN_GAME_MODE="0")
        print("[CONTROL] Automatic desktop screen capture disabled for task worker.", flush=True)
        from autonomy.__main__ import initialize, main as automation_main
        if not (ROOT / ".rin" / "automation.json").exists():
            try:
                initialize(ROOT)
            except FileExistsError:
                pass
        return automation_main(["phone"])
    elif args.mode == "workshop":
        sys.argv = ["avatar", "workshop", *(["--headless"] if args.hidden else [])]
        runpy.run_module("avatar", run_name="__main__")
    elif args.mode == "body":
        # Rin's desktop body on its own: a renderer and her behaviour. No microphone, no model.
        sys.argv = ["avatar", "run"]
        runpy.run_module("avatar", run_name="__main__")
    elif args.mode in {"audio-check", "calibrate"}:
        import contextlib
        import io
        from scripts.check_rin_audio import main as check_audio
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = check_audio(["--json", *(["--calibrate"] if args.mode == "calibrate" else [])])
        import json
        result = json.loads(output.getvalue())
        if args.mode == "calibrate":
            result = {key: value for key, value in result.items() if key not in {"inputs", "outputs"}}
        print("[CONTROL_RESULT] " + json.dumps(result), flush=True)
        return code
    else:
        # Deliberately inert process-tree fixture: no models, mic, memory or services.
        if args.descendant_pid_file:
            import subprocess
            from runtime.python_process import interpreter_launch
            python, env = interpreter_launch(os.environ)
            child = subprocess.Popen([python, "-c", "import time; time.sleep(180)"], env=env,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            args.descendant_pid_file.write_text(str(child.pid), encoding="utf-8")
        print("[CONTROL] lifecycle probe ready", flush=True)
        stop_file = Path(os.environ["RIN_CONTROL_STOP_FILE"])
        while not stop_file.exists():
            time.sleep(0.05)
        print("[CONTROL] lifecycle probe stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
