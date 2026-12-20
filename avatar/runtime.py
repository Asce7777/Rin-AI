"""Lazy facade for CLI speech. No connections or threads at import time."""
import subprocess
import os
from pathlib import Path
import socket
import threading
import time

from avatar.settings import Settings, ROOT
from avatar.transport import AvatarClient

_client = None
_stop = None
_thread = None
_host_process = None
_owned_host_pid = None
_lifecycle_lock = threading.RLock()


def current():
    return _client


def _pause_marker(directory):
    try:
        stat = (directory / "paused").stat()
        return stat.st_mtime_ns, stat.st_ino, stat.st_size
    except FileNotFoundError:
        return None


def _host_port_available(port):
    """Do not spawn a second host while the old UDP endpoint is still bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _host_has_owner_protocol(status):
    return type(status.get("host_pid")) is int and status["host_pid"] > 0 and "owner_pid" in status


def _host_migration_reason(settings, status):
    if not _host_has_owner_protocol(status):
        return "Updating the desktop host for managed shutdown"
    if settings.renderer == "native3d" and status.get("renderer") == "native3d" and status.get("model_asset"):
        from avatar.model import current_model
        _, expected = current_model()
        # The viewer reports a URL relative to assets/rin/web. Compare its
        # resolved asset, not the display name or the host's unverified PID.
        reported = (ROOT / "assets/rin/web" / status["model_asset"]).resolve()
        if reported != Path(expected).resolve():
            return "Updating the desktop avatar to the selected model"
    return None


def start():
    global _client, _stop, _thread, _host_process, _owned_host_pid
    settings = Settings.from_env()
    if not settings.enabled:
        return None
    with _lifecycle_lock:
        if _client is not None:
            return _client
        _client = AvatarClient(settings)
        _stop = threading.Event()
        client, stop = _client, _stop
    session_started_at = time.time()
    adopt_existing = os.getenv("RIN_AVATAR_ADOPT_EXISTING", "0").lower() in {"1", "true", "yes"}

    def connect():
        global _owned_host_pid
        last_check = float("-inf")
        last_launch = float("-inf")
        last_notice = None
        ready = False
        replacing_host = None
        ignored_pause = None

        def notice(message):
            nonlocal last_notice
            if message != last_notice:
                print(f"[AVATAR] {message}", flush=True)
                last_notice = message

        def adopt(status):
            global _owned_host_pid
            # Serialize adoption with close(): shutdown must see ownership
            # acquired by an in-flight authenticated request.
            with _lifecycle_lock:
                if stop.is_set():
                    return False
                if status.get("owner_pid") != os.getpid():
                    adopted = client.request("adopt_owner", pid=os.getpid())
                    if (not isinstance(adopted, dict) or adopted.get("host_pid") != status.get("host_pid")
                            or adopted.get("owner_pid") != os.getpid()):
                        raise RuntimeError("Avatar ownership changed during adoption")
                _owned_host_pid = status["host_pid"]
                return True

        def launch():
            global _host_process, _owned_host_pid
            with _lifecycle_lock:
                if (stop.is_set() or (_host_process is not None and _host_process.poll() is None)
                        or not _host_port_available(settings.port)):
                    return False
                from runtime.python_process import interpreter_launch
                python, child_env = interpreter_launch(os.environ, windowless=True)
                settings.directory.mkdir(parents=True, exist_ok=True)
                with (settings.directory / "host.log").open("a", encoding="utf-8") as log:
                    from runtime.lifecycle import inherited_process_owner
                    with inherited_process_owner() as (owner_env, spawn_options):
                        _host_process = subprocess.Popen(
                            [python, "-m", "avatar", "run"], cwd=ROOT, stdout=log, stderr=log,
                            env={**child_env, "PYTHONIOENCODING": "utf-8", "RIN_AVATAR_PARENT_PID": str(os.getpid()), **owner_env},
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **spawn_options)
                    _owned_host_pid = _host_process.pid
                return True
        while not stop.is_set():
            now = time.monotonic()
            # A replacement writes a new authentication key. Refresh while
            # connecting so startup does not wait for the steady-state timer.
            if not ready or now - client.last_load > 5:
                client.refresh_key()
            if now - last_check >= (10 if ready else 0.5):
                last_check = now
                try:
                    status = client.request()
                    if not isinstance(status, dict):
                        raise ValueError("Invalid avatar status")
                except Exception:
                    ready = False
                    paused = _pause_marker(settings.directory)
                    if paused and paused[0] / 1_000_000_000 >= session_started_at and paused != ignored_pause:
                        return
                    if now - last_launch >= 30:
                        try:
                            if launch():
                                last_launch = now
                                replacing_host = None
                        except Exception as exc:
                            notice(f"host launch failed: {exc}")
                            last_launch = now
                else:
                    if stop.is_set():
                        break
                    identity = (status.get("host_pid"), client.key)
                    if replacing_host is not None and identity != replacing_host:
                        replacing_host = None
                    if replacing_host is None:
                        try:
                            migration = _host_migration_reason(settings, status) if adopt_existing else None
                            if migration:
                                ready = False
                                with _lifecycle_lock:
                                    if stop.is_set():
                                        break
                                    owner_args = {}
                                    if _host_has_owner_protocol(status):
                                        if not adopt(status):
                                            break
                                        owner_args["owner_pid"] = os.getpid()
                                    notice(migration)
                                    before_pause = _pause_marker(settings.directory)
                                    try:
                                        # Legacy hosts accept this authenticated command even
                                        # though they cannot adopt an owner. Never kill by PID.
                                        client.request("stop", **owner_args)
                                    finally:
                                        after_pause = _pause_marker(settings.directory)
                                        if after_pause != before_pause:
                                            ignored_pause = after_pause
                                    replacing_host = identity
                            else:
                                if adopt_existing and not adopt(status):
                                    break
                                desktop = status.get("desktop", {})
                                ready = bool(status.get("connected") and (desktop.get("receiving") or not settings.overlay))
                                if status.get("connected"):
                                    notice(f"{status.get('model', 'Model')} · desktop ready" if desktop.get("receiving") else desktop.get("error", "Model connected"))
                                else:
                                    notice(status.get("error") or "Waiting for avatar renderer")
                        except Exception as exc:
                            # A reachable host which rejects adoption must not cause
                            # a duplicate process to be launched on its occupied port.
                            ready = False
                            notice(f"host setup failed: {exc}")
            client.set_phase(client.phase)
            stop.wait(0.5)

    with _lifecycle_lock:
        if not stop.is_set():
            _thread = threading.Thread(target=connect, name="avatar-client", daemon=True)
            _thread.start()
    return client


def close():
    global _client, _stop, _thread, _host_process, _owned_host_pid
    with _lifecycle_lock:
        if _stop:
            _stop.set()
        thread = _thread
    if thread and thread is not threading.current_thread():
        thread.join(timeout=3)
    with _lifecycle_lock:
        client, _client = _client, None
        process, _host_process = _host_process, None
        owned_pid, _owned_host_pid = _owned_host_pid, None
        _thread = None
        _stop = None
    handed_off = False
    if client:
        if owned_pid is not None:
            try:
                client.refresh_key()
                status = client.request()
                if status.get("host_pid") == owned_pid:
                    handed_off = status.get("owner_pid") != os.getpid()
                    if not handed_off:
                        client.request("stop", owner_pid=os.getpid())
            except Exception:
                pass
        client.close()
    if process is not None and not handed_off:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            # This exact Popen child was created here; never terminate by name
            # or by an unverified PID belonging to an independently started host.
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)


def audio(frames):
    client = _client
    if client:
        client.audio(frames)


def cancel_audio():
    client = _client
    if client:
        client.cancel_audio()


def react_to_reply(text, *, mood_energy=.5, mood_valence=0):
    """Classify only Rin's outgoing words; never forward them to the renderer."""
    client = _client
    if client is None:
        return
    import re
    text = str(text).lower()[:600]
    expression, gesture = "neutral", None
    if re.search(r"\b(sorry|that sounds (?:hard|rough|difficult)|i understand how|take your time)\b", text):
        expression = "concerned"
    elif re.search(r"\b(haha|hehe|that's funny|here's a joke|here goes.*joke)\b", text):
        expression = "amused"
    elif re.search(r"\b(i wonder|interesting question|let me think)\b", text):
        expression = "curious"
    elif re.search(r"\b(you did it|we did it|nicely done|great work|proud of)\b", text):
        expression = "proud"
    elif re.search(r"\b(happy to help|glad you're here|thank you|thanks for)\b", text):
        expression = "affectionate"
    elif mood_valence > .45 and mood_energy > .7:
        expression = "excited"
    elif mood_energy < .23:
        expression = "sleepy"
    if re.match(r"^(?:done|saved|got it|all set|sure)[,.!— ]", text):
        gesture = "nod"
    client.send("reaction", {"expression": expression, "gesture": gesture})


def notice_scene(analysis, app=""):
    """Reuse an existing vision result. No screenshot, extra model call or text IPC."""
    client = _client
    if client is None:
        return
    import re
    text = str(analysis).lower()[:3000]
    expression = "curious"
    if re.search(r"\b(error|exception|crash|failed|traceback)\b", text):
        expression = "concerned"
    elif re.search(r"\b(cute|adorable|kitten|puppy|funny|comedy)\b", text):
        expression = "amused"
    elif re.search(r"\b(nebula|galaxy|astronomy|telescope|aurora)\b", text):
        expression = "excited"
    client.send("scene", {"expression": expression})
