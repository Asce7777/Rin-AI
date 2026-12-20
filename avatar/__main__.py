"""python -m avatar: setup, diagnostics, desktop host and safe controls."""
import argparse
import json
import os
import signal
import threading
import time

from avatar.settings import ROOT, Settings


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Rin's local VTube Studio companion")
    parser.add_argument("command", choices=("authorize", "doctor", "run", "workshop", "status", "stop", "move", "show", "hide", "resize", "roam", "expression", "gesture", "hotkey", "model_expression", "animate", "perch", "surfaces", "interaction", "activity", "liveliness"))
    parser.add_argument("value", nargs="?")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--monitor", type=int, default=0)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--capture")
    parser.add_argument("--view",choices=("body","face"),default="body",help="Workshop inspection framing")
    parser.add_argument("--angle",type=float,default=0,help="Workshop model rotation in degrees")
    parser.add_argument("--mood",default="neutral",help="Workshop preview expression")
    parser.add_argument("--at",type=float,default=1.2,help="Workshop capture animation time in seconds")
    parser.add_argument("--quit-after", type=float, default=0)
    args = parser.parse_args()
    if settings.renderer not in {"vts", "native3d"}:
        parser.error("RIN_AVATAR_RENDERER must be vts or native3d")
    if args.command == "workshop":
        from avatar.renderer3d import workshop
        return workshop(export=args.export,capture_path=args.capture,preview_action=args.value or "idle",preview_view=args.view,preview_angle=args.angle,preview_mood=args.mood,preview_time=args.at,quit_after=args.quit_after,offscreen=args.headless)
    if args.command in {"authorize", "doctor"}:
        from avatar.vts import VTSClient, TokenStore
        client = VTSClient(settings.url)
        try:
            api = client.connect()
            authenticated = client.authenticate(TokenStore(settings.directory / "token.bin"), allow_prompt=args.command == "authorize")
            report = {"api": client.request("APIStateRequest"), "authenticated": authenticated}
            if authenticated:
                for name in ("CurrentModelRequest", "InputParameterListRequest", "Live2DParameterListRequest", "ExpressionStateRequest", "HotkeysInCurrentModelRequest"):
                    report[name] = client.request(name)
            print(json.dumps(report, indent=2))
        finally:
            client.close()
        return 0 if authenticated else 1
    if args.command == "run":
        from avatar.service import AvatarService
        from avatar.presentation import Presentation
        from avatar.transport import HostTransport
        from avatar.transport import request_shutdown
        if settings.renderer == "native3d":
            from avatar.native import NativeService
            service = NativeService(settings)
        else:
            service = AvatarService(settings)
        presentation = Presentation(settings.height)
        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: request_shutdown(settings, stop))
        try:
            transport = HostTransport(settings, service, presentation, stop)
        except OSError as exc:
            print(f"[AVATAR] Host cannot bind port {settings.port} (another host may already be running): {exc}")
            return 1
        try:
            parent = os.environ.get("RIN_AVATAR_PARENT_PID", "").strip()
            if parent:
                inherited = os.environ.pop("RIN_AVATAR_PARENT_HANDLE", "").strip()
                transport.adopt_owner(int(parent), inherited_handle=int(inherited) if inherited else None)
            service.start()
            transport.start()
            if settings.overlay and not args.headless:
                try:
                    if settings.renderer == "native3d":
                        from avatar.renderer3d import run_native as run_overlay
                    else:
                        from avatar.overlay import run_overlay
                except ImportError as exc:
                    presentation.report(error=f"Desktop overlay dependencies missing: {exc}")
                    print("[AVATAR] Install requirements-avatar.txt for the desktop overlay.", flush=True)
                else:
                    return run_overlay(settings, presentation, service, stop)
            while not stop.wait(0.2):
                pass
        finally:
            stop.set()
            transport.close()
            service.stop()
        return 0
    from avatar.transport import AvatarClient
    client = AvatarClient(settings)
    try:
        kwargs = {}
        if args.command == "move":
            kwargs = {"position": args.value or "bottom-right", "monitor": args.monitor}
        elif args.command in {"expression", "gesture", "hotkey", "model_expression", "animate", "activity", "liveliness"}:
            kwargs = {"name": args.value}
        elif args.command == "perch":
            kwargs = {"pose": args.value or "sit"}
        elif args.command == "resize":
            kwargs = {"height": int(args.value or "440")}
        elif args.command in {"roam", "interaction"}:
            kwargs = {"enabled": args.value != "off"}
        print(json.dumps(client.request(args.command, **kwargs), indent=2))
    finally:
        client.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
