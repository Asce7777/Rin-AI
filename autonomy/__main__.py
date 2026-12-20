"""Local setup, diagnostics and worker for Rin's named computer workflows.

Job applications (search, apply, status, sign-in) live in their own command:
python -m autonomy.eightfold --help
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading


ROOT = Path(__file__).resolve().parents[1]


def initialize(root: Path) -> Path:
    """Create a useful configuration once; never replace local authorizations."""
    root = root.resolve()
    directory = root / ".rin"
    directory.mkdir(exist_ok=True)
    if directory.resolve() != root / ".rin":
        raise ValueError("Rin's control directory must remain in this checkout.")
    target = directory / "automation.json"
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise ValueError("Create this project's .venv before initializing workflows.")
    runner = root / "scripts" / "run_tests.py"
    if not runner.is_file():
        raise ValueError("This checkout is missing scripts/run_tests.py.")
    config = {
        "version": 1,
        "recipes": {
            "rin-tests": {
                "description": "Run Rin's complete isolated offline regression suite.",
                "argv": [str(python), str(runner), "tests", "-q", "--tb=short"],
                "cwd": str(root),
                "timeout_seconds": 1800,
            },
            "rin-automation-tests": {
                "description": "Check the background worker, phone commands and task permissions.",
                "argv": [str(python), str(runner),
                         "tests/test_autonomy_engine.py", "tests/test_automation_tools.py",
                         "tests/test_discord_work.py", "tests/test_automation_cli.py",
                         "tests/test_automation_permissions.py", "tests/test_job_profile.py",
                         "tests/test_transport_context.py", "tests/test_phone_runtime.py",
                         "tests/test_autonomy_agent_budget.py", "tests/test_jobs_tools.py",
                         "tests/test_discord_jobs.py",
                         "-q", "--tb=short"],
                "cwd": str(root),
                "timeout_seconds": 180,
            },
        },
    }
    # Exclusive create also rejects a dangling symlink or competing initializer.
    with target.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    return target


def load_environment(root: Path) -> None:
    from dotenv import load_dotenv
    load_dotenv(root / ".env", override=False)


def doctor(root: Path) -> dict:
    """Report setup and live worker-lock evidence; never display credentials."""
    from autonomy.engine import JobService
    load_environment(root)
    configured = (root / ".rin" / "automation.json").is_file()
    recipes = []
    config_valid = False
    if configured:
        try:
            recipes = JobService(root).recipes()
            config_valid = bool(recipes)
        except (OSError, ValueError, RuntimeError):
            pass
    admins = os.environ.get("RIN_DISCORD_ADMIN_USER_IDS", "")
    token = bool(os.environ.get("RIN_DISCORD_BOT_TOKEN", "").strip())
    tools_enabled = os.environ.get("RIN_TOOLS_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
    admin_configured = bool(admins.strip()) and all(
        part.strip().isdigit() for part in admins.split(",")
    )
    from autonomy.runtime_status import runtime_status
    return {
        "workflow_configuration_present": configured,
        "workflow_configuration_valid": config_valid,
        "workflows": [recipe["name"] for recipe in recipes],
        "discord_token_configured": token,
        "discord_admin_ids_configured": admin_configured,
        "tools_enabled": tools_enabled,
        "channel_allowlist_configured": bool(os.environ.get("RIN_DISCORD_ALLOWED_CHANNELS", "").strip()),
        "phone_configuration_ready": config_valid and token and admin_configured and tools_enabled,
        "connection_tested": False,
        "runtime": runtime_status(root),
        "application_profile_present": (root / ".rin" / "job-profile.json").is_file(),
        "application_settings_present": (root / ".rin" / "application-settings.json").is_file(),
        "note": "Configuration readiness is separate from the observed worker lock. Discord connectivity is unverified. "
                "Start Rin Tasks.cmd runs the worker and Discord connection. "
                "Job applications: python -m autonomy.eightfold status.",
    }


def _loop(service, stopped: threading.Event) -> None:
    delay = 0.3
    while not stopped.is_set():
        if service.run_once():
            delay = 0.3
        else:
            stopped.wait(delay)
            delay = min(2.0, delay * 1.5)


def worker(service, *, once: bool = False) -> int:
    stopped = threading.Event()

    def stop(_number=None, _frame=None):
        stopped.set()
        service.stop()

    previous = {}
    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            previous[sig] = signal.signal(sig, stop)
    try:
        with service.worker():
            print("Rin task worker ready. Press Ctrl+C to stop.", flush=True)
            if once:
                service.run_once()
            else:
                _loop(service, stopped)
    finally:
        stop()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


def phone(root: Path, service) -> int:
    """Run the existing Discord bot and one owned worker until the bot exits."""
    readiness = doctor(root)
    if not readiness["phone_configuration_ready"]:
        print(json.dumps(readiness, indent=2))
        print("Phone setup is incomplete. See docs/rin-autonomy.md.", file=sys.stderr)
        return 2
    # Enable this capability for this launch only, before config.py is imported.
    os.environ["RIN_AUTOMATION_ENABLED"] = "1"
    from autonomy.phone_runtime import run_phone
    print("Rin phone tasks starting. In a private DM, use !work recipes or !jobs status. "
          "Keep this window open; Ctrl+C stops this session.", flush=True)
    try:
        return run_phone(root, service)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # Network exceptions may include request details; show only the type.
        print(f"Phone session stopped ({type(exc).__name__}). Check the bot's "
              "configuration and connection, then restart. Queued tasks remain saved.",
              file=sys.stderr, flush=True)
        return 2


def _single_discord_admin(purpose: str) -> str:
    admins = {v.strip() for v in os.environ.get("RIN_DISCORD_ADMIN_USER_IDS", "").split(",") if v.strip()}
    if len(admins) != 1 or not all(v.isascii() and v.isdecimal() for v in admins):
        raise ValueError(f"{purpose} requires exactly one configured Discord admin account.")
    return "discord:" + next(iter(admins))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m autonomy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("init", "Create the starter workflow configuration once."),
                       ("doctor", "Report setup and worker status; never shows credentials."),
                       ("recipes", "List the configured workflows."),
                       ("jobs", "List your recent workflow jobs."),
                       ("phone", "Run the Discord connection and the workflow worker together.")):
        commands.add_parser(name, help=text)
    settings = commands.add_parser("application-settings",
                                   help="Save your application answers and contact details from local JSON.")
    settings.add_argument("path", help="Local JSON object with answers and optional preferences. No passwords or MFA codes.")
    work = commands.add_parser("worker", help="Run the workflow worker alone.")
    work.add_argument("--once", action="store_true", help="Process at most one queued task, then exit.")
    start = commands.add_parser("run", help="Queue a configured workflow by name.")
    start.add_argument("recipe")
    resume = commands.add_parser("import-resume", help="Import an explicitly selected local PDF as your resume.")
    resume.add_argument("path")
    resume.add_argument("--include-discord-admin", action="store_true",
                        help="Also allow the single configured Discord admin to read this local profile in private DMs.")
    resume.add_argument("--preferred-location", default="Southern California")
    resume.add_argument("--relocation", choices=("yes", "no"), default="yes")
    for name, text in (("status", "Show one workflow job."), ("cancel", "Cancel one workflow job.")):
        command = commands.add_parser(name, help=text)
        command.add_argument("job_id")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            try:
                target = initialize(ROOT)
                print(f"Created {target}. No credentials or existing settings changed.")
            except FileExistsError:
                print("Existing workflow configuration preserved. Use doctor to check it.")
            return 0
        if args.command == "doctor":
            result = doctor(ROOT)
            print(json.dumps(result, indent=2))
            return 0 if result["phone_configuration_ready"] else 2
        load_environment(ROOT)
        owner = "local:" + (os.environ.get("RIN_USER_ID", "default").strip() or "default")
        if args.command == "application-settings":
            from autonomy.profile import update_application_settings
            path = Path(args.path).expanduser().resolve()
            if path.anchor.startswith(("\\\\", "//")) or not path.is_file() or path.stat().st_size > 16384:
                raise ValueError("Use a local application settings JSON file no larger than 16 KiB.")
            values = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(values, dict) or set(values) - {"answers", "preferences"}:
                raise ValueError("Application settings must contain answers and optional preferences only.")
            result = update_application_settings(ROOT, owner, values.get("answers", {}), values.get("preferences"))
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "import-resume":
            from autonomy.profile import import_resume
            owners = [owner]
            if args.include_discord_admin:
                owners.append(_single_discord_admin("Profile sharing"))
            preferences = {
                "preferred_location": args.preferred_location,
                "open_to_relocation": args.relocation == "yes",
                "preferred_sources": ["lockheed_martin", "indeed"],
                "target_families": ["test_integration", "systems", "gnc", "controls", "automation"],
                "primary_level": "entry",
                "level_2_policy": "Consider only when the actual posting accepts the documented education and experience. Do not convert academic projects or internships into unqualified full-time experience.",
            }
            result = import_resume(ROOT, Path(args.path), owners, preferences)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if args.command == "phone":
            os.environ["RIN_AUTOMATION_ENABLED"] = "1"
        from autonomy.engine import JobService
        service = JobService(ROOT)
        if args.command == "worker":
            return worker(service, once=args.once)
        if args.command == "phone":
            return phone(ROOT, service)
        if args.command == "recipes":
            result = service.recipes()
        elif args.command == "jobs":
            result = service.list_jobs(owner)
        elif args.command == "run":
            result = service.submit(args.recipe, owner)
        elif args.command == "status":
            result = service.get(args.job_id, owner)
        else:
            result = service.cancel(args.job_id, owner)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        # Configuration errors can contain local paths, but never print tracebacks
        # or .env content from this launcher.
        print(f"Task command failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
