from contextlib import contextmanager
import json
import os
from pathlib import Path

import pytest

from autonomy import __main__ as cli


def starter_tree(root):
    interpreter = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"test placeholder")
    runner = root / "scripts" / "run_tests.py"
    runner.parent.mkdir()
    runner.write_text("# test placeholder\n", encoding="utf-8")


def test_initializer_preserves_existing_config_and_secrets(tmp_path):
    starter_tree(tmp_path)
    secrets = tmp_path / ".env"
    secrets.write_text("RIN_DISCORD_BOT_TOKEN=not-a-real-token\n", encoding="utf-8")
    target = cli.initialize(tmp_path)
    initial = target.read_bytes()
    with pytest.raises(FileExistsError):
        cli.initialize(tmp_path)
    assert target.read_bytes() == initial
    assert secrets.read_text() == "RIN_DISCORD_BOT_TOKEN=not-a-real-token\n"
    data = json.loads(initial)
    assert data["recipes"]["rin-tests"]["argv"][2:] == ["tests", "-q", "--tb=short"]
    assert all(Path(recipe["argv"][0]).is_absolute() for recipe in data["recipes"].values())
    # Every test file named by the starter recipes exists in this checkout.
    project = Path(__file__).resolve().parents[1]
    named = [value for recipe in data["recipes"].values() for value in recipe["argv"] if value.startswith("tests/")]
    assert named and all((project / value).is_file() for value in named)
    assert "not-a-real-token" not in initial.decode()


def test_doctor_reports_configuration_without_credentials(tmp_path, monkeypatch, capsys):
    starter_tree(tmp_path)
    cli.initialize(tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setenv("RIN_DISCORD_BOT_TOKEN", "secret-test-value")
    monkeypatch.setenv("RIN_TOOLS_ENABLED", "1")
    monkeypatch.setenv("RIN_DISCORD_ADMIN_USER_IDS", "123456789012345")
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    data = json.loads(output)
    assert data["phone_configuration_ready"]
    assert data["connection_tested"] is False
    assert not any("submission" in key or "lockheed" in key for key in data)
    assert set(data["workflows"]) == {"rin-tests", "rin-automation-tests"}
    assert "secret-test-value" not in output
    assert "123456789012345" not in output


def test_doctor_missing_config_cannot_claim_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("RIN_DISCORD_BOT_TOKEN", "test-token")
    monkeypatch.setenv("RIN_DISCORD_ADMIN_USER_IDS", "123")
    assert cli.doctor(tmp_path)["phone_configuration_ready"] is False
    assert not (tmp_path / ".rin").exists()


def test_cli_queues_then_cancels_without_launching_program(tmp_path, monkeypatch, capsys):
    starter_tree(tmp_path)
    cli.initialize(tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setenv("RIN_USER_ID", "owner")
    assert cli.main(["run", "rin-tests"]) == 0
    queued = json.loads(capsys.readouterr().out)
    assert queued["state"] == "queued" and queued["owner"] == "local:owner"
    assert cli.main(["cancel", queued["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "cancelled"
    assert cli.main(["status", "missing"]) == 2
    assert "Task command failed" in capsys.readouterr().err


class FakeService:
    def __init__(self):
        self.locked = False
        self.stopped = False
        self.runs = 0

    @contextmanager
    def worker(self):
        assert not self.locked
        self.locked = True
        try:
            yield self
        finally:
            self.locked = False

    def run_once(self):
        assert self.locked
        self.runs += 1
        return False

    def stop(self):
        self.stopped = True


def test_phone_launch_uses_supervised_runtime_and_sanitizes_failure(tmp_path, monkeypatch, capsys):
    from autonomy import phone_runtime
    service = FakeService()
    monkeypatch.setattr(cli, "doctor", lambda root: {"phone_configuration_ready": True})

    def runtime(root, received_service):
        assert os.environ["RIN_AUTOMATION_ENABLED"] == "1"
        assert root == tmp_path and received_service is service
        raise RuntimeError("private network details")

    monkeypatch.setattr(phone_runtime, "run_phone", runtime)
    monkeypatch.setenv("RIN_AUTOMATION_ENABLED", "0")
    assert cli.phone(tmp_path, service) == 2
    output = capsys.readouterr()
    assert "RuntimeError" in output.err
    assert "private network details" not in output.err


def test_phone_interrupt_and_missing_configuration(tmp_path, monkeypatch):
    from autonomy import phone_runtime
    called = []

    def interrupted(root, service):
        called.append(root)
        raise KeyboardInterrupt

    monkeypatch.setattr(phone_runtime, "run_phone", interrupted)
    monkeypatch.setattr(cli, "doctor", lambda root: {"phone_configuration_ready": False})
    assert cli.phone(tmp_path, FakeService()) == 2
    assert called == []
    monkeypatch.setattr(cli, "doctor", lambda root: {"phone_configuration_ready": True})
    assert cli.phone(tmp_path, FakeService()) == 130
    assert called == [tmp_path]


def test_single_pass_worker_owns_lock_and_stops():
    service = FakeService()
    assert cli.worker(service, once=True) == 0
    assert service.runs == 1 and service.stopped and not service.locked


def test_resume_import_shares_only_with_one_explicit_admin(tmp_path, monkeypatch, capsys):
    from autonomy import profile
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setenv("RIN_USER_ID", "local-test-owner")
    monkeypatch.setenv("RIN_DISCORD_ADMIN_USER_IDS", "123")
    received = []

    def fake_import(root, path, owners, preferences):
        received.append((root, path, owners, preferences))
        return {"imported": True}

    monkeypatch.setattr(profile, "import_resume", fake_import)
    assert cli.main(["import-resume", "selected.pdf", "--include-discord-admin"]) == 0
    assert received[0][2] == ["local:local-test-owner", "discord:123"]
    assert received[0][3]["preferred_location"] == "Southern California"
    assert received[0][3]["open_to_relocation"]
    assert "123" not in capsys.readouterr().out
    monkeypatch.setenv("RIN_DISCORD_ADMIN_USER_IDS", "123,456")
    assert cli.main(["import-resume", "selected.pdf", "--include-discord-admin"]) == 2
    assert len(received) == 1
    assert cli.main(["import-resume", "selected.pdf"]) == 0
    assert received[1][2] == ["local:local-test-owner"]


def test_help_lists_only_remaining_commands_and_points_to_job_applications(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])
    assert stopped.value.code == 0
    text = capsys.readouterr().out
    assert "python -m autonomy.eightfold" in text
    for name in ("import-resume", "application-settings", "worker", "phone", "doctor", "run"):
        assert name in text
    for removed in ("lm-login", "lm-setup", "lm-campaign", "standing-consent", "auto-apply", "indeed",
                    "phone-access", "application-review", "application-execution"):
        assert removed not in text
        with pytest.raises(SystemExit) as rejected:
            cli.main([removed])
        assert rejected.value.code == 2
    capsys.readouterr()
