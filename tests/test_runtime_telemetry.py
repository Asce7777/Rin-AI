"""Live health evidence uses synthetic leases only; no Discord or browsers."""
import json

import pytest

from autonomy.runtime_telemetry import RuntimeTelemetry, read_telemetry
from autonomy.runtime_status import runtime_status
from test_runtime_status import held_lock, lock_file


def test_fresh_heartbeat_requires_both_worker_and_runtime_leases(tmp_path):
    path = lock_file(tmp_path)
    with RuntimeTelemetry(tmp_path, clock=lambda: 1000) as telemetry:
        telemetry.activity("workflow")
        telemetry.publish("connected")
        assert runtime_status(tmp_path, clock=lambda: 1001)["discord_connection"] == "unverified"
        with held_lock(path):
            result = runtime_status(tmp_path, clock=lambda: 1001)
            assert result["discord_connection"] == "connected"
            assert result["phone_process_running"] is True
            assert result["current_activity"] == "workflow"
            assert result["heartbeat_age_seconds"] == 1
            assert runtime_status(tmp_path, clock=lambda: 1021)["discord_connection"] == "unverified"
    with held_lock(path):
        assert runtime_status(tmp_path, clock=lambda: 1001)["discord_connection"] == "unverified"


def test_old_json_cannot_impersonate_a_new_runtime_lease(tmp_path):
    with RuntimeTelemetry(tmp_path, clock=lambda: 1000) as first:
        first.publish("connected")
    with RuntimeTelemetry(tmp_path, clock=lambda: 1001) as second:
        assert read_telemetry(tmp_path, clock=lambda: 1001) == {}
        second.publish("connecting")
        assert read_telemetry(tmp_path, clock=lambda: 1001)["discord_connection"] == "connecting"


def test_telemetry_is_bounded_and_contains_only_health_metadata(tmp_path):
    with RuntimeTelemetry(tmp_path, clock=lambda: 1000) as telemetry:
        telemetry.activity("workflow")
        telemetry.publish("connected")
        target = tmp_path / ".rin/phone-runtime.json"
        result = json.loads(target.read_text(encoding="utf-8"))
        assert set(result) == {"version", "session", "pid", "updated_at", "discord_connection", "current_activity",
                               "activity_since"}
        target.write_text("x" * 4097, encoding="utf-8")
        assert read_telemetry(tmp_path, clock=lambda: 1000) == {}
    assert not list((tmp_path / ".rin").glob("*.tmp"))


def test_reading_missing_telemetry_never_initializes_storage(tmp_path):
    assert read_telemetry(tmp_path) == {}
    assert not (tmp_path / ".rin").exists()


def test_campaign_activity_is_gone_and_older_campaign_fields_are_not_reported(tmp_path):
    with RuntimeTelemetry(tmp_path, clock=lambda: 1000) as telemetry:
        with pytest.raises(ValueError):
            telemetry.activity("campaign")
        telemetry.publish("connected")
        target = tmp_path / ".rin/phone-runtime.json"
        payload = json.loads(target.read_text(encoding="utf-8"))
        # A heartbeat written by an older build may still carry campaign fields.
        payload.update(last_campaign_status="processed", campaign_error_at=999, last_campaign_finished_at=999)
        target.write_text(json.dumps(payload), encoding="utf-8")
        report = read_telemetry(tmp_path, clock=lambda: 1000)
        assert report["current_activity"] == "starting" and report["discord_connection"] == "connected"
        assert not any("campaign" in key for key in report)
