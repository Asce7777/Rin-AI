"""Tests for runtime/retention.py and discord_app/sleep_log.py daily rotation."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from runtime import retention


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DAY = 86400.0


def _make_file(p: Path, *, age_days: float, content: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    target = time.time() - (age_days * _DAY)
    os.utime(p, (target, target))
    return p


# ---------------------------------------------------------------------------
# sweep_screenshots
# ---------------------------------------------------------------------------

class TestSweepScreenshots:
    def test_deletes_files_older_than_max_age(self, tmp_path):
        _make_file(tmp_path / "screen_old.png", age_days=10)
        _make_file(tmp_path / "screen_new.png", age_days=1)
        deleted = retention.sweep_screenshots(
            directory=str(tmp_path), max_age_days=7, max_files=100
        )
        assert deleted == 1
        assert not (tmp_path / "screen_old.png").exists()
        assert (tmp_path / "screen_new.png").exists()

    def test_count_cap_trims_oldest_survivors(self, tmp_path):
        for i in range(5):
            _make_file(tmp_path / f"screen_{i}.png", age_days=0.1 * i)
        # All within age window, but cap at 3 keeps the 3 newest.
        deleted = retention.sweep_screenshots(
            directory=str(tmp_path), max_age_days=30, max_files=3
        )
        assert deleted == 2
        survivors = sorted(p.name for p in tmp_path.glob("screen_*.png"))
        # File 0 is the *oldest* in our setup (age_days = 0). Wait -- 0 age is newest.
        # age_days = 0.1 * i: i=0 newest, i=4 oldest. Cap=3 keeps newest 3 -> 0,1,2.
        assert survivors == ["screen_0.png", "screen_1.png", "screen_2.png"]

    def test_ignores_non_screenshot_files(self, tmp_path):
        _make_file(tmp_path / "screen_old.png", age_days=10)
        _make_file(tmp_path / "random.png", age_days=10)
        _make_file(tmp_path / "notes.txt", age_days=10)
        retention.sweep_screenshots(
            directory=str(tmp_path), max_age_days=7, max_files=100
        )
        assert not (tmp_path / "screen_old.png").exists()
        assert (tmp_path / "random.png").exists()
        assert (tmp_path / "notes.txt").exists()

    def test_missing_directory_is_safe(self, tmp_path):
        assert retention.sweep_screenshots(directory=str(tmp_path / "nope")) == 0

    def test_zero_max_age_skips_age_pass(self, tmp_path):
        _make_file(tmp_path / "screen_old.png", age_days=10)
        deleted = retention.sweep_screenshots(
            directory=str(tmp_path), max_age_days=0, max_files=100
        )
        assert deleted == 0
        assert (tmp_path / "screen_old.png").exists()

    def test_on_demand_screenshots_are_swept_too(self, tmp_path):
        # analyze_screenshot saves screenshot_<utc>.png, not screen_<ms>.png.
        from tools.builtins import _default_screenshot_path

        assert Path(_default_screenshot_path()).name.startswith("screenshot_")
        _make_file(tmp_path / "screenshot_20260101_120000.png", age_days=10)
        _make_file(tmp_path / "screenshot_20261201_120000.png", age_days=1)
        _make_file(tmp_path / "screen_1.png", age_days=2)
        _make_file(tmp_path / "screenshots_notes.png", age_days=10)
        assert retention.sweep_screenshots(directory=str(tmp_path), max_age_days=7, max_files=100) == 1
        assert not (tmp_path / "screenshot_20260101_120000.png").exists()
        assert (tmp_path / "screenshots_notes.png").exists()
        # The count cap covers both kinds together, oldest first.
        assert retention.sweep_screenshots(directory=str(tmp_path), max_age_days=7, max_files=1) == 1
        assert sorted(p.name for p in tmp_path.glob("scr*_*.png")) == ["screenshot_20261201_120000.png", "screenshots_notes.png"]


# ---------------------------------------------------------------------------
# sweep_training_conversations
# ---------------------------------------------------------------------------

class TestSweepTrainingConversations:
    def test_deletes_old_conversation_jsonl(self, tmp_path):
        convo_dir = tmp_path / "conversations"
        _make_file(convo_dir / "session_old.jsonl", age_days=45)
        _make_file(convo_dir / "session_new.jsonl", age_days=5)
        deleted = retention.sweep_training_conversations(
            directory=str(tmp_path), max_age_days=30
        )
        assert deleted == 1
        assert not (convo_dir / "session_old.jsonl").exists()
        assert (convo_dir / "session_new.jsonl").exists()

    def test_preserves_curated_files_outside_conversations_dir(self, tmp_path):
        # Curated training signal lives at training_data/ root, not in conversations/.
        _make_file(tmp_path / "feedback.jsonl", age_days=365)
        _make_file(tmp_path / "dpo_pairs.jsonl", age_days=365)
        (tmp_path / "style_references").mkdir()
        _make_file(tmp_path / "style_references" / "ref.txt", age_days=365)
        retention.sweep_training_conversations(
            directory=str(tmp_path), max_age_days=30
        )
        assert (tmp_path / "feedback.jsonl").exists()
        assert (tmp_path / "dpo_pairs.jsonl").exists()
        assert (tmp_path / "style_references" / "ref.txt").exists()

    def test_missing_conversations_dir_is_safe(self, tmp_path):
        assert (
            retention.sweep_training_conversations(
                directory=str(tmp_path), max_age_days=30
            )
            == 0
        )


# ---------------------------------------------------------------------------
# sweep_log_archive
# ---------------------------------------------------------------------------

class TestSweepLogArchive:
    def test_true_deletes_old_files_in_month_folders(self, tmp_path):
        old_month = tmp_path / "2025-01"
        new_month = tmp_path / "2026-04"
        _make_file(old_month / "session_old.jsonl", age_days=400)
        _make_file(new_month / "session_new.jsonl", age_days=5)
        deleted = retention.sweep_log_archive(
            directory=str(tmp_path), max_age_days=180
        )
        assert deleted == 1
        assert not (old_month / "session_old.jsonl").exists()
        assert (new_month / "session_new.jsonl").exists()

    def test_removes_empty_month_folder_after_sweep(self, tmp_path):
        old_month = tmp_path / "2025-01"
        _make_file(old_month / "lone.jsonl", age_days=400)
        retention.sweep_log_archive(directory=str(tmp_path), max_age_days=180)
        assert not old_month.exists()

    def test_keeps_non_empty_month_folder(self, tmp_path):
        month = tmp_path / "2025-12"
        _make_file(month / "old.jsonl", age_days=400)
        _make_file(month / "kept.jsonl", age_days=10)
        retention.sweep_log_archive(directory=str(tmp_path), max_age_days=180)
        assert month.exists()
        assert (month / "kept.jsonl").exists()
        assert not (month / "old.jsonl").exists()

    def test_zero_max_age_disables_sweep(self, tmp_path):
        _make_file(tmp_path / "2024-01" / "ancient.jsonl", age_days=999)
        deleted = retention.sweep_log_archive(
            directory=str(tmp_path), max_age_days=0
        )
        assert deleted == 0
        assert (tmp_path / "2024-01" / "ancient.jsonl").exists()

    def test_missing_archive_dir_is_safe(self, tmp_path):
        assert (
            retention.sweep_log_archive(directory=str(tmp_path / "nope")) == 0
        )


# ---------------------------------------------------------------------------
# run_all_sweeps
# ---------------------------------------------------------------------------

class TestRunAllSweeps:
    def test_returns_per_sweep_counts(self, monkeypatch):
        calls = {"screenshots": 0, "training": 0, "archive": 0}

        def fake_screenshots(**_kw):
            calls["screenshots"] += 1
            return 3

        def fake_training(**_kw):
            calls["training"] += 1
            return 7

        def fake_archive(**_kw):
            calls["archive"] += 1
            return 1

        monkeypatch.setattr(retention, "sweep_screenshots", fake_screenshots)
        monkeypatch.setattr(
            retention, "sweep_training_conversations", fake_training
        )
        monkeypatch.setattr(retention, "sweep_log_archive", fake_archive)

        result = retention.run_all_sweeps()
        assert result == {
            "screenshots": 3,
            "training_conversations": 7,
            "log_archive": 1,
        }
        assert calls == {"screenshots": 1, "training": 1, "archive": 1}

    def test_swallows_individual_sweep_failures(self, monkeypatch):
        def boom(**_kw):
            raise RuntimeError("disk on fire")

        monkeypatch.setattr(retention, "sweep_screenshots", boom)
        monkeypatch.setattr(
            retention, "sweep_training_conversations", lambda **_kw: 2
        )
        monkeypatch.setattr(retention, "sweep_log_archive", lambda **_kw: 0)

        result = retention.run_all_sweeps()
        assert result["screenshots"] == 0
        assert result["training_conversations"] == 2
        assert result["log_archive"] == 0


# ---------------------------------------------------------------------------
# Background thread lifecycle
# ---------------------------------------------------------------------------

class TestBackgroundSweepThread:
    def test_disabled_when_interval_zero(self, monkeypatch):
        monkeypatch.setattr(retention, "run_all_sweeps", lambda: {})
        retention.stop_daily_sweep_thread()
        t = retention.start_daily_sweep_thread(
            interval_hours=0, run_initial_sweep=False
        )
        assert t is None

    def test_idempotent_start_and_stop(self, monkeypatch):
        monkeypatch.setattr(retention, "run_all_sweeps", lambda: {})
        retention.stop_daily_sweep_thread()
        t1 = retention.start_daily_sweep_thread(
            interval_hours=24, run_initial_sweep=False
        )
        t2 = retention.start_daily_sweep_thread(
            interval_hours=24, run_initial_sweep=False
        )
        assert t1 is not None
        assert t2 is t1
        retention.stop_daily_sweep_thread(timeout=1.0)
        assert not t1.is_alive()


# ---------------------------------------------------------------------------
# discord_app.sleep_log daily rotation
# ---------------------------------------------------------------------------

class TestSleepLogRotation:
    def test_writes_per_day_filename(self, tmp_path, monkeypatch):
        from discord_app import sleep_log

        monkeypatch.setattr(sleep_log, "DISCORD_SLEEP_LOG_DIR", str(tmp_path))
        monkeypatch.setattr(sleep_log, "_last_cleanup_day", None)
        ts = datetime(2026, 4, 19, 10, 30, 0).timestamp()
        sleep_log.log_sleep_transcript(
            guild_id=1,
            channel_id=2,
            user_id="u",
            user_label="Alice",
            text="hello",
            ts=ts,
        )
        expected = tmp_path / "sleep_20260419.jsonl"
        assert expected.exists()
        line = expected.read_text(encoding="utf-8").strip()
        obj = json.loads(line)
        assert obj["text"] == "hello"
        assert obj["user_label"] == "Alice"

    def test_separate_days_get_separate_files(self, tmp_path, monkeypatch):
        from discord_app import sleep_log

        monkeypatch.setattr(sleep_log, "DISCORD_SLEEP_LOG_DIR", str(tmp_path))
        monkeypatch.setattr(sleep_log, "_last_cleanup_day", None)
        for ts in [
            datetime(2026, 4, 18, 23, 0, 0).timestamp(),
            datetime(2026, 4, 19, 0, 30, 0).timestamp(),
        ]:
            sleep_log.log_sleep_transcript(
                guild_id=1,
                channel_id=2,
                user_id="u",
                user_label="x",
                text="t",
                ts=ts,
            )
        files = sorted(p.name for p in tmp_path.glob("sleep_*.jsonl"))
        assert files == ["sleep_20260418.jsonl", "sleep_20260419.jsonl"]

    def test_cleanup_runs_at_most_once_per_day(self, tmp_path, monkeypatch):
        from discord_app import sleep_log

        monkeypatch.setattr(sleep_log, "DISCORD_SLEEP_LOG_DIR", str(tmp_path))
        monkeypatch.setattr(sleep_log, "_last_cleanup_day", None)

        cleanup_calls = {"n": 0}

        def fake_cleanup(*_a, **_kw):
            cleanup_calls["n"] += 1

        from runtime import session_log
        monkeypatch.setattr(session_log, "_cleanup_logs", fake_cleanup)

        ts = datetime(2026, 4, 19, 10, 30, 0).timestamp()
        for _ in range(5):
            sleep_log.log_sleep_transcript(
                guild_id=1,
                channel_id=2,
                user_id="u",
                user_label="x",
                text="t",
                ts=ts,
            )
        assert cleanup_calls["n"] == 1

        # New day -> cleanup fires again.
        ts2 = datetime(2026, 4, 20, 10, 30, 0).timestamp()
        sleep_log.log_sleep_transcript(
            guild_id=1,
            channel_id=2,
            user_id="u",
            user_label="x",
            text="t",
            ts=ts2,
        )
        assert cleanup_calls["n"] == 2
