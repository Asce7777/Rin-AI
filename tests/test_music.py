from types import SimpleNamespace

import pytest

from tools.music import download_audio


@pytest.fixture(autouse=True)
def _fake_downloader_command(monkeypatch):
    monkeypatch.setattr("tools.music._ytdlp_command", lambda: ["test-yt-dlp"])


def test_download_returns_reported_track_even_when_another_cache_entry_is_newer(tmp_path, monkeypatch):
    track = tmp_path / "requested.opus"
    track.write_bytes(b"requested")
    (tmp_path / "unrelated.opus").write_bytes(b"unrelated")
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=str(track) + "\n")

    monkeypatch.setattr("tools.music.subprocess.run", run)
    assert download_audio("https://example.com/track", str(tmp_path)) == str(track)
    assert "after_move:filepath" in calls[0]
    assert "--no-simulate" in calls[0]


def test_missing_download_never_plays_an_unrelated_cached_file(tmp_path, monkeypatch):
    (tmp_path / "unrelated.opus").write_bytes(b"unrelated")
    monkeypatch.setattr("tools.music.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=""))
    assert download_audio("https://example.com/skipped", str(tmp_path)) is None


def test_reported_output_must_be_a_completed_audio_file_inside_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    outside = tmp_path / "outside.opus"
    outside.write_bytes(b"audio")
    monkeypatch.setattr("tools.music.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=str(outside)))
    assert download_audio("https://example.com/track", str(cache)) is None
    partial = cache / "track.part"
    partial.write_bytes(b"partial")
    monkeypatch.setattr("tools.music.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=str(partial)))
    assert download_audio("https://example.com/track", str(cache)) is None


def test_direct_video_url_skips_youtube_search(monkeypatch):
    from tools.music import search_and_download
    monkeypatch.setattr("tools.music.search_youtube", lambda *a: pytest.fail("A direct URL must not be searched as text"))
    calls = []
    monkeypatch.setattr("tools.music.download_audio", lambda url: calls.append(url) or "track.opus")
    result = search_and_download("https://youtu.be/dQw4w9WgXcQ")
    assert calls == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert result["path"] == "track.opus"


def test_audio_readiness_requires_both_downloader_and_ffmpeg(monkeypatch):
    from tools.music import audio_download_available
    monkeypatch.setattr("tools.music.shutil.which", lambda name: None)
    assert not audio_download_available()
    monkeypatch.setattr("tools.music.shutil.which", lambda name: "ffmpeg.exe")
    assert audio_download_available()
    monkeypatch.setattr("tools.music._ytdlp_command", lambda: [])
    assert not audio_download_available()
