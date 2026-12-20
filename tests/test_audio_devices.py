from types import SimpleNamespace

import numpy as np
import pytest

from audio.devices import configured_input_device, configured_output_device, parse_input_device
from audio.diagnostics import LevelStatistics, calibration_advice
from scripts.check_rin_audio import device_report


@pytest.mark.parametrize("raw,expected", [(None, None), ("", None), ("-1", None), ("24", 24), (0, 0),
                                           (" Mic, Windows WASAPI ", "Mic, Windows WASAPI")])
def test_input_device_selectors(raw, expected):
    assert parse_input_device(raw) == expected


def test_configured_device_is_shared_by_capture_and_calibration(monkeypatch):
    import config
    monkeypatch.setattr(config, "AUDIO_INPUT_DEVICE", "24")
    monkeypatch.setattr(config, "AUDIO_OUTPUT_DEVICE", "21")
    assert configured_input_device() == 24
    assert configured_output_device() == 21
    with pytest.raises(ValueError):
        parse_input_device("-2")


def test_device_listing_only_queries_settings_without_opening_streams():
    devices = [{"index": 0, "name": "Mic", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000},
               {"index": 1, "name": "Speaker", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000}]
    checks = []
    sd = SimpleNamespace(query_devices=lambda *args, **kwargs: devices[kwargs["kind"] == "output"] if kwargs else devices,
                         query_hostapis=lambda: [{"name": "Test API"}], default=SimpleNamespace(device=[0, 1]),
                         check_input_settings=lambda **kwargs: checks.append(kwargs),
                         check_output_settings=lambda **kwargs: None,
                         InputStream=lambda **kwargs: pytest.fail("listing opened microphone"))
    report = device_report(sd, 0)
    assert report["error"] is None and len(report["inputs"]) == 1
    assert len(report["outputs"]) == 1 and report["selected_output"]["supported_mono_sample_rates"] == [16000, 24000, 48000]
    assert report["inputs"][0]["selector"] == "Mic, Test API"
    assert checks == [{"device": 0, "channels": 1, "dtype": "int16", "samplerate": 16000}]


def levels(value, *, voiced=False, overflow=False):
    stat = LevelStatistics()
    for _ in range(20):
        stat.add(np.full(480, value, dtype=np.int16), voiced=voiced, overflow=overflow)
    return stat.summary()


def test_statistics_handle_negative_full_scale_without_int16_overflow():
    stat = LevelStatistics()
    stat.add(np.array([-32768, 32767], dtype=np.int16))
    assert stat.summary()["peak"] == 32768
    assert stat.summary()["clipped_percent"] == 100


def test_barge_in_cache_tracks_explicit_input_and_output(monkeypatch):
    import config
    from runtime import barge_in
    monkeypatch.setattr(config, "AUDIO_INPUT_DEVICE", "3")
    monkeypatch.setattr(config, "AUDIO_OUTPUT_DEVICE", "7")
    selected = []

    def query(device, *, kind):
        selected.append((device, kind))
        return {"index": device, "hostapi": 0, "name": kind}

    monkeypatch.setattr(barge_in, "sd", SimpleNamespace(query_devices=query))
    assert barge_in._audio_device_key() == ((3, 0, "input"), (7, 0, "output"))
    assert selected == [(3, "input"), (7, "output")]


def test_calibration_suggests_thresholds_only_for_separable_clean_speech():
    good = calibration_advice(levels(20), levels(400, voiced=True))
    assert good["suggested_env"] == {"RIN_VAD_START_RMS": 36, "RIN_VAD_END_RMS": 24}
    for quiet, speech in [(levels(300), levels(400, voiced=True)), (levels(0), levels(0)),
                          (levels(20), levels(32767, voiced=True)),
                          (levels(20, voiced=True), levels(400, voiced=True)),
                          (levels(20), levels(400, voiced=True, overflow=True))]:
        bad = calibration_advice(quiet, speech)
        assert not bad["suggested_env"] and bad["advice"]
