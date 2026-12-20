import numpy as np
import pytest

from audio.microphone import MicrophoneProcessor, create_microphone_processor


def run(processor, samples, chunk=480):
    return np.concatenate([processor.process(samples[i:i + chunk]) for i in range(0, len(samples), chunk)])


def tone(hz, amplitude=1000, seconds=1):
    return np.rint(amplitude * np.sin(2 * np.pi * hz * np.arange(int(16000 * seconds)) / 16000)).astype(np.int16)


def rms(samples):
    return np.sqrt(np.mean(samples.astype(float) ** 2))


def test_outdoor_filter_removes_rumble_and_preserves_voice_band():
    low = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: True), tone(35))
    voice = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: True), tone(1000))
    assert rms(low[4000:]) / rms(tone(35)[4000:]) < 0.1
    assert rms(voice[4000:]) / rms(tone(1000)[4000:]) > 0.95


def test_noise_reduction_improves_synthetic_speech_band_snr():
    rng = np.random.default_rng(123)
    count = 16000 * 4
    noise = rng.normal(0, 220, count)
    speech = np.zeros(count)
    speech[32000:] = tone(700, amplitude=500, seconds=2).astype(float)
    noisy = np.clip(speech + noise, -32768, 32767).astype(np.int16)
    speaking = [False]
    processor = MicrophoneProcessor('outdoor', speech_detector=lambda _: speaking[0])
    pieces = []
    for i in range(0, count, 480):
        speaking[0] = i >= 32000
        pieces.append(processor.process(noisy[i:i + 480]))
    reduced = np.concatenate(pieces).astype(float)
    baseline = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: True), noisy).astype(float)
    reference = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: True), speech.astype(np.int16)).astype(float)
    region = slice(36000, 62000)
    before = rms(baseline[region] - reference[region])
    after = rms(reduced[region] - reference[region])
    assert after < before * 0.6
    assert rms(reduced[region]) > rms(reference[region]) * 0.7


def test_quiet_speech_at_start_is_not_used_to_calibrate_noise():
    processor = MicrophoneProcessor('outdoor', speech_detector=lambda _: True)
    quiet = tone(700, amplitude=40)
    output = run(processor, quiet)
    assert processor._noise_power is None
    assert rms(output[4000:]) > rms(quiet[4000:]) * 0.95


def test_speech_hangover_protects_unvoiced_word_endings():
    speaking = [True]
    processor = MicrophoneProcessor('outdoor', speech_detector=lambda _: speaking[0])
    run(processor, tone(500, seconds=0.2))
    speaking[0] = False
    processor.process(np.zeros(1600, dtype=np.int16))
    assert processor._noise_power is None
    processor.process(np.zeros(4800, dtype=np.int16))
    assert processor._noise_power is not None


@pytest.mark.parametrize('chunk', [137, 160, 480, 1280, 4096])
def test_output_length_clipping_and_bounded_state_across_stream_sizes(chunk):
    processor = MicrophoneProcessor('outdoor', speech_detector=lambda _: True)
    samples = np.tile(np.array([-32768, 32767], dtype=np.int16), 8000)
    output = run(processor, samples, chunk)
    assert output.shape == samples.shape and output.dtype == np.int16
    assert len(processor._pending) < processor.FFT_SIZE
    assert len(processor._ready) <= processor.FFT_SIZE


def test_processing_is_independent_of_callback_boundaries():
    signal = tone(700) + tone(40, amplitude=200)
    first = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: False), signal, 480)
    second = run(MicrophoneProcessor('outdoor', speech_detector=lambda _: False), signal, 137)
    np.testing.assert_array_equal(first, second)


def test_off_profile_is_exact_passthrough():
    signal = tone(30)
    np.testing.assert_array_equal(run(MicrophoneProcessor('off'), signal, 137), signal)


def test_noise_spectrum_carries_between_streams_without_delayed_audio(monkeypatch):
    import config
    monkeypatch.setattr(config, 'MIC_AUDIO_PROFILE', 'outdoor')
    ux = {}
    first = create_microphone_processor(ux)
    first._detector = lambda _: False
    first.process(tone(1000))
    second = create_microphone_processor(ux)
    np.testing.assert_array_equal(first._noise_power, second._noise_power)
    assert second._noise_power is not first._noise_power
    assert len(second._pending) == 0
    assert not second._ready.any()


def test_expired_or_different_profile_noise_is_not_reused(monkeypatch):
    import config
    monkeypatch.setattr(config, 'MIC_AUDIO_PROFILE', 'outdoor')
    ux = {}
    first = create_microphone_processor(ux)
    first._noise_power = np.ones(257)
    ux['_mic_processor_at'] -= 121
    assert create_microphone_processor(ux)._noise_power is None
    monkeypatch.setattr(config, 'MIC_AUDIO_PROFILE', 'standard')
    assert create_microphone_processor(ux)._noise_power is None
