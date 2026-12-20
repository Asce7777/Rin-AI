r"""List microphones, or explicitly measure levels without saving/transcribing audio.

  .venv\Scripts\python.exe scripts\check_rin_audio.py
  .venv\Scripts\python.exe scripts\check_rin_audio.py --device 1 --calibrate

Only --calibrate opens the microphone. No model downloads or network calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def device_report(sd, selected, selected_output=None):
    devices, apis = sd.query_devices(), sd.query_hostapis()
    result = {"configured_device": selected, "configured_output_device": selected_output,
              "inputs": [], "outputs": [], "selected": None, "selected_output": None,
              "error": None, "output_error": None}
    for index, item in enumerate(devices):
        host = apis[item["hostapi"]]["name"]
        for direction, default_slot in (("input", 0), ("output", 1)):
            if item.get(f"max_{direction}_channels", 0) > 0:
                result[f"{direction}s"].append({
                    "index": index, "name": item["name"], "host_api": host,
                    "selector": f'{item["name"]}, {host}',
                    "channels": item[f"max_{direction}_channels"],
                    "default_sample_rate": item["default_samplerate"],
                    "system_default": index == int(sd.default.device[default_slot]),
                })
    try:
        info = sd.query_devices(selected, kind="input")
        result["selected"] = {
            "index": info["index"], "name": info["name"],
            "host_api": apis[info["hostapi"]]["name"], "mono_16k_supported": False,
        }
        sd.check_input_settings(device=selected, channels=1, dtype="int16", samplerate=16000)
        result["selected"]["mono_16k_supported"] = True
    except Exception as exc:
        result["error"] = f"{exc}. Rin captures mono 16 kHz; choose a compatible endpoint (often MME or DirectSound on Windows)."
    try:
        info = sd.query_devices(selected_output, kind="output")
        supported = []
        for rate in (16000, 24000, 48000):
            try:
                sd.check_output_settings(device=selected_output, channels=1, dtype="float32", samplerate=rate)
                supported.append(rate)
            except Exception:
                pass
        result["selected_output"] = {
            "index": info["index"], "name": info["name"],
            "host_api": apis[info["hostapi"]]["name"], "supported_mono_sample_rates": supported,
        }
        if not supported:
            result["output_error"] = "Selected output rejects mono playback at 16/24/48 kHz. Choose a compatible endpoint."
    except Exception as exc:
        result["output_error"] = str(exc)
    return result


def calibrate(sd, device, *, quiet_seconds, speech_seconds, config):
    import numpy as np
    import webrtcvad
    from audio.diagnostics import LevelStatistics, calibration_advice
    from audio.microphone import MicrophoneProcessor

    processor = MicrophoneProcessor(config.MIC_AUDIO_PROFILE)
    vad = webrtcvad.Vad(config.VAD_MODE)
    frame = config.FRAME_SAMPLES
    result = {}
    print("Calibration opens your selected mic. No audio is saved, transcribed, or sent anywhere.", file=sys.stderr)
    with sd.InputStream(device=device, samplerate=16000, channels=1, dtype="int16", blocksize=frame) as stream:
        for phase, seconds in (("quiet", quiet_seconds), ("speech", speech_seconds)):
            instruction = "Remain quiet; leave normal room/fan noise present." if phase == "quiet" else "Speak normally, including a few short yes/no replies."
            print(f"{phase.upper()} ({seconds:g}s): {instruction}", file=sys.stderr, flush=True)
            # Discard a short transition while continuing to drain the stream;
            # do not let an input prompt or countdown overflow PortAudio.
            for _ in range(round(0.6 * 16000 / frame)):
                pcm, _ = stream.read(frame)
                processor.process(pcm[:, 0])
            raw, processed = LevelStatistics(), LevelStatistics()
            for _ in range(max(1, round(seconds * 16000 / frame))):
                pcm, overflow = stream.read(frame)
                pcm = pcm[:, 0]
                cleaned = processor.process(pcm)
                detection = np.clip(cleaned.astype(float) * config.AUDIO_INPUT_GAIN, -32768, 32767).astype(np.int16)
                voiced = vad.is_speech(detection.tobytes(), 16000)
                raw.add(pcm, overflow=overflow)
                processed.add(detection, voiced=voiced, overflow=overflow)
            result[phase] = {"raw": raw.summary(), "processed": processed.summary()}
    result.update(calibration_advice(result["quiet"]["processed"], result["speech"]["processed"],
                                     raw_speech=result["speech"]["raw"]))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="Input index or name plus host API; defaults to RIN_INPUT_DEVICE / OS default.")
    parser.add_argument("--output-device", help="Output index or name plus host API; defaults to RIN_OUTPUT_DEVICE / OS default.")
    parser.add_argument("--calibrate", action="store_true", help="Explicitly open the microphone for local level measurements.")
    parser.add_argument("--quiet-seconds", type=float, default=4)
    parser.add_argument("--speech-seconds", type=float, default=8)
    parser.add_argument("--json", action="store_true", help="Print a structured report with no audio or credentials.")
    args = parser.parse_args(argv)
    if not all(1 <= value <= 60 for value in (args.quiet_seconds, args.speech_seconds)):
        parser.error("Measurement durations must be between 1 and 60 seconds.")
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    import config
    import sounddevice as sd
    from audio.devices import configured_input_device, configured_output_device, parse_audio_device

    try:
        selected = configured_input_device() if args.device is None else parse_audio_device(args.device)
        selected_output = configured_output_device() if args.output_device is None else parse_audio_device(args.output_device)
        report = device_report(sd, selected, selected_output)
    except (ValueError, sd.PortAudioError) as exc:
        parser.exit(2, f"Audio device error: {exc}\n")
    report["settings"] = {
        "stt": config.DEFAULT_STT_MODE, "local_model": config.LOCAL_WHISPER_MODEL_SIZE,
        "local_device": config.LOCAL_WHISPER_DEVICE, "compute_type": config.LOCAL_WHISPER_COMPUTE_TYPE,
        "beam_size": config.LOCAL_WHISPER_BEAM_SIZE, "mic_profile": config.MIC_AUDIO_PROFILE,
        "input_gain": config.AUDIO_INPUT_GAIN, "agc": config.AGC_ENABLED, "vad_mode": config.VAD_MODE,
        "start_rms": config.START_RMS_THRESHOLD, "end_rms": config.END_RMS_SILENCE,
        "endpoint_ms": config.END_SILENCE_FRAMES * config.FRAME_MS,
    }
    if args.calibrate and not report["error"]:
        try:
            report["calibration"] = calibrate(sd, selected, quiet_seconds=args.quiet_seconds,
                                              speech_seconds=args.speech_seconds, config=config)
        except (sd.PortAudioError, ValueError) as exc:
            report["error"] = str(exc)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for direction in ("inputs", "outputs"):
            print(direction.upper())
            for item in report[direction]:
                marker = "*" if item["system_default"] else " "
                print(f'{marker} {item["index"]:2}: {item["selector"]} ({item["channels"]} channels)')
        print("\nSelected:", report["selected"] or selected)
        print("Output:", report["selected_output"] or selected_output)
        print("Settings:", json.dumps(report["settings"]))
        print('Set RIN_INPUT_DEVICE / RIN_OUTPUT_DEVICE in .env to indices or exact names including host API. Names survive reordering better than indices.')
        print('For speakerphone hardware echo cancellation, route Rin playback to the same speakerphone. Noise suppression alone does not cancel echo.')
        if "calibration" in report:
            print(json.dumps(report["calibration"], indent=2))
        else:
            print("No microphone recording was started. Add --calibrate to measure quiet and speaking levels locally.")
        if report["error"]:
            print("ERROR:", report["error"])
        if report["output_error"]:
            print("OUTPUT ERROR:", report["output_error"])
    return 1 if report["error"] or report["output_error"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCalibration stopped; no audio was saved.", file=sys.stderr)
        raise SystemExit(130)
