"""Editing: clips + Rin's narration + captions + an end card -> one vertical video.

Each shot becomes a segment of the same size, frame rate and audio format (the clip's
own sound turned down under Rin's voice, captions burned in as she speaks, the last
frame held when the line runs longer than the clip). The segments and the end card
are then joined without re-encoding.

Captions and the end card are drawn as images with Pillow and overlaid, so nothing
here depends on ffmpeg's text filters or on escaping Windows font paths.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import wave

WIDTH, HEIGHT, FPS = 1080, 1920, 30
LEAD = 0.3                 # seconds of picture before Rin starts speaking
TAIL = 0.35                # and after she stops, before the cut
BED_VOLUME = 0.22          # the clip's own sound under her voice
WORDS_PER_CAPTION = 4
ENCODE = ["-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
_AUDIO = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
_FONTS = ("segoeuib.ttf", "bahnschrift.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")


class EditError(RuntimeError):
    """ffmpeg could not do a step; the message is safe to show."""


def _run(args: list[str], cwd: Path, *, timeout: float = 900.0) -> str:
    try:
        done = subprocess.run(args, cwd=str(cwd), capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise EditError("ffmpeg took too long on a step and was stopped.") from error
    except OSError as error:
        raise EditError(f"ffmpeg could not be started ({type(error).__name__}).") from error
    if done.returncode != 0:
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise EditError("ffmpeg failed: " + " | ".join(line.strip()[:200] for line in tail))
    return done.stdout.decode("utf-8", "replace")


def probe(ffprobe: str, path: Path) -> dict:
    """{"seconds", "audio", "width", "height"} of a media file."""
    raw = _run([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
               Path(path).parent, timeout=60)
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise EditError("ffprobe could not read a clip.") from error
    streams = data.get("streams") or []
    picture = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if picture is None:
        raise EditError("A clip has no picture in it.")
    seconds = float((data.get("format") or {}).get("duration") or picture.get("duration") or 0)
    if seconds <= 0:
        raise EditError("A clip has no length.")
    return {"seconds": seconds, "audio": any(stream.get("codec_type") == "audio" for stream in streams),
            "width": int(picture.get("width") or 0), "height": int(picture.get("height") or 0)}


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes() / float(stream.getframerate() or 1)


# ---- drawn pieces -------------------------------------------------------------------------

def _font(size: int):
    from PIL import ImageFont
    folder = Path(os.environ.get("WINDIR") or "C:/Windows") / "Fonts"
    for name in _FONTS:
        for candidate in (folder / name, Path(name)):
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and draw.textlength(trial, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def caption_image(text: str, path: Path) -> None:
    """One caption as a transparent full-frame image: white with a dark outline, lower third."""
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font = _font(70)
    lines = _wrap(draw, text, font, WIDTH - 180)
    top = int(HEIGHT * 0.70) - (len(lines) * 88) // 2
    for index, line in enumerate(lines):
        draw.text((WIDTH // 2, top + index * 88), line, font=font, anchor="ma", fill=(255, 255, 255, 255),
                  stroke_width=7, stroke_fill=(6, 11, 18, 255))
    image.save(path)


def end_card(path: Path, plan: dict) -> None:
    """The closing frame: the question and its two options, or an invitation to follow."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (WIDTH, HEIGHT), (6, 11, 18))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 14), fill=(95, 230, 220))
    draw.text((WIDTH // 2, 300), "RIN", font=_font(150), anchor="ma", fill=(242, 251, 252))
    draw.text((WIDTH // 2, 480), "STORIES TOLD BY AN AI", font=_font(38), anchor="ma", fill=(95, 230, 220))
    options = plan.get("options") or []
    if plan.get("question") and len(options) == 2:
        font, top = _font(72), 700
        for line in _wrap(draw, plan["question"], font, WIDTH - 200):
            draw.text((WIDTH // 2, top), line, font=font, anchor="ma", fill=(242, 251, 252))
            top += 92
        top += 70
        option_font = _font(56)
        for number, option in enumerate(options, 1):
            lines = _wrap(draw, option, option_font, WIDTH - 380)[:2]
            height = 110 + 68 * (len(lines) - 1)
            draw.rounded_rectangle((110, top, WIDTH - 110, top + height), radius=14, outline=(42, 143, 138), width=4,
                                   fill=(11, 34, 41))
            draw.text((190, top + height // 2), str(number), font=_font(74), anchor="mm", fill=(240, 180, 90))
            for index, line in enumerate(lines):
                draw.text((270, top + 24 + index * 68), line, font=option_font, fill=(220, 236, 242))
            top += height + 36
        draw.text((WIDTH // 2, top + 60), "Comment 1 or 2.", font=_font(52), anchor="ma", fill=(240, 180, 90))
        draw.text((WIDTH // 2, top + 132), "The next part follows the vote.", font=_font(44), anchor="ma",
                  fill=(134, 162, 175))
    else:
        draw.text((WIDTH // 2, 860), "Follow for the next story.", font=_font(64), anchor="ma", fill=(242, 251, 252))
    image.save(path)


def caption_times(narration: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """Split a line into short captions, each shown for its share of the time by length."""
    words = narration.split()
    if not words or end <= start:
        return []
    groups, group = [], []
    for word in words:
        group.append(word)
        if len(group) >= WORDS_PER_CAPTION or (len(group) >= 2 and re.search(r"[.!?,;:]$", word)):
            groups.append(" ".join(group))
            group = []
    if group:
        if groups and len(group) == 1:
            groups[-1] += " " + group[0]
        else:
            groups.append(" ".join(group))
    total = sum(len(text) for text in groups)
    times, at = [], start
    for text in groups:
        length = (end - start) * len(text) / total
        times.append((text, round(at, 2), round(at + length, 2)))
        at += length
    return times


# ---- ffmpeg commands ----------------------------------------------------------------------

def segment_command(ffmpeg: str, clip: str, info: dict, out: str, *, narration: str | None = None,
                    narration_seconds: float = 0.0, captions: list[tuple[str, float, float]] = ()) -> tuple[list[str], float]:
    """The command for one shot's segment and how long the segment will be."""
    length = max(info["seconds"], LEAD + narration_seconds + TAIL) if narration else info["seconds"]
    hold = length - info["seconds"]
    args, count = [ffmpeg, "-y", "-v", "error", "-i", clip], 1
    bed = "[0:a]"
    if not info["audio"]:
        args += ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        bed, count = f"[{count}:a]", count + 1
    voice = None
    if narration:
        args += ["-i", narration]
        voice, count = f"[{count}:a]", count + 1
    picture = (f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
               f"fps={FPS},setsar=1,format=yuv420p")
    if hold > 0.01:
        picture += f",tpad=stop_mode=clone:stop_duration={hold:.3f}"
    filters, last = [picture + "[v0]"], "v0"
    for number, (image, shown, hidden) in enumerate(captions, 1):
        args += ["-loop", "1", "-t", f"{length:.3f}", "-i", image]
        filters.append(f"[{last}][{count}:v]overlay=0:0:enable='between(t,{shown:.2f},{hidden:.2f})'[v{number}]")
        last, count = f"v{number}", count + 1
    if voice:
        filters += [f"{bed}{_AUDIO},volume={BED_VOLUME},apad[bed]",
                    f"{voice}{_AUDIO},adelay={int(LEAD * 1000)}:all=1,apad[voice]",
                    "[bed][voice]amix=inputs=2:duration=first:normalize=0[a]"]
    else:
        filters.append(f"{bed}{_AUDIO},apad[a]")
    args += ["-filter_complex", ";".join(filters), "-map", f"[{last}]", "-map", "[a]", "-t", f"{length:.3f}", *ENCODE, out]
    return args, length


def card_command(ffmpeg: str, card: str, out: str, *, narration: str | None = None,
                 narration_seconds: float = 0.0) -> tuple[list[str], float]:
    length = max(3.0, LEAD + narration_seconds + 0.8) if narration else 3.0
    args = [ffmpeg, "-y", "-v", "error", "-loop", "1", "-t", f"{length:.3f}", "-i", card,
            "-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filters = [f"[0:v]scale={WIDTH}:{HEIGHT},fps={FPS},setsar=1,format=yuv420p[v]"]
    if narration:
        args += ["-i", narration]
        filters += [f"[1:a]{_AUDIO},apad[bed]", f"[2:a]{_AUDIO},adelay={int(LEAD * 1000)}:all=1,apad[voice]",
                    "[bed][voice]amix=inputs=2:duration=first:normalize=0[a]"]
    else:
        filters.append(f"[1:a]{_AUDIO}[a]")
    args += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]", "-t", f"{length:.3f}", *ENCODE, out]
    return args, length


# ---- the whole edit -----------------------------------------------------------------------

def build(work: Path, shots: list[dict], plan: dict, out: Path, *, tools: tuple[str, str], speak=None,
          note=lambda text: None) -> dict:
    """Edit one video. ``shots`` are {"file", "narration"} in order; ``speak(text, wav_path) -> bool``
    records Rin's voice (None, or a False return, leaves that line as captions only).

    Returns {"seconds", "narrated"}: the finished length and how many lines have her voice.
    """
    ffmpeg, ffprobe = tools
    work = Path(work)
    names, narrated, made = [], 0, []

    def voice(text: str, name: str) -> tuple[str | None, float]:
        if not (speak and text):
            return None, 0.0
        target = work / name
        try:
            if speak(text, target) and target.is_file():
                return name, wav_seconds(target)
        except Exception as error:  # noqa: BLE001 - a missing voice must not lose a paid-for video
            note(f"Rin's voice was not recorded for one line ({type(error).__name__}); it is shown as captions only.")
        return None, 0.0

    for index, shot in enumerate(shots):
        info = probe(ffprobe, Path(shot["file"]))
        text = (shot.get("narration") or "").strip()
        spoken, spoken_seconds = voice(text, f"voice_{index}.wav")
        narrated += bool(spoken)
        length = max(info["seconds"], LEAD + spoken_seconds + TAIL) if spoken else info["seconds"]
        shown_until = LEAD + spoken_seconds if spoken else length - 0.2
        captions = []
        for number, (words, shown, hidden) in enumerate(caption_times(text, LEAD if spoken else 0.2, shown_until)):
            name = f"caption_{index}_{number}.png"
            caption_image(words, work / name)
            captions.append((name, shown, hidden))
            made.append(name)
        name = f"segment_{index}.mp4"
        command, _ = segment_command(ffmpeg, str(Path(shot["file"]).resolve()), info, name, narration=spoken,
                                     narration_seconds=spoken_seconds, captions=captions)
        _run(command, work)
        names.append(name)
        made.append(name)
    end_card(work / "card.png", plan)
    asked = f"{plan['question']} Comment one or two." if plan.get("question") else "Follow for the next story."
    spoken, spoken_seconds = voice(asked, "voice_card.wav")
    command, _ = card_command(ffmpeg, "card.png", "segment_card.mp4", narration=spoken, narration_seconds=spoken_seconds)
    _run(command, work)
    names.append("segment_card.mp4")
    made += ["segment_card.mp4", "card.png", "join.txt"]
    (work / "join.txt").write_text("".join(f"file '{name}'\n" for name in names), encoding="ascii")
    partial = work / "final.part.mp4"
    _run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "join.txt", "-c", "copy",
          "-movflags", "+faststart", partial.name], work)
    seconds = probe(ffprobe, partial)["seconds"]
    partial.replace(out)
    for name in made:                      # the clips and her voice stay; the scratch pieces go
        (work / name).unlink(missing_ok=True)
    return {"seconds": seconds, "narrated": narrated}


def azure_voice(found: dict):
    """``speak(text, wav_path)`` in Rin's own voice, or None when her speech service is not set up."""
    if not (found.get("azure_key") and found.get("azure_region")):
        return None

    def speak(text: str, target: Path) -> bool:
        import azure.cognitiveservices.speech as speechsdk
        config = speechsdk.SpeechConfig(subscription=found["azure_key"], region=found["azure_region"])
        config.speech_synthesis_voice_name = found["azure_voice"]
        config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Riff48Khz16BitMonoPcm)
        result = speechsdk.SpeechSynthesizer(speech_config=config, audio_config=None).speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            return False
        Path(target).write_bytes(result.audio_data)
        return True
    return speak
