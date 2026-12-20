"""Clock-driven animation and bounded, playback-aligned mouth envelopes.

No device access: the microphone and the synthesizer never drive this clock.
All values are tracking inputs; the model's existing rig supplies the physics.
"""
from collections import deque
import math
import random
import threading
import time

PHASES = {"idle", "listening", "processing", "speaking", "sleeping"}
EXPRESSIONS = {"neutral", "attentive", "curious", "amused", "concerned", "surprised", "sleepy", "proud", "affectionate", "excited"}


def bounded(value, low, high):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Animation values must be finite")
    return max(low, min(high, value))


class Motion:
    def __init__(self, *, clock=time.monotonic, seed=None):
        self.clock = clock
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.phase = "idle"
        self.phase_time = self.clock()
        self.expression = "neutral"
        self.expression_until = 0.0
        self.expression_priority_until = 0.0
        self.frames = deque(maxlen=240)  # at most 2.4 seconds, never audio samples
        self.last = self.clock()
        self.origin = self.last
        self.blink_at = self.last + self.rng.uniform(2.5, 5.5)
        self.blink_start = None
        self.gaze_at = self.last
        self.gaze = (0.0, 0.0)
        self.values = {}
        self.gesture = None
        self.gesture_at = 0.0
        self.gesture_priority_until = 0.0
        self.eye_rest = 0.92
        self.mouth_gain = 1.0
        # True while she is up and about although the voice session is only waiting for its wake word.
        self.roaming = False

    def configure_model(self, name):
        with self.lock:
            # Hiyori's bundled VTS mappings amplify eye open by 1.9 and mouth
            # open by 2.3. Other models use conventional tracking input ranges.
            hiyori = str(name).lower() in {"hiyori", "hiyori_a"}
            self.eye_rest = 0.60 if hiyori else 0.92
            self.mouth_gain = 0.40 if hiyori else 1.0

    def set_phase(self, phase):
        if phase not in PHASES:
            raise ValueError("Unknown avatar phase")
        with self.lock:
            if phase != self.phase:
                self.phase, self.phase_time = phase, self.clock()

    def set_expression(self, name, duration=6, *, manual=True):
        if name not in EXPRESSIONS:
            raise ValueError("Unknown avatar expression")
        with self.lock:
            if not manual and self.clock() < self.expression_priority_until:
                return
            self.expression = name
            self.expression_until = self.clock() + bounded(duration, 0.1, 30)
            if manual:
                self.expression_priority_until = self.expression_until

    def set_gesture(self, name, *, manual=True):
        if name not in {"nod", "shake", "tilt"}:
            raise ValueError("Unknown avatar gesture")
        with self.lock:
            if not manual and self.clock() < self.gesture_priority_until:
                return
            self.gesture, self.gesture_at = name, self.clock()
            if manual:
                self.gesture_priority_until = self.gesture_at + 1.5

    def audio(self, frames):
        now = self.clock()
        clean = []
        for t, opened, form in frames[:20]:
            t = bounded(t, now - 10, now + 10)
            if now - 0.12 <= t <= now + 2:
                clean.append((t, bounded(opened, 0, 1), bounded(form, -1, 1)))
        with self.lock:
            self.frames.extend(clean)

    def cancel_audio(self):
        with self.lock:
            self.frames.clear()
            self.values["MouthOpen"] = 0.0
            self.values["VoiceVolume"] = 0.0
            self.values["VoiceVolumePlusMouthOpen"] = 0.0

    def sample(self):
        with self.lock:
            return self._sample()

    def status(self):
        with self.lock:
            now = self.clock()
            return {"phase": self.phase, "expression": self.expression if now < self.expression_until else "neutral",
                    "gesture": self.gesture if now - self.gesture_at < 1.5 else None,
                    "mouth_open": self.values.get("MouthOpen", 0.0),
                    "audio_buffer_frames": len(self.frames)}

    def _sample(self):
        now = self.clock()
        dt = max(0.0, min(0.1, now - self.last))
        self.last = now
        t = now - self.origin
        # Phase heartbeats expire if the voice runtime crashes or disappears.
        if now - self.phase_time >= 45:
            self.phase, self.phase_time = "idle", now
        phase = "idle" if self.phase == "sleeping" and self.roaming else self.phase
        expression = self.expression if now < self.expression_until else "neutral"
        while self.frames and self.frames[0][0] < now - 0.08:
            self.frames.popleft()
        mouth, form = 0.0, 0.0
        for stamp, opened, shape in self.frames:
            if stamp > now:
                break
            mouth, form = opened, shape
        speaking = mouth > 0.01
        if now >= self.gaze_at:
            extent = 0.06 if phase == "listening" else 0.25
            self.gaze = (self.rng.uniform(-extent, extent), self.rng.uniform(-0.10, 0.10))
            self.gaze_at = now + self.rng.uniform(2.0, 5.0)
        if self.blink_start is None and now >= self.blink_at:
            self.blink_start = now
        blink = 0.0
        if self.blink_start is not None:
            elapsed = now - self.blink_start
            if elapsed >= 0.20:
                self.blink_start = None
                self.blink_at = now + self.rng.uniform(2.5, 6.2)
            else:
                # Fast close, slower open; no sawtooth changes at the endpoints.
                blink = math.sin(math.pi * elapsed / 0.20) ** 1.5
        eyes = self.eye_rest
        smile, brow = 0.52, 0.50
        tilt, pitch, yaw = 0.0, 0.0, 0.0
        if phase == "listening":
            pitch, tilt, brow = -1.4, 1.8, 0.52
        elif phase == "processing":
            yaw, pitch, tilt = 3.0, 1.2, -2.2
        elif phase == "sleeping":
            eyes, pitch = 0.13, -4.0
        if expression in {"amused", "proud", "affectionate", "excited"}:
            smile, eyes, brow = 0.80, self.eye_rest * 0.90, 0.53
        elif expression == "curious":
            tilt, brow = 4.0, 0.61
        elif expression == "concerned":
            smile, brow, pitch = 0.30, 0.40, -1.5
        elif expression == "surprised":
            eyes, brow = min(1.0, self.eye_rest * 1.22), 0.72
        elif expression == "attentive":
            pitch, brow = -1.0, 0.55
        elif expression == "sleepy":
            eyes, pitch = self.eye_rest * .45, -3.0
        if self.gesture:
            age = now - self.gesture_at
            if age >= 1.5:
                self.gesture = None
            else:
                pulse = math.sin(age * math.pi / 1.5) ** 2
                if self.gesture == "nod":
                    pitch += 5 * math.sin(age * 9) * pulse
                elif self.gesture == "shake":
                    yaw += 7 * math.sin(age * 10) * pulse
                else:
                    tilt += 7 * pulse
        energy = 1.4 if speaking else (0.55 if phase == "sleeping" else 1.0)
        targets = {
            "FaceAngleX": yaw + energy * (1.7 * math.sin(t * 0.57) + 0.65 * math.sin(t * 1.31)),
            "FaceAngleY": pitch + energy * (0.9 * math.sin(t * 0.81) + 0.35 * math.sin(t * 1.9)),
            "FaceAngleZ": tilt + energy * 1.1 * math.sin(t * 0.43),
            "FacePositionX": 0.10 * math.sin(t * 0.41),
            "FacePositionY": 0.10 * math.sin(t * 1.45),
            "EyeOpenLeft": eyes * (1 - blink), "EyeOpenRight": eyes * (1 - blink),
            "EyeLeftX": self.gaze[0], "EyeRightX": self.gaze[0],
            "EyeLeftY": self.gaze[1], "EyeRightY": self.gaze[1],
            "MouthOpen": mouth * self.mouth_gain, "MouthSmile": max(0.02, min(0.85, smile + form * 0.16)),
            "BrowLeftY": brow, "BrowRightY": brow, "Brows": brow,
            "FaceAngry": 0.0, "VoiceVolume": mouth,
            "VoiceVolumePlusMouthOpen": mouth,
            "VoiceFrequency": 0.5 + 0.35 * form,
            "VoiceFrequencyPlusMouthSmile": 0.5 + 0.35 * form,
        }
        for name, target in targets.items():
            tau = 0.035 if name.startswith(("Mouth", "Voice", "EyeOpen")) else 0.22
            current = self.values.get(name, target)
            self.values[name] = current + (target - current) * (1 - math.exp(-dt / tau))
        # Silence closes promptly instead of leaving a fading vowel on a stale event.
        if not self.frames:
            for name in ("MouthOpen", "VoiceVolume", "VoiceVolumePlusMouthOpen"):
                self.values[name] = 0.0
        return dict(self.values)
