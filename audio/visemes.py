"""Bounded Azure mouth-shape metadata, attached to trimmed WAV timelines.

This cache contains only phoneme IDs and timestamps. It does not retain text
or audio. Converted/unknown clips fall back to their actual playback envelope.
"""
from bisect import bisect_right
from collections import OrderedDict
import threading

_lock = threading.Lock()
_clips = OrderedDict()
MAX_CLIPS = 128


def remember(path, events, removed_lead_s=0.0):
    shifted = tuple(sorted((max(0.0, float(t) - removed_lead_s), int(v)) for t, v in events[:4096]))
    with _lock:
        _clips[str(path)] = shifted
        _clips.move_to_end(str(path))
        while len(_clips) > MAX_CLIPS:
            _clips.popitem(last=False)


def get(path):
    with _lock:
        return _clips.get(str(path), ())


def forget(path):
    with _lock:
        _clips.pop(str(path), None)


# Azure's 22 viseme groups: paired bilabials stay closed, rounded vowels
# narrow the mouth, and open vowels have a larger opening. These are hints
# blended with the audible envelope, never a claim of a full 3D viseme rig.
_SHAPES = {
    0: (0.0, 0.0), 1: (0.75, 0.0), 2: (0.90, -0.15), 3: (0.60, -0.8),
    4: (0.55, 0.65), 5: (0.55, 0.1), 6: (0.30, 0.9), 7: (0.30, -0.9),
    8: (0.45, -0.7), 9: (0.65, 0.45), 10: (0.65, -0.5), 11: (0.60, 0.6),
    12: (0.30, 0.1), 13: (0.30, -0.1), 14: (0.25, 0.25), 15: (0.20, 0.65),
    16: (0.25, -0.3), 17: (0.20, 0.2), 18: (0.15, 0.3), 19: (0.20, 0.2),
    20: (0.35, 0.0), 21: (0.0, 0.0),
}


def shape_at(events, seconds):
    index = bisect_right(events, (seconds, 1000)) - 1
    return _SHAPES.get(events[index][1]) if index >= 0 else None
