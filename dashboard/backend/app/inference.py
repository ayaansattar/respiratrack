"""Adapter for the repository's frozen streaming detector."""

from copy import copy
from math import ceil
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from streaming import HOP, SR, StreamingDetector  # noqa: E402


class ProtocolError(Exception):
    """An invalid client audio frame or session operation."""


class Model:
    def __init__(self):
        self.template = StreamingDetector()
        # Warm the feature extractor and predict_proba before accepting audio.
        self.template.push(np.zeros(SR + 5 * HOP, dtype=np.float32))
        self.template.reset()

    @property
    def episode_gap(self):
        return self.template.cfg["episode_gap_s"]

    def session(self, mode):
        detector = copy(self.template)
        detector.reset()
        return Session(detector, mode)


class Session:
    def __init__(self, detector, mode):
        self.detector = detector
        self.mode = mode
        self.reset()

    def reset(self):
        self.detector.reset()
        self.samples = 0
        self.short_chunk = False

    def _push(self, chunk):
        update = self.detector.push(chunk)
        # StreamingDetector uses only the latest event for deduplication. The
        # rolling audio, cumulative counts and episode state are independent.
        del self.detector.events[:-1]
        return update

    def push(self, data):
        if self.short_chunk:
            raise ProtocolError("A short replay frame must be followed by finish, stop or reset.")
        if not 0 < len(data) <= HOP * 4 or len(data) % 4:
            raise ProtocolError(f"Send at most {HOP} little-endian Float32 samples per frame.")
        chunk = np.frombuffer(data, dtype="<f4")
        if len(chunk) != HOP and self.mode != "replay":
            raise ProtocolError(f"Microphone frames must contain exactly {HOP} samples.")
        if not np.isfinite(chunk).all() or np.max(np.abs(chunk)) > 1:
            raise ProtocolError("Audio samples must be finite and between -1 and 1.")
        self.short_chunk = len(chunk) < HOP
        self.samples += len(chunk)
        return self._push(chunk)

    def finish(self):
        if self.mode != "replay" or not self.samples:
            raise ProtocolError("Finish requires an active replay with recorded audio.")
        # Return to the regular hop grid after a short last frame and advance
        # through one confirmation delay and an entire E4 update interval.
        alignment = -self.samples % HOP
        hops = ceil((self.detector.delay * SR + self.detector.update_n) / HOP)
        events = []
        sizes = ([alignment] if alignment else []) + [HOP] * hops
        for size in sizes:
            events.extend(self._push(np.zeros(size, dtype=np.float32))["new_events"])
        return {
            "time_s": self.samples / SR,
            "padding_s": (alignment + HOP * hops) / SR,
            "new_events": events,
            "counts": dict(self.detector.counts),
        }
