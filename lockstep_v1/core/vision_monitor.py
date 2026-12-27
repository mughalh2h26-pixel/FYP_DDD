# lockstep/vision_monitor.py
"""
Turns per-frame face features and per-window LSTM outputs into *evidence* for
the Sanity Gate.

Two kinds of evidence, deliberately kept separate:

1. DETERMINISTIC (owned by us, safe to base an alarm on)
     closed_s    how long the eyes have been continuously closed, measured
                 against THIS driver's own open-eye EAR (not a global 0.22)
     face_lost_s how long since a face was seen
     perclos     fraction of the last 60 s with eyes closed (personal)

2. SOFT (the LSTM, can raise suspicion, can never clear an alarm)
     severe_votes   how many of the last N windows said "severe" with enough
                    confidence (smoothing: one noisy window does nothing)
     yawns_5min     yawns detected in the last 5 minutes
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

SEVERE_CLASS = 2
YAWN_CLASS = 3


@dataclass
class VisionConfig:
    # personal baseline
    calib_frames: int = 150              # ~5 s of valid frames at 30 fps
    baseline_pct: float = 85.0
    baseline_min: float = 0.18           # outside this range => bad camera / glasses / pose
    baseline_max: float = 0.45
    closed_frac: float = 0.55            # closed if EAR < closed_frac * baseline
    closed_floor: float = 0.09
    closed_cap: float = 0.24
    reopen_frames: int = 2               # debounce: eyes must be open this many frames to end a closure
    # validity
    face_lost_invalid_s: float = 1.5
    # smoothing of LSTM output
    vote_window: int = 5
    vote_min_conf: float = 0.60
    yawn_min_conf: float = 0.60
    yawn_refractory_s: float = 6.0
    perclos_window_s: float = 60.0
    perclos_min_s: float = 20.0


@dataclass
class VisionEvidence:
    valid: bool
    reason: str = 'ok'
    calibrating: bool = False
    face_lost_s: float = 0.0
    closed_s: float = 0.0
    perclos: float = 0.0
    severe_votes: int = 0
    vote_n: int = 0
    yawns_5min: int = 0
    baseline_ear: Optional[float] = None
    closed_thresh: Optional[float] = None
    ml_label: Optional[int] = None
    ml_conf: Optional[float] = None


class VisionMonitor:
    def __init__(self, cfg: Optional[VisionConfig] = None, baseline_ear: Optional[float] = None):
        self.cfg = cfg or VisionConfig()
        self._calib = []
        self.baseline: Optional[float] = baseline_ear      # may be restored from the last trip
        self._bad_baseline = False
        self._last_face_t: Optional[float] = None
        self._closed_since: Optional[float] = None
        self._open_run = 0
        self._samples = deque()                            # (t, closed) for PERCLOS
        self._votes = deque(maxlen=self.cfg.vote_window)
        self._yawns = deque()
        self._last_yawn_t = -1e9
        self._ml = (None, None)
        self.last_t: Optional[float] = None

    # --------------------------------------------------------------
    @property
    def closed_thresh(self) -> Optional[float]:
        if self.baseline is None:
            return None
        c = self.cfg
        return float(np.clip(c.closed_frac * self.baseline, c.closed_floor, c.closed_cap))

    def on_frame(self, now: float, ear: Optional[float]):
        """Call once per camera frame. ear=None means no face this frame."""
        c = self.cfg
        self.last_t = now
        if ear is None:
            return
        self._last_face_t = now

        if self.baseline is None:
            self._calib.append(ear)
            if len(self._calib) >= c.calib_frames:
                b = float(np.percentile(self._calib, c.baseline_pct))
                if c.baseline_min <= b <= c.baseline_max:
                    self.baseline, self._bad_baseline = b, False
                else:
                    self._bad_baseline = True
                    self._calib = []                   # try again
            return

        closed = ear < self.closed_thresh
        if closed:
            self._open_run = 0
            if self._closed_since is None:
                self._closed_since = now
        else:
            self._open_run += 1
            if self._open_run >= c.reopen_frames:
                self._closed_since = None
        self._samples.append((now, 1.0 if closed else 0.0))
        while self._samples and now - self._samples[0][0] > c.perclos_window_s:
            self._samples.popleft()

    def on_prediction(self, now: float, probs):
        """Call whenever the LSTM produces a new window prediction."""
        c = self.cfg
        probs = np.asarray(probs, dtype=float)
        label, conf = int(probs.argmax()), float(probs.max())
        self._ml = (label, conf)
        self._votes.append(1 if (label == SEVERE_CLASS and conf >= c.vote_min_conf) else 0)
        if (label == YAWN_CLASS and conf >= c.yawn_min_conf
                and now - self._last_yawn_t >= c.yawn_refractory_s):
            self._yawns.append(now)
            self._last_yawn_t = now

    def reset_votes(self):
        self._votes.clear()

    # --------------------------------------------------------------
    def evidence(self, now: float) -> VisionEvidence:
        c = self.cfg
        while self._yawns and now - self._yawns[0] > 300.0:
            self._yawns.popleft()
        face_lost = float('inf') if self._last_face_t is None else now - self._last_face_t
        base = dict(baseline_ear=self.baseline, closed_thresh=self.closed_thresh,
                    ml_label=self._ml[0], ml_conf=self._ml[1])

        if self.baseline is None:
            reason = 'bad_baseline' if self._bad_baseline else 'calibrating'
            return VisionEvidence(False, reason, calibrating=not self._bad_baseline,
                                  face_lost_s=face_lost if face_lost != float('inf') else 0.0, **base)
        if face_lost > c.face_lost_invalid_s:
            return VisionEvidence(False, 'face_lost', face_lost_s=face_lost, **base)

        closed_s = 0.0 if self._closed_since is None else max(0.0, now - self._closed_since)
        perclos = 0.0
        if self._samples and (self._samples[-1][0] - self._samples[0][0]) >= c.perclos_min_s:
            perclos = float(np.mean([x[1] for x in self._samples]))
        return VisionEvidence(
            True, 'ok', face_lost_s=face_lost, closed_s=closed_s, perclos=perclos,
            severe_votes=int(sum(self._votes)), vote_n=len(self._votes),
            yawns_5min=len(self._yawns), **base)
