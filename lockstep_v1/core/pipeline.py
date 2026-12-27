# pipeline.py
"""
Time-based pipeline. Works at any frame rate >= ~4 fps by resampling the
feature buffer onto a fixed 30-step grid over a 1.0 s window.

The LSTM was trained on (30, 10) windows at 30 fps = 1.0 s span. We always
feed it 30 samples spanning the last 1.0 s regardless of camera FPS.

Frame-rate change vs the previous pipeline:
  * window is time, not frames
  * resample = np.interp over [t_last - 1.0, t_last] on 30 points
  * MIN_FPS dropped from 24 to 4
  * step is time-based (default 0.5 s), not frame count
  * no stale frames bridged across a gap (buffer clears on face loss)
"""
import collections
import numpy as np

from ble_packet import StreamHealth
from sanity_gate import SanityGate
from steering_activity import SteeringActivity
from vision_monitor import VisionMonitor

WINDOW_S = 1.0
WINDOW_N = 30
STEP_S = 0.5
MIN_FPS = 4.0
SPEED_STALE_S = 3.0


class LockStepPipeline:
    def __init__(self, classifier, extractor, gate=None, vision=None,
                 steering=None, window_s=WINDOW_S, window_n=WINDOW_N, step_s=STEP_S):
        self.classifier = classifier
        self.extractor = extractor
        self.gate = gate or SanityGate()
        self.vision = vision or VisionMonitor()
        self.steering = steering or SteeringActivity()
        self.health = StreamHealth()
        self.sim_frames = 0        # failsafe/simulated (ver != 0x00) frames seen
        self.batt_pct = None       # last Dot pack % (None = unknown / not wired)
        self.window_s = window_s
        self.window_n = window_n
        self.step_s = step_s
        self._fbuf = collections.deque()          # (t, feats) pairs
        self._last_pred_t = -1e9
        self._frame_ts = collections.deque(maxlen=30)
        self._speed = (None, -1e9)

    # ---- inputs ----
    def on_frame(self, now, lm, w, h):
        feats = self.extractor.update(lm, w, h)
        ear = None if feats is None else feats[0]
        self.on_features(now, feats, ear)

    def on_features(self, now, feats, ear):
        self._frame_ts.append(now)
        self.vision.on_frame(now, ear)

        if feats is None:
            self._fbuf.clear()                     # never bridge gaps with stale frames
            return
        if not self.extractor.warm:
            return

        self._fbuf.append((now, feats))
        cutoff = now - self.window_s
        while self._fbuf and self._fbuf[0][0] < cutoff:
            self._fbuf.popleft()

        if now - self._last_pred_t < self.step_s:
            return
        if self.fps() < MIN_FPS:
            self.vision.reset_votes()
            return
        if len(self._fbuf) < 2:
            return
        if self._fbuf[-1][0] - self._fbuf[0][0] < self.window_s * 0.9:
            return

        window = self._resample()
        if window is None:
            return

        self._last_pred_t = now
        pred = self.classifier.predict(window)
        self.vision.on_prediction(now, pred['probs'])

    def _resample(self):
        ts = np.array([t for t, _ in self._fbuf], dtype=np.float64)
        feats = np.array([f for _, f in self._fbuf], dtype=np.float32)
        t_end = ts[-1]
        t_start = t_end - self.window_s
        if ts[0] > t_start + 1e-3:
            return None
        grid = np.linspace(t_start, t_end, self.window_n)
        out = np.empty((self.window_n, 10), dtype=np.float32)
        for j in range(10):
            out[:, j] = np.interp(grid, ts, feats[:, j])
        return out

    def on_imu_packet(self, buf, now):
        s = self.health.parse(buf, now)
        if s is None:
            return
        self.batt_pct = s.batt_pct          # pack % is real even in failsafe mode
        if s.ver != 0x00:
            # Failsafe/simulated frame (no MPU): the Dot streams a constant
            # {0,0,8192,0,0,0}, which would otherwise look like a perfectly still
            # wheel and could push the gate toward a false microsleep. Do NOT feed
            # it to the steering filter -- letting the steering state go stale makes
            # the gate take its lost-sensor path instead.
            self.sim_frames += 1
            return
        self.steering.update(s)

    def on_speed(self, now, kph):
        self._speed = (kph, now)

    def fps(self):
        if len(self._frame_ts) < 5:
            return 0.0
        return (len(self._frame_ts) - 1) / max(self._frame_ts[-1] - self._frame_ts[0], 1e-6)

    def tick(self, now):
        kph, t = self._speed
        speed = kph if now - t <= SPEED_STALE_S else None
        return self.gate.update(now, self.vision.evidence(now),
                                self.steering.snapshot(now), speed)
