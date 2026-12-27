# lockstep/steering_activity.py
"""
Turns raw IMU samples from the wheel-mounted Dot into *steering activity*.

Why gravity is not a nuisance here
----------------------------------
The Dot rotates with the wheel. The wheel axis is tilted from vertical, so as
the wheel turns, the direction of gravity *as seen by the accelerometer* rotates
in the wheel plane. That gives an ABSOLUTE wheel angle that never drifts, while
the gyro gives a smooth short-term rate that road shake cannot corrupt much.
A complementary filter combines them:

    theta = theta + gyro_rate * dt                  (smooth, drifts slowly)
    theta = theta + k * (theta_from_gravity - theta) (slow pull toward truth)

The pull from gravity is switched OFF whenever the accelerometer cannot be
trusted: |a| differs from 1 g (bump, braking, cornering), the wheel is turning
fast (centripetal error, the Dot is ~15 cm off axis), or the ESP32 reported
high vibration.

What it outputs (see SteeringState)
-----------------------------------
quiet_s        seconds since the wheel last moved by >= move_deg
srr_per_min    steering reversal rate (gap method, move_deg)
moves_per_min  number of >= move_deg movements per minute
angle_std_deg  std of the wheel angle over 30 s (SDST in the literature)
jerk_age_s     seconds since "big, fast correction after a long quiet spell"
engaged        True if there is deliberate steering right now
entropy_norm   Nakayama-style steering entropy, 0..1 (LOG ONLY for now)

Everything here is physical signal processing. No machine learning.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ble_packet import ImuSample


@dataclass
class SteeringConfig:
    # --- trust in accelerometer angle ---
    g_tol: float = 0.12               # |a| must be within 1 +- g_tol
    complementary_tau_s: float = 2.5  # time constant of the accel pull (rate-independent)
    max_rate_for_accel: float = 40.0  # deg/s; faster than this, ignore accel angle
    min_plane_g: float = 0.35         # gravity component inside wheel plane must be this big
    # --- bump rejection ---
    bump_g: float = 0.35              # |a| - 1 deviation that marks a bump
    bump_vib_g: float = 0.15          # ESP32 HF vibration RMS that marks a bump
    bump_hold_s: float = 0.4
    # --- movement definition (MOST IMPORTANT NUMBERS TO TUNE ON REAL DRIVES) ---
    move_deg: float = 1.5             # smallest wheel movement that counts as a correction
    big_deg: float = 8.0              # "big correction"
    big_max_dur_s: float = 1.5        # ...completed within this time
    quiet_before_big_s: float = 8.0   # ...after at least this much stillness
    # --- engagement (deliberate steering) ---
    engagement_window_s: float = 8.0
    engagement_min_events: int = 2
    engagement_min_amp: float = 2.5
    engagement_min_moves: int = 4
    # --- windows ---
    srr_window_s: float = 60.0
    std_window_s: float = 30.0
    # --- stream handling ---
    warmup_s: float = 3.0
    max_dt_s: float = 0.5             # bigger gap => restart (never claim quiet across a gap)
    stale_after_s: float = 1.0
    # --- axis calibration ---
    axis_min_rate_dps: float = 15.0
    axis_min_samples: int = 60
    axis_min_conf: float = 0.80
    # --- fallback when axis is not calibrated yet ---
    norm_active_dps: float = 6.0
    # --- "is the car moving" proxy from vibration ---
    moving_vib_g: float = 0.010


@dataclass
class SteeringState:
    valid: bool
    reason: str = 'ok'                # why not valid / extra info
    mode: str = 'none'                # 'fused' | 'norm' | 'none'
    angle_deg: Optional[float] = None
    rate_dps: Optional[float] = None
    quiet_s: float = 0.0
    srr_per_min: Optional[float] = None
    moves_per_min: Optional[float] = None
    angle_std_deg: Optional[float] = None
    entropy_norm: Optional[float] = None
    jerk_age_s: Optional[float] = None
    engaged: bool = False
    bump: bool = False
    vib_g: float = 0.0
    moving_proxy: bool = False
    axis_ready: bool = False
    link_age_s: float = 0.0


# ----------------------------------------------------------------------
class AxisCalibrator:
    """Finds the wheel rotation axis in the Dot's body frame from the gyro.

    While the wheel turns, gyro vectors point along +-axis. The dominant
    direction (principal eigenvector of the magnitude-weighted covariance) is
    the axis. Road shake adds random directions that average out.
    """

    def __init__(self, cfg: SteeringConfig):
        self.cfg = cfg
        self.S = np.zeros((3, 3))
        self.n = 0
        self.axis: Optional[np.ndarray] = None
        self.conf = 0.0

    def feed(self, w: np.ndarray):
        if self.axis is not None:
            return
        m = float(np.linalg.norm(w))
        if m < self.cfg.axis_min_rate_dps:
            return
        self.S += np.outer(w, w) / m
        self.n += 1
        if self.n >= self.cfg.axis_min_samples and self.n % 10 == 0:
            evals, evecs = np.linalg.eigh(self.S)
            conf = float(evals[-1] / max(evals.sum(), 1e-9))
            if conf >= self.cfg.axis_min_conf:
                ax = evecs[:, -1]
                if ax[int(np.argmax(np.abs(ax)))] < 0:
                    ax = -ax
                self.axis, self.conf = ax / np.linalg.norm(ax), conf

    def load(self, axis):
        self.axis = np.asarray(axis, dtype=float)
        self.axis /= np.linalg.norm(self.axis)
        self.conf = 1.0

    def basis(self):
        a = self.axis
        ref = np.zeros(3)
        ref[int(np.argmin(np.abs(a)))] = 1.0
        u = np.cross(a, ref)
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        return u, v                      # (u, v, a) is right-handed


class GyroBias:
    """Estimates gyro zero-offset at boot (wheel still) and tracks it slowly."""

    def __init__(self):
        self.b = np.zeros(3)
        self.ready = False
        self._buf = []
        self._still = 0

    def update(self, w_raw: np.ndarray, trusted: bool):
        if not self.ready:
            self._buf.append(w_raw)
            if len(self._buf) >= 40:
                arr = np.asarray(self._buf[-40:])
                if arr.std(axis=0).max() < 2.0:
                    self.b, self.ready = arr.mean(axis=0), True
                elif len(self._buf) >= 200:        # never still: use median as best guess
                    self.b, self.ready = np.median(np.asarray(self._buf), axis=0), True
            return
        if trusted and np.linalg.norm(w_raw - self.b) < 1.5:
            self._still += 1
            if self._still > 20:
                self.b = self.b + 0.01 * (w_raw - self.b)
        else:
            self._still = 0


class NakayamaEntropy:
    """Steering entropy (Nakayama et al., 1999), normalised to 0..1.

    Idea: predict the next steering angle from the previous three with a
    second-order extrapolation. If the driver steers smoothly the prediction
    error is tiny; if steering is jerky / unpredictable the error grows. The
    errors are put into 9 bins whose width alpha comes from a baseline period,
    and the Shannon entropy of the bin counts is the result. Higher = less
    predictable steering. We compute it for the LOG so you can test whether it
    helps on your own data; the gate does not depend on it.
    """

    EDGES = np.array([-5, -2.5, -1, -0.5, 0.5, 1, 2.5, 5], dtype=float)

    def __init__(self, dt=0.2, window_s=30.0, baseline_s=120.0):
        self.dt = dt
        self.hist = deque(maxlen=4)
        self.errs = deque(maxlen=int(window_s / dt))
        self.baseline_n = int(baseline_s / dt)
        self.base = []
        self.alpha: Optional[float] = None
        self._next_t: Optional[float] = None

    def push(self, t: float, theta: float):
        if self._next_t is None:
            self._next_t = t
        ticks = 0
        while t >= self._next_t and ticks < 50:
            self._tick(theta)
            self._next_t += self.dt
            ticks += 1
        if ticks >= 50:
            self._next_t = t + self.dt

    def _tick(self, theta: float):
        self.hist.append(theta)
        if len(self.hist) < 4:
            return
        a, b, c, d = self.hist           # theta(n-3) .. theta(n)
        pred = c + (c - b) + 0.5 * ((c - b) - (b - a))
        e = d - pred
        self.errs.append(e)
        if self.alpha is None:
            self.base.append(abs(e))
            if len(self.base) >= self.baseline_n:
                self.alpha = max(0.05, float(np.percentile(self.base, 90)))

    def value(self) -> Optional[float]:
        if self.alpha is None or len(self.errs) < 50:
            return None
        idx = np.digitize(np.asarray(self.errs), self.EDGES * self.alpha)
        p = np.bincount(idx, minlength=9) / len(self.errs)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum() / math.log(9))


# ----------------------------------------------------------------------
class SteeringActivity:
    def __init__(self, cfg: Optional[SteeringConfig] = None):
        self.cfg = cfg or SteeringConfig()
        self.axis_cal = AxisCalibrator(self.cfg)
        self.bias = GyroBias()
        self.entropy = NakayamaEntropy()
        self._last_host: Optional[float] = None
        self._t: Optional[float] = None
        self._vib_ema = 0.0
        self._bump_until = -1.0
        self._restart_pending = True
        self._reset_motion(None)

    # ---- persistence of the axis between trips (same mounting) ----
    def axis_to_list(self):
        return None if self.axis_cal.axis is None else [float(x) for x in self.axis_cal.axis]

    def load_axis(self, axis):
        self.axis_cal.load(axis)

    # ---- internal state reset (gap, reboot) ----
    def _reset_motion(self, t):
        self._started = t
        self._theta: Optional[float] = None
        self._psi_prev: Optional[float] = None
        self._psi_unw = 0.0
        self._psi0: Optional[float] = None
        self._anchor: Optional[float] = None
        self._last_move_t = t
        self._moves = deque()
        self._events = deque()           # (t, amplitude) of completed reversals
        self._rev_t = deque()
        self._rev = dict(dir=0, lo=None, lo_t=None, hi=None, hi_t=None,
                         turn=None, ext=None)
        self._angles = deque()
        self._burst = None
        self._was_bump = False
        self._resync = 0
        self._last_jerk_t: Optional[float] = None
        self._rate = 0.0
        self._mode = 'none'
        self._bump = False
        self.entropy = NakayamaEntropy()

    # ------------------------------------------------------------------
    def update(self, s: ImuSample) -> SteeringState:
        c = self.cfg
        t = s.t_dev
        self._last_host = s.t_host
        if self._t is not None:
            dt = t - self._t
            if dt <= 0 or dt > c.max_dt_s:
                self._reset_motion(t)            # gap/reboot: never claim stillness across it
                dt = 0.0
        else:
            self._reset_motion(t)
            dt = 0.0
        if self._started is None:
            self._started = t
            self._last_move_t = t
        self._t = t

        a = np.array([s.ax, s.ay, s.az])
        w_raw = np.array([s.gx, s.gy, s.gz])
        a_mag = float(np.linalg.norm(a))

        # vibration / moving proxy and bump detection
        self._vib_ema += (1.0 - math.exp(-dt / 2.0)) * (s.vib_g - self._vib_ema) if dt > 0 else 0.0
        is_bump = abs(a_mag - 1.0) > c.bump_g or s.vib_g > c.bump_vib_g
        if is_bump:
            self._bump_until = t + c.bump_hold_s
        self._bump = t < self._bump_until

        self.bias.update(w_raw, trusted=not self._bump)
        w = w_raw - self.bias.b
        if not self._bump:
            self.axis_cal.feed(w)

        if dt > 0 and self.bias.ready:
            if self.axis_cal.axis is not None:
                self._update_fused(t, dt, a, a_mag, w)
            else:
                self._update_norm(t, w)
        return self._state(t, s.t_host)

    # ------------------------------------------------------------------
    def _update_norm(self, t, w):
        """Axis unknown: use gyro magnitude only (no angle, no reversal rate)."""
        self._mode = 'norm'
        rate = float(np.linalg.norm(w))
        self._rate = rate
        if rate > self.cfg.norm_active_dps and not self._bump:
            self._last_move_t = t
            self._moves.append(t)

    def _update_fused(self, t, dt, a, a_mag, w):
        c = self.cfg
        axis = self.axis_cal.axis
        u, v = self.axis_cal.basis()
        self._mode = 'fused'
        rate = float(np.dot(w, axis))
        self._rate = rate

        fp = a - np.dot(a, axis) * axis
        plane_g = float(np.linalg.norm(fp))
        psi = math.degrees(math.atan2(float(np.dot(fp, v)), float(np.dot(fp, u)))) if plane_g > 1e-6 else None

        if self._theta is None:
            # reference angle must be taken while the wheel is nearly still, otherwise centripetal
            # force contaminates the gravity direction and leaves a permanent offset
            if (psi is None or plane_g < c.min_plane_g or self._bump
                    or abs(rate) > c.max_rate_for_accel / 4.0 or abs(a_mag - 1.0) > c.g_tol):
                return
            self._theta, self._psi_prev, self._psi_unw, self._psi0 = 0.0, psi, psi, psi
            self._anchor = 0.0
            self._rev.update(lo=0.0, lo_t=t, hi=0.0, hi_t=t)
            return

        if self._bump:
            # hold the angle; do not integrate shaken gyro, do not trust accel
            self._was_bump = True       # psi is NOT tracked during the hold (bump makes it garbage);
            return                      # the first sample after the hold re-references to the pre-bump psi
        if self._was_bump:                    # bump just ended: any wheel movement during the
            self._was_bump, self._resync = False, 4   # hold was not integrated, so re-sync fast to gravity

        theta = self._theta + rate * dt                       # gyro prediction
        trust = (abs(a_mag - 1.0) < c.g_tol and abs(rate) < c.max_rate_for_accel
                 and plane_g >= c.min_plane_g and psi is not None)
        if psi is not None:
            d = (psi - self._psi_prev + 180.0) % 360.0 - 180.0
            self._psi_prev, self._psi_unw = psi, self._psi_unw + d
        if trust:
            theta_acc = -(self._psi_unw - self._psi0)          # rotating body => gravity rotates the other way
            err = theta_acc - theta
            if self._resync > 0 and abs(err) > 40.0:
                err = 0.0               # implausible after a 0.4 s hold: do not trust it
            fast = self._resync > 0 and abs(err) > 6.0     # only a real lag is corrected fast; small errors
            gain = 1.0 - math.exp(-dt / c.complementary_tau_s)   # rate-independent pull toward gravity
            theta += (0.5 if fast else gain) * err          # are sensor noise and must not look like movement
        if self._resync > 0:
            self._resync -= 1
        self._theta = theta
        self._motion(t, theta)

        self._angles.append((t, theta))
        while self._angles and t - self._angles[0][0] > c.std_window_s:
            self._angles.popleft()
        self.entropy.push(t, theta)

    # ------------------------------------------------------------------
    def _motion(self, t, theta):
        c, d = self.cfg, self._rev
        # 1) anchor movements -> "the wheel moved by >= move_deg"
        if abs(theta - self._anchor) >= c.move_deg:
            gap = t - self._last_move_t
            if gap >= c.quiet_before_big_s and self._burst is None:
                self._burst = (t, self._anchor)
            self._anchor = theta
            self._last_move_t = t
            self._moves.append(t)
        if self._burst is not None:
            t0, th0 = self._burst
            if abs(theta - th0) >= c.big_deg:
                self._last_jerk_t = t
                self._burst = None
            elif t - t0 > c.big_max_dur_s:
                self._burst = None

        # 2) reversal detector (gap method)
        dlt = c.move_deg
        if d['dir'] == 0:
            if theta < d['lo']:
                d['lo'], d['lo_t'] = theta, t
            if theta > d['hi']:
                d['hi'], d['hi_t'] = theta, t
            if theta - d['lo'] >= dlt:
                d.update(dir=1, turn=d['lo'], ext=theta)
            elif d['hi'] - theta >= dlt:
                d.update(dir=-1, turn=d['hi'], ext=theta)
        elif d['dir'] == 1:
            if theta >= d['ext']:
                d['ext'] = theta
            elif d['ext'] - theta >= dlt:
                self._segment(t, abs(d['ext'] - d['turn']))
                d.update(dir=-1, turn=d['ext'], ext=theta)
        else:
            if theta <= d['ext']:
                d['ext'] = theta
            elif theta - d['ext'] >= dlt:
                self._segment(t, abs(d['ext'] - d['turn']))
                d.update(dir=1, turn=d['ext'], ext=theta)

    def _segment(self, t, amp):
        self._events.append((t, amp))
        self._rev_t.append(t)

    # ------------------------------------------------------------------
    def _prune(self, t):
        c = self.cfg
        for dq in (self._moves, self._rev_t):
            while dq and t - dq[0] > c.srr_window_s:
                dq.popleft()
        while self._events and t - self._events[0][0] > c.srr_window_s:
            self._events.popleft()

    def _state(self, t, t_host) -> SteeringState:
        c = self.cfg
        link_age = 0.0
        if self._started is None or not self.bias.ready:
            return SteeringState(False, 'calibrating', link_age_s=link_age)
        if t - self._started < c.warmup_s:
            return SteeringState(False, 'warmup', link_age_s=link_age)
        if self._mode == 'fused' and self._theta is None:
            return SteeringState(False, 'angle_init', link_age_s=link_age)
        self._prune(t)
        elapsed = min(c.srr_window_s, t - self._started)
        srr = (len(self._rev_t) * 60.0 / elapsed) if (elapsed >= 15.0 and self._mode == 'fused') else None
        mpm = (len(self._moves) * 60.0 / elapsed) if elapsed >= 15.0 else None
        std = None
        if self._mode == 'fused' and len(self._angles) > 20:
            std = float(np.std([x[1] for x in self._angles]))
        engaged = False
        if self._mode == 'fused':
            ev = sum(1 for (te, amp) in self._events
                     if t - te <= c.engagement_window_s and amp >= c.engagement_min_amp)
            mv = sum(1 for tm in self._moves if t - tm <= c.engagement_window_s)
            engaged = (ev >= c.engagement_min_events) or (mv >= c.engagement_min_moves)
        else:
            mv = sum(1 for tm in self._moves if t - tm <= c.engagement_window_s)
            engaged = mv >= 3 * c.engagement_min_moves        # 'norm' mode: need lots of movement
        jerk_age = None if self._last_jerk_t is None else t - self._last_jerk_t
        return SteeringState(
            valid=True, reason='ok' if self._mode == 'fused' else 'axis_uncalibrated',
            mode=self._mode, angle_deg=self._theta, rate_dps=self._rate,
            quiet_s=max(0.0, t - self._last_move_t), srr_per_min=srr, moves_per_min=mpm,
            angle_std_deg=std, entropy_norm=self.entropy.value(), jerk_age_s=jerk_age,
            engaged=engaged, bump=self._bump, vib_g=self._vib_ema,
            moving_proxy=self._vib_ema > c.moving_vib_g, axis_ready=self.axis_cal.axis is not None,
            link_age_s=link_age)

    def snapshot(self, now_host: float) -> SteeringState:
        """Call from the gate loop. Applies the staleness watchdog."""
        if self._last_host is None:
            return SteeringState(False, 'no_data', link_age_s=float('inf'))
        age = now_host - self._last_host
        if age > self.cfg.stale_after_s:
            return SteeringState(False, 'stale', link_age_s=age,
                                 axis_ready=self.axis_cal.axis is not None)
        st = self._state(self._t, self._last_host)
        st.link_age_s = age
        return st
