# lockstep_v1/behaviour_model.py
"""
The NEW AI layer: a small learned model that fuses wheel-MPU + face + context
into a *microsleep* and *disengagement* score.

Why this model has to be ours (see V1_PROJECT.md §6): the existing
fatigue_lstm.onnx only sees face features; no public model maps a wheel-MPU
microsleep signature (+ gaze, + speed) to a risk score, and public face datasets
carry no steering IMU. So this branch is trained from our own recorded drives.

This file ships the *interface* and a deterministic heuristic fallback so the
whole pipeline runs before any weights exist. When a trained ONNX is dropped in
(BEHAVIOUR_ONNX env / config), BehaviourModel uses it instead.

Feature vector (fixed order -> training parity depends on it):
  steer_quiet_frac, steer_angle_std, srr_norm, entropy, jerk_recent,
  eye_closed_frac, perclos, head_down_frac, speed_norm, yawn_rate
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

BEHAVIOUR_FEATURES: List[str] = [
    "steer_quiet_frac", "steer_angle_std", "srr_norm", "entropy", "jerk_recent",
    "eye_closed_frac", "perclos", "head_down_frac", "speed_norm", "yawn_rate",
]
N_FEATURES = len(BEHAVIOUR_FEATURES)

PITCH_DOWN_DEG = 15.0     # head-pitch above this (downward) counts as "head down"
STEADY_RATE_DPS = 6.0     # |rate| below this = the wheel is not being actively steered
JERK_RECENT_S = 20.0


@dataclass
class BehaviourScore:
    risk: float                     # 0..1 overall "something is wrong"
    microsleep: float               # 0..1 lapse-like
    disengagement: float            # 0..1 passive/absent steering
    source: str = "heuristic"       # 'heuristic' | 'model'


class BehaviourFeatureBuilder:
    """Rolls a window of wheel + face + context into one 10-D feature vector."""

    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self._rows = deque()            # (now, rate, angle, closed, perclos, head_down, speed)
        self._last = dict(srr=None, entropy=None, jerk_age=None, yawns=0)

    def update(self, now: float, steering, vision, speed_kph: Optional[float],
               head_pitch: Optional[float] = None):
        rate = getattr(steering, "rate_dps", None)
        angle = getattr(steering, "angle_deg", None)
        vok = bool(vision and getattr(vision, "valid", False))
        closed = 1.0 if (vok and getattr(vision, "closed_s", 0.0) > 0) else 0.0
        perclos = float(getattr(vision, "perclos", 0.0)) if vok else 0.0
        head_down = 1.0 if (head_pitch is not None and head_pitch > PITCH_DOWN_DEG) else 0.0
        self._rows.append((now, rate, angle, closed, perclos, head_down, speed_kph or 0.0))
        while self._rows and now - self._rows[0][0] > self.window_s:
            self._rows.popleft()
        self._last["srr"] = getattr(steering, "srr_per_min", None)
        self._last["entropy"] = getattr(steering, "entropy_norm", None)
        self._last["jerk_age"] = getattr(steering, "jerk_age_s", None)
        self._last["yawns"] = int(getattr(vision, "yawns_5min", 0)) if vok else 0

    def vector(self, now: float) -> np.ndarray:
        rows = [r for r in self._rows if now - r[0] <= self.window_s]
        n = len(rows)
        if n == 0:
            return np.zeros(N_FEATURES, dtype=np.float32)

        rates = np.array([r[1] for r in rows if r[1] is not None], dtype=float)
        angles = np.array([r[2] for r in rows if r[2] is not None], dtype=float)
        closed = np.array([r[3] for r in rows], dtype=float)
        perclos = np.array([r[4] for r in rows], dtype=float)
        head_down = np.array([r[5] for r in rows], dtype=float)
        speed = np.array([r[6] for r in rows], dtype=float)

        quiet_frac = 1.0 - float(np.mean(np.abs(rates) >= STEADY_RATE_DPS)) if rates.size else 1.0
        angle_std = float(np.std(angles)) if angles.size > 1 else 0.0
        srr = self._last["srr"]
        srr_norm = float(np.clip(srr / 20.0, 0.0, 1.0)) if srr is not None else 0.0
        entropy = float(self._last["entropy"]) if self._last["entropy"] is not None else 0.5
        jerk_age = self._last["jerk_age"]
        jerk_recent = 1.0 if (jerk_age is not None and jerk_age <= JERK_RECENT_S) else 0.0

        vec = np.array([
            np.clip(quiet_frac, 0, 1),
            np.clip(angle_std / 15.0, 0, 1),
            srr_norm,
            np.clip(entropy, 0, 1),
            jerk_recent,
            float(np.mean(closed)),
            float(np.mean(perclos)),
            float(np.mean(head_down)),
            float(np.clip(np.mean(speed) / 120.0, 0, 1)),
            float(np.clip(self._last["yawns"] / 5.0, 0, 1)),
        ], dtype=np.float32)
        return vec


# Weights are in "risk direction" (all 0..1, higher = worse).
_W_MICROSLEEP = {"quiet": 0.35, "closed": 0.25, "perclos": 0.20, "head_down": 0.10, "jerk": 0.10}
_W_DISENGAGE = {"low_srr": 0.30, "entropy": 0.25, "quiet": 0.25, "perclos": 0.20}


def _heuristic(vec: np.ndarray) -> BehaviourScore:
    quiet, angle_std, srr_norm, entropy, jerk, closed, perclos, head_down, speed, yawn = vec
    r = {
        "quiet": float(quiet), "closed": float(closed), "perclos": float(perclos),
        "head_down": float(head_down), "jerk": float(jerk),
        "low_srr": 1.0 - float(srr_norm), "entropy": float(entropy),
    }
    micro = sum(_W_MICROSLEEP[k] * r[k] for k in _W_MICROSLEEP)
    diseng = sum(_W_DISENGAGE[k] * r[k] for k in _W_DISENGAGE)
    # yawns and driving speed are mild modifiers
    micro = min(1.0, micro + 0.10 * float(yawn))
    diseng = min(1.0, diseng * (0.5 + 0.5 * float(speed)))
    risk = float(np.clip(max(micro, 0.9 * diseng), 0.0, 1.0))
    return BehaviourScore(risk=risk, microsleep=float(np.clip(micro, 0, 1)),
                          disengagement=float(np.clip(diseng, 0, 1)), source="heuristic")


class BehaviourModel:
    """
    Wraps either a trained ONNX (preferred) or the heuristic fallback.

    onnx_path=None  -> heuristic (default; nothing is trained yet)
    scaler          -> {'mean': [...], 'scale': [...]} matching BEHAVIOUR_FEATURES,
                       same convention as checkpoints/scaler.json in the core.
    """

    def __init__(self, onnx_path: Optional[str] = None, scaler: Optional[dict] = None):
        self.sess = None
        self.mean = None
        self.scale = None
        if onnx_path:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            if scaler:
                self.mean = np.asarray(scaler["mean"], dtype=np.float32)
                self.scale = np.asarray(scaler["scale"], dtype=np.float32)

    def score(self, vec: np.ndarray) -> BehaviourScore:
        if self.sess is None:
            return _heuristic(vec)
        x = np.asarray(vec, dtype=np.float32)
        if self.mean is not None:
            x = (x - self.mean) / self.scale
        out = np.asarray(self.sess.run(None, {self.sess.get_inputs()[0].name: x[None]})[0]).reshape(-1)
        risk = float(np.clip(out[0], 0, 1))
        micro = float(np.clip(out[1], 0, 1)) if out.size > 1 else risk
        diseng = float(np.clip(out[2], 0, 1)) if out.size > 2 else risk
        return BehaviourScore(risk=risk, microsleep=micro, disengagement=diseng, source="model")
