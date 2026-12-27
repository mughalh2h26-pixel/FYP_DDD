# lockstep_v1/turn_intent.py
"""
Turn intent -> blindspot reminder. Retrofit: steering-wheel MPU + GPS only.

We do NOT sense whether a vehicle is in the blindspot. We detect that the
driver is *starting a turn* and remind them to look, using:

  * the wheel MPU (angle + rate from the existing SteeringState), and
  * GPS speed (gate: only a real turn while driving, not a parking shuffle)
  * optional GPS heading change (corroboration only).

Turn intent = wheel deviates beyond `deviate_deg` from a slowly-updated neutral,
while rotating at >= `rate_dps`, sustained for >= `dwell_s`, at >= `min_speed_kph`.
Fires once per manoeuvre with a cooldown; re-arms when the wheel returns to neutral.

The wheel rotation sign is install-arbitrary (the core picks the axis); set
`invert_sign` once at install so "left"/"right" match reality.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TurnIntentConfig:
    neutral_alpha: float = 0.02      # EMA pull of neutral while the wheel is steady
    steady_rate_dps: float = 6.0     # below this the wheel counts as steady (updates neutral)
    deviate_deg: float = 12.0        # must move this far from neutral
    rate_dps: float = 25.0           # ...while turning at least this fast
    dwell_s: float = 0.35            # ...sustained for this long
    min_speed_kph: float = 25.0      # only while actually driving (GPS)
    cooldown_s: float = 8.0          # min gap between reminders
    rearm_deg: float = 6.0           # wheel back within this of neutral -> re-arm
    invert_sign: bool = False        # flip if "left"/"right" come out reversed


@dataclass
class BlindspotReminder:
    valid: bool                      # was there enough signal to judge?
    active: bool = False             # fire a reminder now?
    direction: Optional[str] = None  # 'left' | 'right'
    confidence: float = 0.0          # 0..1
    reason: str = "idle"             # idle | turning | cooldown | not_moving | no_signal


class TurnIntentDetector:
    def __init__(self, cfg: Optional[TurnIntentConfig] = None):
        self.cfg = cfg or TurnIntentConfig()
        self._neutral: Optional[float] = None
        self._dwell_since: Optional[float] = None
        self._armed = True
        self._last_fire_t = -1e9

    def update(self, now: float, steering, speed_kph: Optional[float],
               heading_deg: Optional[float] = None) -> BlindspotReminder:
        """
        steering: core SteeringState (duck-typed: needs .valid, .angle_deg, .rate_dps).
        speed_kph: from GPS, or None. heading_deg: optional GPS heading (unused for now,
                   reserved for corroboration).
        """
        angle = getattr(steering, "angle_deg", None)
        rate = getattr(steering, "rate_dps", None)
        if not getattr(steering, "valid", False) or angle is None or rate is None:
            self._dwell_since = None
            return BlindspotReminder(valid=False, reason="no_signal")

        if speed_kph is None or speed_kph < self.cfg.min_speed_kph:
            self._dwell_since = None
            return BlindspotReminder(valid=True, reason="not_moving")

        if self._neutral is None:
            self._neutral = angle
            return BlindspotReminder(valid=True, reason="idle")

        # update neutral only while steady (do not chase the turn itself)
        if abs(rate) < self.cfg.steady_rate_dps:
            self._neutral += self.cfg.neutral_alpha * (angle - self._neutral)

        dev = angle - self._neutral
        if abs(dev) <= self.cfg.rearm_deg:
            self._armed = True

        turning = (abs(dev) >= self.cfg.deviate_deg
                   and abs(rate) >= self.cfg.rate_dps
                   and (dev >= 0) == (rate >= 0))     # turning further out, not returning
        if not turning:
            self._dwell_since = None
            return BlindspotReminder(valid=True, reason="idle")

        if self._dwell_since is None:
            self._dwell_since = now
            return BlindspotReminder(valid=True, reason="turning")

        if not self._armed:
            return BlindspotReminder(valid=True, reason="cooldown")
        if now - self._dwell_since < self.cfg.dwell_s:
            return BlindspotReminder(valid=True, reason="turning")
        if now - self._last_fire_t < self.cfg.cooldown_s:
            return BlindspotReminder(valid=True, reason="cooldown")

        direction = "right" if dev > 0 else "left"
        if self.cfg.invert_sign:
            direction = "left" if direction == "right" else "right"
        conf = min(1.0, abs(dev) / (2.0 * self.cfg.deviate_deg)) * \
            min(1.0, abs(rate) / (2.0 * self.cfg.rate_dps))
        self._armed = False
        self._last_fire_t = now
        return BlindspotReminder(valid=True, active=True, direction=direction,
                                 confidence=round(conf, 3), reason="turning")

    def reset(self):
        self._neutral = None
        self._dwell_since = None
        self._armed = True
        self._last_fire_t = -1e9
