# lockstep/sanity_gate.py   (v2)
"""
Sanity Gate: decides what the system DOES, from evidence about the face
(VisionEvidence) and the wheel (SteeringState). The LSTM is a sensor; every
decision below is deterministic and logged.

Tiers
-----
Tier 1 (ask)   ONE channel is suspicious: sustained vision suspicion, or a long
               steering-quiet spell at highway speed.
Tier 2 (alarm) the eyes were closed >= closure_critical_s (deterministic, no ML),
               OR vision is suspicious AND steering corroborates. Skips the ask.

States: idle -> asking -> alarming -> escalated  (idle can jump to alarming)

Clearing (the part that must never silence itself)
--------------------------------------------------
asking             cleared by a VERIFIED acknowledgement (driver repeated the
                   random number) or by deliberate steering.
alarming/escalated cleared only by verified acknowledgement AND deliberate
                   steering (or, with no steering sensor, two verified acks),
                   and eyes not currently closed. "Vision says alert" never
                   clears anything. Vehicle stopped also clears (safe stop).

Degraded modes are announced, never silent: IMU lost -> vision-only;
camera blind -> steering-only; both -> "monitoring unavailable".

Fixes vs v1: no boot-time false ask (quiet time is measured by the steering
module from its own first valid sample); stale IMU is invalid, not "frozen";
steering rules are gated on vehicle speed; alarm repeats instead of firing once.
"""

import random
import re
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

from steering_activity import SteeringState
from vision_monitor import VisionEvidence


@dataclass
class GateConfig:
    # vehicle speed
    speed_min_kph: float = 60.0
    speed_stopped_kph: float = 3.0
    stopped_hold_s: float = 10.0
    no_motion_hold_s: float = 15.0          # when speed unknown: no vibration for this long = stopped
    # steering evidence
    quiet_suspicious_s: float = 20.0
    quiet_degraded_s: float = 30.0          # when the camera is blind
    quiet_corroborate_s: float = 10.0
    jerk_recent_s: float = 20.0
    # vision evidence
    closure_suspicious_s: float = 0.8
    closure_critical_s: float = 1.5
    perclos_suspicious: float = 0.30
    severe_votes_needed: int = 3
    vision_on_s: float = 3.0
    vision_off_s: float = 3.0
    # ladder timing
    response_window_s: float = 6.0
    escalate_after_s: float = 10.0
    alarm_repeat_s: float = 5.0
    escalate_repeat_s: float = 8.0
    # crying-wolf protection (tier 2 always bypasses these)
    ask_cooldown_s: float = 45.0
    ack_suppress_s: float = 90.0
    clear_suppress_s: float = 120.0
    max_asks_per_hour: int = 6
    # acknowledgement
    ack_valid_s: float = 30.0
    double_ack_gap_s: float = 5.0
    # notifications
    mode_announce_s: float = 8.0           # a mode must persist this long before it is announced


class Debounce:
    def __init__(self, on_s: float, off_s: float):
        self.on_s, self.off_s = on_s, off_s
        self.active = False
        self._t_true: Optional[float] = None
        self._t_false: Optional[float] = None

    def update(self, now: float, cond: bool) -> bool:
        if cond:
            self._t_false = None
            if self._t_true is None:
                self._t_true = now
            if not self.active and now - self._t_true >= self.on_s:
                self.active = True
        else:
            self._t_true = None
            if self._t_false is None:
                self._t_false = now
            if self.active and now - self._t_false >= self.off_s:
                self.active = False
        return self.active

    def reset(self):
        self.active, self._t_true, self._t_false = False, None, None


_WORDS = {'zero': 0, 'oh': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
          'six': 6, 'seven': 7, 'eight': 8, 'nine': 9}


def extract_digits(text: str) -> str:
    """'forty-seven' is not handled; the prompt asks for digits one by one,
    so 'four seven' / '4 7' / '47' all work."""
    out = []
    for tok in re.findall(r"[a-z]+|\d", text.lower()):
        if tok.isdigit():
            out.append(tok)
        elif tok in _WORDS:
            out.append(str(_WORDS[tok]))
    return ''.join(out)


class Challenge:
    """Random two-digit number: harder to answer on autopilot than 'yes'."""

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.SystemRandom()
        self.code: Optional[str] = None

    def new(self) -> str:
        self.code = str(self.rng.randint(10, 99))
        return self.code

    def verify(self, text: str) -> bool:
        return self.code is not None and extract_digits(text) == self.code


MESSAGES = {
    'ask_driver': "Are you alert? Say the number {code}.",
    'alarm': "Warning. Wake up. Say the number {code} and steer.",
    'escalate': "Pull over now. Say the number {code}.",
    'imu_lost': "Steering sensor lost. Camera only mode.",
    'vision_lost': "I cannot see your face. Steering only mode.",
    'blind': "Monitoring unavailable. Stay alert.",
    'ready': "Monitoring active.",
    'degraded_cleared': "Monitoring restored.",
}
LED = {'idle': 'green', 'asking': 'amber', 'alarming': 'red', 'escalated': 'red_fast'}


class SanityGate:
    def __init__(self, cfg: Optional[GateConfig] = None,
                 log: Optional[Callable[[dict], None]] = None,
                 rng: Optional[random.Random] = None):
        self.cfg = cfg or GateConfig()
        self.log = log
        self.challenge = Challenge(rng)
        self.state = 'idle'
        self.state_since: Optional[float] = None
        self._deb_vision = Debounce(self.cfg.vision_on_s, self.cfg.vision_off_s)
        self._last_ask_t = -1e9
        self._ask_times = deque()
        self._suppress_until = -1e9
        self._acks = deque()                       # verified ack times
        self._last_repeat_t = 0.0
        self._stopped_since: Optional[float] = None
        self._no_motion_since: Optional[float] = None
        self._mode = None                          # last announced monitoring mode
        self._cand_mode = None
        self._cand_since = 0.0

    # ---------- inputs from the voice / button layer ----------
    def driver_ack(self, now: float, verified: bool = True):
        if verified:
            self._acks.append(now)
            while self._acks and now - self._acks[0] > 120:
                self._acks.popleft()
        self._emit({'t': now, 'ev': 'ack', 'verified': verified})

    def driver_response(self, now: float, spoken_text: str) -> bool:
        ok = self.challenge.verify(spoken_text)
        self.driver_ack(now, verified=ok)
        return ok

    def reset(self, now: float, why: str = 'manual'):
        """New trip / ignition off."""
        self.state, self.state_since = 'idle', now
        self._deb_vision.reset()
        self._acks.clear()
        self._suppress_until = -1e9
        self._emit({'t': now, 'ev': 'reset', 'why': why})

    # ---------- helpers ----------
    def _emit(self, d: dict):
        if self.log:
            self.log(d)

    def _recent_ack(self, now: float) -> bool:
        return bool(self._acks) and now - self._acks[-1] <= self.cfg.ack_valid_s

    def _double_ack(self, now: float) -> bool:
        c = self.cfg
        recent = [a for a in self._acks if now - a <= 60.0]
        return len(recent) >= 2 and recent[-1] - recent[0] >= c.double_ack_gap_s

    def _asks_in_last_hour(self, now: float) -> int:
        while self._ask_times and now - self._ask_times[0] > 3600:
            self._ask_times.popleft()
        return len(self._ask_times)

    # ---------- main ----------
    def update(self, now: float, vision: VisionEvidence, steering: SteeringState,
               speed_kph: Optional[float] = None) -> dict:
        c = self.cfg
        if self.state_since is None:
            self.state_since = now
        events = []

        v_ok, s_ok = vision.valid, steering.valid
        if v_ok and s_ok:
            mode = 'fused'
        elif v_ok:
            mode = 'vision_only'
        elif s_ok:
            mode = 'steering_only'
        else:
            mode = 'blind'

        # ---- speed gate ----
        speed_ok = None if speed_kph is None else (speed_kph >= c.speed_min_kph)

        # ---- stopped detection (safe stop clears everything) ----
        stopped = False
        if speed_kph is not None:
            if speed_kph < c.speed_stopped_kph:
                self._stopped_since = self._stopped_since if self._stopped_since is not None else now
                stopped = now - self._stopped_since >= c.stopped_hold_s
            else:
                self._stopped_since = None
        elif s_ok:
            if not steering.moving_proxy:
                self._no_motion_since = self._no_motion_since if self._no_motion_since is not None else now
                stopped = now - self._no_motion_since >= c.no_motion_hold_s
            else:
                self._no_motion_since = None

        # ---- evidence ----
        vision_crit = v_ok and vision.closed_s >= c.closure_critical_s
        vision_raw = v_ok and (
            vision.severe_votes >= c.severe_votes_needed
            or vision.closed_s >= c.closure_suspicious_s
            or vision.perclos >= c.perclos_suspicious
            or (vision.yawns_5min >= 3 and vision.perclos >= 0.15))
        vision_susp = self._deb_vision.update(now, vision_raw) if v_ok else False
        if not v_ok:
            self._deb_vision.reset()

        quiet_need = c.quiet_suspicious_s if v_ok else c.quiet_degraded_s
        # (quiet_s >= N already means zero reversals for N seconds, so no separate SRR test is needed)
        steer_solo = s_ok and speed_ok is True and steering.quiet_s >= quiet_need
        jerk_recent = steering.jerk_age_s is not None and steering.jerk_age_s <= c.jerk_recent_s
        steer_corr = (s_ok and speed_ok is not False
                      and (steering.quiet_s >= c.quiet_corroborate_s or jerk_recent))

        tier2 = vision_crit or (vision_susp and steer_corr)
        tier1 = vision_susp or steer_solo
        worsening = (s_ok and steering.quiet_s >= 2 * c.quiet_suspicious_s) or \
                    (v_ok and vision.vote_n >= 5 and vision.severe_votes == vision.vote_n)

        reason = 'clear'
        prev = self.state

        # ---- state machine ----
        if self.state != 'idle' and stopped:
            self.state, self.state_since = 'idle', now
            self._suppress_until = now + 30.0
            reason = 'vehicle stopped'

        elif self.state == 'idle':
            if tier2:
                self.state, self.state_since = 'alarming', now
                reason = ('eyes closed %.1fs' % vision.closed_s) if vision_crit else 'vision + steering agree'
            elif tier1:
                blocked = None
                if now - self._last_ask_t < c.ask_cooldown_s and not worsening:
                    blocked = 'cooldown'
                elif now < self._suppress_until and not worsening:
                    blocked = 'suppressed after ack'
                elif self._asks_in_last_hour(now) >= c.max_asks_per_hour and not worsening:
                    blocked = 'ask budget used'
                if blocked is None:
                    self.state, self.state_since = 'asking', now
                    self._last_ask_t = now
                    self._ask_times.append(now)
                    reason = 'vision suspicious' if vision_susp else 'steering quiet %.0fs' % steering.quiet_s
                else:
                    reason = 'tier1 evidence, ask blocked: ' + blocked

        elif self.state == 'asking':
            acked = bool(self._acks) and self._acks[-1] >= self.state_since
            if tier2:
                self.state, self.state_since = 'alarming', now
                reason = 'worsened during ask'
            elif acked:
                self.state, self.state_since = 'idle', now
                self._suppress_until = now + c.ack_suppress_s
                reason = 'driver confirmed (verified)'
            elif s_ok and steering.engaged and not vision_susp:
                self.state, self.state_since = 'idle', now
                self._suppress_until = now + c.ack_suppress_s
                reason = 'deliberate steering'
            elif now - self.state_since >= c.response_window_s:
                self.state, self.state_since = 'alarming', now
                reason = 'no verified response'

        else:  # alarming / escalated
            can_clear = (self._recent_ack(now) and not vision_crit
                         and ((s_ok and steering.engaged) or (not s_ok and self._double_ack(now))))
            if can_clear:
                self.state, self.state_since = 'idle', now
                self._suppress_until = now + c.clear_suppress_s
                self._acks.clear()
                reason = 'verified ack + deliberate steering'
            elif self.state == 'alarming' and now - self.state_since >= c.escalate_after_s:
                self.state, self.state_since = 'escalated', now
                reason = 'no recovery'

        # ---- events ----
        if self.state != prev:
            code = None
            if self.state in ('asking', 'alarming', 'escalated'):
                code = self.challenge.new()
            action = {'asking': 'ask_driver', 'alarming': 'alarm',
                      'escalated': 'escalate', 'idle': 'clear'}[self.state]
            msg = MESSAGES.get(action, '').format(code=code) if code else ''
            events.append({'action': action, 'message': msg, 'challenge': code, 'reason': reason})
            self._last_repeat_t = now
        elif self.state == 'alarming' and now - self._last_repeat_t >= c.alarm_repeat_s:
            events.append({'action': 'alarm_repeat', 'challenge': self.challenge.code,
                           'message': MESSAGES['alarm'].format(code=self.challenge.code), 'reason': 'unresolved'})
            self._last_repeat_t = now
        elif self.state == 'escalated' and now - self._last_repeat_t >= c.escalate_repeat_s:
            events.append({'action': 'escalate_repeat', 'challenge': self.challenge.code,
                           'message': MESSAGES['escalate'].format(code=self.challenge.code), 'reason': 'unresolved'})
            self._last_repeat_t = now

        # ---- monitoring-mode announcements (never silent, but not during boot flicker) ----
        if mode != self._cand_mode:
            self._cand_mode, self._cand_since = mode, now
        if mode != self._mode and now - self._cand_since >= c.mode_announce_s:
            note = {'fused': 'ready' if self._mode is None else 'degraded_cleared',
                    'vision_only': 'imu_lost', 'steering_only': 'vision_lost', 'blind': 'blind'}[mode]
            events.append({'action': 'notify', 'message': MESSAGES[note], 'reason': note})
            self._mode = mode

        out = {
            'action': events[0]['action'] if events else 'none',
            'events': events,
            'state': self.state,
            'reason': reason,
            'tier': 2 if tier2 else (1 if tier1 else 0),
            'mode': mode,
            'led': 'blue' if mode == 'blind' else (
                LED[self.state] if self.state != 'idle' else ('green' if mode == 'fused' else 'amber_dim')),
            'challenge': self.challenge.code if self.state != 'idle' else None,
            'evidence': {
                'vision_crit': vision_crit, 'vision_susp': vision_susp, 'steer_solo': steer_solo,
                'steer_corr': steer_corr, 'speed_ok': speed_ok, 'stopped': stopped,
                'closed_s': round(vision.closed_s, 2) if v_ok else None,
                'quiet_s': round(steering.quiet_s, 1) if s_ok else None,
                'srr': steering.srr_per_min, 'entropy': steering.entropy_norm,
            },
        }
        if self.state != prev or events:
            self._emit({'t': now, 'ev': 'transition' if self.state != prev else 'event',
                        'from': prev, **{k: out[k] for k in ('state', 'reason', 'tier', 'mode', 'evidence')},
                        'actions': [e['action'] for e in events]})
        return out
