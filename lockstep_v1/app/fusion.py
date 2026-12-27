# lockstep_v1/fusion.py
"""
Fuse the fast deterministic tripwire, the existing vision LSTM evidence, the
wheel-MPU state and the NEW behaviour score into one Suspicion.

The invariant that makes this safe: the deterministic tripwire owns the hard
alarm, and NO AI signal can *clear* anything. `Suspicion.can_clear` is therefore
always False; the SanityGate still owns the real state machine and clearing rules.

    hard_alarm : eyes closed >= cfg.hard_alarm_closed_s  (deterministic, model-free)
    soft       : weighted sum of LSTM severe votes + behaviour risk + steering quiet

If hard_alarm -> ALARM. Otherwise soft only ever *raises* the tier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from alert_tiers import Tier


@dataclass
class FusionConfig:
    hard_alarm_closed_s: float = 1.5      # matches sanity_gate.closure_critical_s
    severe_votes_full: int = 3            # severe_votes that saturate the LSTM term
    lstm_weight: float = 0.45
    behaviour_weight: float = 1.0
    quiet_full_s: float = 30.0            # steering-quiet that saturates its term
    quiet_weight: float = 0.35
    nud_soft: float = 0.35                # >= this -> at least NUDGE
    warn_soft: float = 0.80               # >= this -> at least WARN


@dataclass
class Suspicion:
    hard_alarm: bool
    soft: float
    tier: Tier
    drivers: dict = field(default_factory=dict)
    behaviour_source: str = "heuristic"
    can_clear: bool = False               # ALWAYS False — AI never clears


def fuse(vision, steering, behaviour: Optional[object] = None,
         cfg: Optional[FusionConfig] = None) -> Suspicion:
    """All inputs duck-typed; any may be None."""
    cfg = cfg or FusionConfig()
    vok = bool(vision and getattr(vision, "valid", False))
    sok = bool(steering and getattr(steering, "valid", False))

    closed_s = float(getattr(vision, "closed_s", 0.0)) if vok else 0.0
    severe = int(getattr(vision, "severe_votes", 0)) if vok else 0
    quiet_s = float(getattr(steering, "quiet_s", 0.0)) if sok else 0.0
    b_risk = float(getattr(behaviour, "risk", 0.0)) if behaviour else 0.0

    hard_alarm = vok and closed_s >= cfg.hard_alarm_closed_s

    lstm_term = cfg.lstm_weight * min(1.0, severe / cfg.severe_votes_full)
    quiet_term = cfg.quiet_weight * min(1.0, quiet_s / cfg.quiet_full_s)
    behaviour_term = cfg.behaviour_weight * b_risk
    soft = lstm_term + quiet_term + behaviour_term

    if hard_alarm:
        tier = Tier.ALARM
    elif soft >= cfg.warn_soft:
        tier = Tier.WARN
    elif soft >= cfg.nud_soft:
        tier = Tier.NUDGE
    else:
        tier = Tier.MONITOR

    return Suspicion(
        hard_alarm=hard_alarm,
        soft=round(soft, 3),
        tier=tier,
        drivers={"lstm": round(lstm_term, 3), "quiet": round(quiet_term, 3),
                 "behaviour": round(behaviour_term, 3), "closed_s": round(closed_s, 2),
                 "severe_votes": severe, "quiet_s": round(quiet_s, 1)},
        behaviour_source=getattr(behaviour, "source", "heuristic") if behaviour else "none",
        can_clear=False,
    )
