# lockstep_v1/alert_tiers.py
"""
Central alert-tier policy for a RETROFIT unit.

The deterministic SanityGate decides *what* happened (ask / alarm / escalate /
notify / clear). This module decides *how* it is delivered, using only the
channels a retrofit device actually has:

    voice (onboard speaker), buzzer, status LED, phone push, fleet/cloud alert.

Ladder (higher = more urgent). AI may move a NUDGE up a tier; it may never move
an ALARM down.

    T0 MONITOR   normal
    T1 NUDGE     soft, informational (blindspot reminder, gaze nudge, degraded notice)
    T2 WARN      attention requested (ask / distraction), voice + chime + amber
    T3 ALARM     wake up (deterministic tripwire owns this), voice + buzzer + red
    T4 ESCALATE  no recovery, + phone push + fleet alert

No car modification: no CAN, no seat vibration motor, ever.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class Tier(IntEnum):
    MONITOR = 0
    NUDGE = 1
    WARN = 2
    ALARM = 3
    ESCALATE = 4


@dataclass
class AlertPlan:
    """What to do, on which channels, for one alert."""
    tier: Tier
    voice_text: str = ""
    buzzer: str = "off"        # off | chime | double | continuous
    led: str = "green"         # green | green_dim | amber | red | red_fast
    phone_push: bool = False
    fleet_alert: bool = False
    challenge: Optional[str] = None      # random-number code, when a reply is expected

    @property
    def urgent(self) -> bool:
        return self.tier >= Tier.ALARM


_BUZZER = {Tier.MONITOR: "off", Tier.NUDGE: "off", Tier.WARN: "chime",
           Tier.ALARM: "double", Tier.ESCALATE: "continuous"}
_LED = {Tier.MONITOR: "green", Tier.NUDGE: "green_dim", Tier.WARN: "amber",
        Tier.ALARM: "red", Tier.ESCALATE: "red_fast"}

# SanityGate actions -> tiers.
_GATE_TIER = {
    "clear": Tier.MONITOR,
    "notify": Tier.NUDGE,       # degraded-mode announcements
    "ask_driver": Tier.WARN,
    "alarm": Tier.ALARM,
    "escalate": Tier.ESCALATE,
}


def _plan(tier: Tier, voice_text: str = "", challenge: Optional[str] = None) -> AlertPlan:
    return AlertPlan(
        tier=tier, voice_text=voice_text, challenge=challenge,
        buzzer=_BUZZER[tier], led=_LED[tier],
        phone_push=tier >= Tier.ALARM,
        fleet_alert=tier >= Tier.ESCALATE,
    )


def plan_for_gate_event(action: str, message: str = "", challenge: Optional[str] = None,
                        reason: str = "") -> AlertPlan:
    """Map a SanityGate event action (incl. *_repeat) to a delivery plan."""
    base = action[:-7] if action.endswith("_repeat") else action
    tier = _GATE_TIER.get(base, Tier.MONITOR)
    if base == "clear":
        return _plan(tier)
    return _plan(tier, message, challenge)


def plan_for_nudge(text: str, kind: str = "info") -> AlertPlan:
    """
    Soft T1 nudge for the AI/additive layer: blindspot reminder, gaze-off-road,
    general info. `kind` is kept for future channel tweaks; today all are T1.
    """
    return _plan(Tier.NUDGE, text)


def tier_for_evidence(*, vision_crit: bool, vision_susp: bool, steer_solo: bool,
                      distraction: bool = False, hard_alarm: bool = False) -> Tier:
    """
    Reference mapping used by the fusion layer / tests. Deterministic evidence
    only raises the tier; it never clears.
    """
    if hard_alarm or vision_crit:
        return Tier.ALARM
    if (vision_susp and steer_solo) or (vision_susp and distraction):
        return Tier.WARN
    if vision_susp or steer_solo or distraction:
        return Tier.NUDGE
    return Tier.MONITOR
