# lockstep_v1/orchestrator.py
"""
GuardApp — wires the existing LockStep core with the v1 AI/additive layer.

Importing the core is done through _core (path shim). Hardware specifics
(camera, BLE, GPIO, TTS/STT) are injected / left as TODOs so this file imports
and its logic is unit-testable without a car.

Wire the ONNX face model with `_core.build_classifier()`; the behaviour model
ONNX (when trained) is passed as `behaviour_onnx`.

Data flow per tick:
    camera frame ─► LockStepPipeline.on_frame ─┐
    BLE packet  ─► LockStepPipeline.on_imu_packet
    GPS speed   ─► on_speed
    tick(now):
        gate events ─► AlertPlan ─► voice (tiered)
        steering+GPS ─► TurnIntentDetector ─► blindspot reminder (T1 nudge)
        vision+steering+behaviour ─► fuse() ─► Suspicion (log only; gate owns clearing)
"""
from __future__ import annotations

from typing import Callable, Optional

import _core  # noqa: F401  (adds ../core to sys.path; see app/_core.py)
from pipeline import LockStepPipeline
from sanity_gate import SanityGate
from steering_activity import SteeringActivity
from vision_monitor import VisionMonitor

from alert_tiers import AlertPlan, Tier, plan_for_gate_event, plan_for_nudge
from behaviour_model import BehaviourFeatureBuilder, BehaviourModel
from fusion import FusionConfig, Suspicion, fuse
from turn_intent import TurnIntentConfig, TurnIntentDetector
from voice_alerts import VoiceAlertController, VoiceAlertLibrary


class GuardApp:
    def __init__(self, classifier, extractor, speak: Optional[Callable[[str], None]] = None,
                 fusion_cfg: Optional[FusionConfig] = None,
                 turn_cfg: Optional[TurnIntentConfig] = None,
                 behaviour_onnx: Optional[str] = None, behaviour_scaler: Optional[dict] = None):
        self.pipeline = LockStepPipeline(classifier, extractor,
                                         gate=SanityGate(), vision=VisionMonitor(),
                                         steering=SteeringActivity())
        self.turn = TurnIntentDetector(turn_cfg)
        self.behaviour_feats = BehaviourFeatureBuilder()
        self.behaviour = BehaviourModel(behaviour_onnx, behaviour_scaler)
        self.fusion_cfg = fusion_cfg or FusionConfig()
        self.voice_lib = VoiceAlertLibrary()
        self.voice = VoiceAlertController(sink=speak or (lambda t: print("[voice]", t)))
        self._speed_kph: Optional[float] = None
        self._heading_deg: Optional[float] = None
        self.last_plan: Optional[AlertPlan] = None
        self.last_suspicion: Optional[Suspicion] = None

    # ---- inputs -------------------------------------------------------
    def on_imu_packet(self, buf: bytes, now: float):
        self.pipeline.on_imu_packet(buf, now)

    def on_speed(self, now: float, kph: float, heading_deg: Optional[float] = None):
        self._speed_kph, self._heading_deg = kph, heading_deg
        self.pipeline.on_speed(now, kph)

    def on_frame(self, now: float, lm, w: int, h: int):
        self.pipeline.on_frame(now, lm, w, h)

    # ---- per-tick brain ----------------------------------------------
    def tick(self, now: float) -> dict:
        out = self.pipeline.tick(now)
        vision = self.pipeline.vision.evidence(now)
        steering = self.pipeline.steering.snapshot(now)

        # tiered delivery of gate events (voice/buzzer/LED/phone/fleet)
        for ev in out["events"]:
            plan = plan_for_gate_event(ev["action"], ev.get("message", ""),
                                       ev.get("challenge"), ev.get("reason", ""))
            self.last_plan = plan
            if plan.voice_text:
                self.voice.say(plan.voice_text, priority=plan.urgent)
            self._dispatch(plan)

        # additive AI layer
        self.behaviour_feats.update(now, steering, vision, self._speed_kph)
        bscore = self.behaviour.score(self.behaviour_feats.vector(now))
        susp = fuse(vision, steering, bscore, self.fusion_cfg)
        self.last_suspicion = susp

        reminder = self.turn.update(now, steering, self._speed_kph, self._heading_deg)
        if reminder.active and susp.tier < Tier.ALARM:      # never talk over an alarm
            plan = plan_for_nudge(self.voice_lib.phrase("blindspot", {"dir": reminder.direction}))
            self.last_plan = plan
            self.voice.say(plan.voice_text)
            self._dispatch(plan)

        out["suspicion"] = susp
        out["reminder"] = reminder
        return out

    def _dispatch(self, plan: AlertPlan):
        """Hardware side-effects live in the (planned) notifications.py Notifier.
        Kept as a no-op hook so the app runs headless."""
        # TODO: notifier.buzzer(plan.buzzer); notifier.led(plan.led)
        # TODO: if plan.phone_push: push_to_phone(...); if plan.fleet_alert: api_client.post_alert(...)
        return plan

    def stop(self):
        self.voice.stop()
