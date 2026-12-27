# LockStep Guard v1 — AI driver-drowsiness & distraction system (retrofit)

**Draft v1 project — design + scaffold.** Builds directly on the tested core in
`../claude's_plan/`: `ble_packet`, `ble_receiver`, `steering_activity`,
`vision_monitor`, `sanity_gate`, `features`, `classifier`, `pipeline`,
`test_simulation` and `config_lockstep.yaml`.

## Design rationale (one paragraph)

The system is split into a **fast deterministic path** and a **slow AI path** on purpose.
Hard alarms (eyes closed ≥ 1.5 s, verified non-response) must never depend on a model that
can hallucinate or run late, so the tripwire logic stays deterministic and owns the hard
alarm. Everything the AI adds — adaptive personalised baselines, a learned *sensor-fusion*
model over the wheel-MPU and face features, conversational voice escalation, and turn
intent — is **additive evidence**: it can raise suspicion and shape *how* the driver is
warned, but it can never silence an alarm. This is how we claim to "beat" the deterministic
baseline without betting the driver's life on a black box.

---

## 1. Goal & hard constraints

**Goal.** A retrofit, dash-mountable unit that:

1. **Detects microsleep and distraction accurately** using a steering-wheel-mounted MPU
   (the differentiator — see §3), fused with a camera.
2. **Reminds the driver to check the blindspot before a turn**, triggered from steering
   turn-intent + GPS speed/heading (no blindspot *occupancy* sensing — reminder only).
3. **Speaks to the driver** with varied, tiered voice alerts (never canned beeps alone).
4. **Escalates in tiers**, ending in a fleet/phone alert for a supervisor.
5. **Outperforms the deterministic baseline** on false-positive rate at equal or better
   detection latency.

**Retrofit constraints (non-negotiable).**

- No car modification: no CAN/OBD wiring, no spliced harness, no seat-mounted vibration
  motor, no permanent install. The unit is self-contained and removable.
- Output channels are therefore limited to: **onboard speaker (voice), onboard buzzer,
  status LED, phone push, and cloud/fleet alert** over the 4G modem.
- The wheel "Dot" (ESP32 + MPU6050) is a separate battery/SLA module strapped to the rim
  and talks over **BLE** — no wires to the car.

---

## 2. System overview

```
            ┌──────────────────────── Guard Module (retrofit, no car wiring) ───────────────────────┐
            │                                                                                       │
 [Wheel Dot]│  Raspberry Pi 4 (1 GB, CPU-only)  ── FAST PATH ──────────────┐     4G modem + GPS (NMEA)  │
 ESP32+MPU ──BLE(60 Hz,22B)──►  MediaPipe FaceMesh → 10 feats → ONNX LSTM  │     ── speed + heading   │
 6050       │                   VisionMonitor / DistractionMonitor         │                          │
 [USB cam] ────USB──────────►   SanityGate (tier ladder)                   │                          │
 [Mic+spk] ──audio I/O─────►    VoiceController (STT challenge / TTS)      │                          │
            │                   BehaviourModel  (NEW AI, fused)   ◄────────┤                          │
            │                   TurnIntentDetector (steering + GPS)         │                          │
            │                   Notifier (speaker/buzzer/LED) ← AlertTiers  │                          │
            │                                                               │                          │
            │   optional LAN/WiFi ──►  Phone or laptop "slow brain"  (VLM caption, LLM dialogue)       │
            └───────────────────────────────────────────────────────────────┴──────────────────────┘
```

**Processes.**

| Where | Runs |
|---|---|
| Pi 4 (Guard Module) | capture, fast path (MediaPipe + LSTM), gate, behaviour model, turn intent, voice I/O, notifier |
| 4G/GPS module | speed + heading to the Pi; fleet alert upload |
| Slow brain (optional, phone/laptop) | VLM scene caption + small LLM dialogue over LAN/HTTP — Phase 3 only |
| Fleet server | alert store, dashboard, supervisor push |

---

## 3. Sensing & AI subsystems

### 3.1 Wheel-MPU microsleep detection (the differentiator)

The MPU6050 "Dot" is the accurate microsleep sensor. Physical signal processing already
lives in [steering_activity.py](file:///d:/FYP/project/core/claude's_plan/steering_activity.py);
we consume its outputs, we do not re-derive them:

- `quiet_s` — seconds since the wheel last moved ≥ `move_deg` (microsleep = steering goes
  **silent** at speed).
- `srr_per_min` — steering reversal rate (falls as the driver disengages).
- `angle_std_deg` — SDST, steering-wheel angle variability.
- `jerk_age_s` — a big fast correction right after a long silence (= startle recovery from
  a micro-lapse, a strong microsleep fingerprint).
- `entropy_norm` — Nakayama steering entropy (log-only today).

**Microsleep signature used by the AI layer:** *long `quiet_s` at highway speed, collapsing
`angle_std`/`srr`, followed by a single large `jerk`.* This is precisely the pattern the
deterministic gate approximates with one threshold (`quiet_s ≥ 20 s`); the AI layer learns
the *joint* temporal shape, which is why it can fire earlier and with fewer false wakes.

### 3.2 Vision (existing, fast)

`vision_monitor.py`: personal EAR baseline, `closed_s` (deterministic), `perclos`,
`severe_votes`/`yawns_5min` from the 4-class ONNX LSTM (`alert/mild/severe/yawning`, 10
features, (30,10) window). `distraction_monitor.py` (planned) adds iris gaze-off-road from
`refine_landmarks`. Camera runs at any FPS ≥ 4 after resampling.

### 3.3 BehaviourModel — the NEW AI (see §6)

A small learned model that fuses a 1 s/60 s window of **wheel** + **face** + **context**
features into a `microsleep` and `disengagement` score. This is the concrete "AI beats
deterministic" artefact: it captures interactions the hand-tuned thresholds cannot.

### 3.4 Turn intent → blindspot reminder (GPS + steering, reminder only)

`turn_intent.py` detects a *developing turn*: wheel deviates > `deviate_deg` from its
running neutral **and** is rotating ≥ `rate_dps` **and** sustained ≥ `dwell_s` **and**
`speed ≥ min_speed_kph` (from GPS). It then speaks a blindspot reminder, once per manoeuvre,
with a cooldown, re-arming when the wheel returns to neutral. GPS contributes **speed**
(gating: only on a real turn, not a parking shuffle) and optional **heading change**
(corroboration). Direction sign is install-arbitrary → `invert_sign` config, set once.

> Explicitly out of scope for v1: sensing whether a vehicle *is* in the blindspot. v1 only
> *reminds* the driver to look. An optional phone side-camera or radar module is future work.

### 3.5 Voice (various alerts, STT challenge)

`voice_alerts.py`: a phrase library with **variation** (anti-habituation) plus the
random-number challenge for ack. STT (whisper.cpp tiny) verifies the spoken challenge;
TTS (espeak-ng / Piper) speaks. All off the camera loop (own thread/queue).

---

## 4. Tiered alert ladder (retrofit channels only)

`alert_tiers.py` centralises the policy so the gate's actions and every new nudge map to one
ladder. Channels are the only ones a retrofit unit has.

| Tier | Meaning | Voice | Buzzer | LED | Phone | Fleet |
|---|---|---|---|---|---|---|
| **T0 MONITOR** | normal | — | off | green | — | — |
| **T1 NUDGE** | soft, informational | yes | off | green-dim | — | — |
| **T2 WARN** | attention requested (ask / distraction / blindspot) | yes + challenge | chime | amber | — | — |
| **T3 ALARM** | wake up (deterministic tripwire owns this) | yes + challenge | double pulse | red | yes | — |
| **T4 ESCALATE** | no recovery | yes + challenge | continuous | red-fast | yes | yes |

Mapping from the existing gate: `ask_driver`→T2 (or T1 for a pure blindspot/gaze nudge),
`alarm*`→T3, `escalate*`→T4, `clear`→T0, `notify`(degraded)→T1. **AI may move a nudge up a
tier; it may never move an alarm down.**

---

## 5. AI vs deterministic — how we claim to win, and how we prove it

**Where AI genuinely helps**

| Aspect | Deterministic baseline | AI layer |
|---|---|---|
| Baselines | fixed EAR/`quiet_s` thresholds | personal, adaptive (driver's own EAR; learned wheel-neutral & rhythm) |
| Wheel signal | single threshold on `quiet_s` | joint temporal shape (`quiet`+`std`↓+`srr`↓ → `jerk`) → earlier, cleaner |
| Modalities | vision & steering combined by hand rules | learned fusion (vision ⊗ wheel ⊗ speed ⊗ context) |
| False wakes | threshold tuning is a trade-off | model separates true lapses from legit stillness (junctions, queueing) |
| Warnings | fixed phrases | varied, contextual voice |

**Guardrails that keep it safe**

1. Deterministic tripwire (`closed_s ≥ 1.5 s`, non-response) always fires, model or not.
2. AI evidence is **soft**: it can raise suspicion and pick phrasing, never clear an alarm.
3. Every alarm is logged with **both** fast-path evidence and AI score → replayable ablation.

**Evaluation / ablation plan (the FYP evidence).** Record raw drives (raw IMU already
replayable per `FIRMWARE_NOTES.md`). Report, deterministic-only vs AI-fused, at matched
operating points: detection latency to first true alert, false alerts per hour, AUC of the
suspicion score, and time-to-recovery after ack. Use **leave-one-participant-out (LOPO)**
so no driver is in both train and test. Do not quote accuracy without the operating point.

---

## 6. Do we train our own model? — yes, for the fusion layer

**Reuse:** the existing `fatigue_lstm.onnx` (10 feats → 4 classes) already covers face
state and can stay as the vision estimator.

**Train new:** the *BehaviourModel* (wheel ⊗ face ⊗ context). No off-the-shelf model maps a
wheel-MPU microsleep signature + gaze + speed to a risk score, so this **must be ours**.
Public face datasets (NTHU-DDD, YawDD, UTA-RLDD) have **no steering IMU**, so they cannot
train it — they are useful only to sanity-check the vision branch.

**Data plan**

1. **Simulator/car-park drives** first: scripted manoeuvres (quiet spells, real turns,
   phone glances, blinks) with the deterministic gate + manual review as **weak labels**.
2. **Real drives** on closed routes, 2+ drivers, day/night, sunglasses on/off. Labels from:
   a) observed eye-closure events (camera), b) periodic self-report / Karolinska (KSS)
   check-ins spoken to the assistant, c) weak labels from the deterministic gate.
3. Augment the wheel branch with road-bump & junction negatives (false-positive killers).

**Model shape (start small, ship ONNX, no torch at runtime):** 1-D CNN or GRU over a ~30 s
window of ~10 fused features, 2 heads (microsleep, disengagement). Train on the dev laptop
(RTX 3050), export ONNX, run via `onnxruntime` with the same `scaler.json` pattern already
used by `classifier.py`. Fall back to the deterministic heuristic when the model file is
absent (the scaffold does exactly this).

---

## 7. Code scaffold (this folder)

Wired onto the existing core via `_core.py` (adds `../claude's_plan` to `sys.path`).

| File | Purpose |
|---|---|
| `_core.py` | path shim + re-exports of `SteeringState`, `VisionEvidence`, `SanityGate`, `SteeringActivity` |
| `alert_tiers.py` | tier enum, `AlertPlan`, gate-event → plan, nudge plans |
| `turn_intent.py` | `TurnIntentDetector` → `BlindspotReminder` (steering + GPS) |
| `voice_alerts.py` | `VoiceAlertLibrary` (varied phrases) + `VoiceAlertController` (non-blocking) |
| `behaviour_model.py` | `BehaviourFeatureBuilder` + `BehaviourModel` (ONNX or heuristic fallback) |
| `fusion.py` | `fuse(...)` → `Suspicion` (hard tripwire + soft AI), tier recommendation |
| `orchestrator.py` | `GuardApp` wiring pipeline + turn intent + voice + tiers + behaviour |
| `config_v1.yaml` | thresholds for the new modules |
| `test_*.py` | tests for turn intent, tiers, voice, fusion |

Run the new tests:

```
cd "d:\FYP\project\core\lockstep_v1"
python test_turn_intent.py
python test_alert_tiers.py
python test_voice_alerts.py
python test_fusion.py
python "..\claude's_plan\test_simulation.py"   # existing 33 must still pass
```

---

## 8. Milestones

1. **M1 — wheel-MPU microsleep baseline:** record replayable drives; tune `move_deg`,
   `quiet_s`; confirm the quiet→jerk recovery fingerprint on real data.
2. **M2 — tiered alerts + voice:** implement `notifications.py` on top of `alert_tiers.py`;
   varied voice, challenge loop closed end-to-end.
3. **M3 — turn intent / blindspot:** GPS speed+heading in; tune `deviate_deg`/`rate_dps`;
   avoid nagging at junctions.
4. **M4 — BehaviourModel v0:** heuristic fusion shipping; collect labelled data.
5. **M5 — BehaviourModel v1 + ablation:** train ONNX; deterministic vs AI comparison.
6. **M6 — fleet server + dashboard; optional VLM slow brain.**

---

## 9. Open questions

1. Blindspot reminder timing: warn *as the turn starts* (as scaffolded) or *anticipate* a
   sharper turn from steering-rate leading edge? (needs drive data to pick the lead time)
2. Do we trust GPS heading for direction, or the wheel sign alone (install-arbitrary)?
3. Target driver set for the LOPO study (how many participants can we recruit)?
4. Is the optional VLM/LLM slow brain in scope for the FYP, or out of scope for v1?
5. Buzzer volume policy: cabin noise + retrofit speaker levels need a real-car calibration.
