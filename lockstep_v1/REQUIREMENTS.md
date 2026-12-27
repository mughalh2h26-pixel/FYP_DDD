# LockStep Guard — REQUIREMENTS (single source of truth)

**Status:** living document · **Last updated:** 2026-12-27 · **Semester:** FYP-I
**Canonical project root:** `d:\FYP\project\CORE\FYP_DDD\lockstep_v1\`
**Authoritative spec:** `LockStep_Guard_SRS_and_Design_Document_v2.docx` (v2), copied PDF at
`C:\Users\mugha\Downloads\LockStep_Guard_SRS_and_Design_Document_v2.pdf`.
Extracted plain text used while writing this file: `C:\Users\mugha\AppData\Local\Temp\lsg_extract\srs.txt`.

> This file is the ONE place that says **what is implemented and what is not**, mapped to the
> SRS requirement IDs (M1–M8, UC-01…UC-20, FR-01…FR-40, BR-01…BR-14, REL/USE/PER/SEC/SUR,
> SI/HI/CI/UI). Update this file — do not fork requirements into other notes.

---

## 0. How to read this document

**Status markers**

| Marker | Meaning |
|---|---|
| `[DONE]` | Code exists, imports cleanly, logic exercised by offline tests / dry runs. |
| `[PARTIAL]` | Code exists but a dependency, wiring or hardware is missing (e.g. ONNX not trained, TTS engine not connected). |
| `[TODO]` | No code yet. |
| `[BLOCKED]` | Waiting on hardware/equipment approval or an external decision; cannot be finished yet. |
| `[SRS-GAP]` | The SRS requires it but our prototype intentionally defers it; recorded so it is not lost. |

**Rule that never changes (BR-12):** LockStep Guard is advisory. It never controls steering,
braking or any vehicle function. **Rule that never changes (retrofit):** no CAN/OBD wiring, no
harness splicing, no seat vibration motor. Output channels are limited to **onboard voice,
onboard buzzer, status LED, phone push, cloud/fleet alert** only.

---

## 1. Canonical project layout (the only project you should work in)

```
d:\FYP\project\CORE\FYP_DDD\lockstep_v1\
├─ REQUIREMENTS.md          ← this file (single source of truth)
├─ models\                  frozen model artifacts (the ONNX + scaler + config + net def)
│   ├─ fatigue_lstm.onnx    pretrained Attention-LSTM (10 feats → 4 classes), 607,396 B
│   ├─ scaler.json          feature normalisation (mean/scale, ±5σ clip)
│   ├─ model_config.yaml    model + feature config used at inference
│   └─ lstm_model.py        FatigueLSTM / AttentionFatigueLSTM definitions (reference)
├─ core\                    the tested deterministic + vision core (runs standalone)
│   ├─ ble_packet.py        Dot packet parse, CRC8, StreamHealth (60 Hz send / 200 Hz sample, 23-byte incl. batt %)
│   ├─ ble_receiver.py       Bleak async BLE receiver for the Dot
│   ├─ steering_activity.py  gyro bias, axis calibration, quiet_s, SRR, SDST, jerk, entropy
│   ├─ vision_monitor.py     personal EAR baseline, closed_s, PERCLOS, severe_votes, yawns
│   ├─ sanity_gate.py        deterministic state machine (idle/asking/alarming/escalated)
│   ├─ features.py           MediaPipe 478-landmark → 10 features (order fixed, SPEC block)
│   ├─ classifier.py         ONNX Runtime wrapper (loads models\ via app\_core.py)
│   ├─ feature_parity_check.py  guards training↔runtime feature-definition drift
│   ├─ pipeline.py           time-based windowing (1.0 s → 30 steps) at any FPS ≥ 4
│   ├─ test_simulation.py    offline simulation harness
│   ├─ config_lockstep.yaml  all thresholds in one file (SUR-1)
│   └─ FIRMWARE_NOTES.md     Dot firmware + BLE packet contract (matches the working Dot)
├─ app\                     the v1 AI / additive layer + the app orchestrator
│   ├─ _core.py              path shim; build_classifier()/build_extractor(); CLI-free
│   ├─ alert_tiers.py        Tier T0–T4 ladder → AlertPlan (voice/buzzer/LED/phone/fleet)
│   ├─ turn_intent.py        TurnIntentDetector → BlindspotReminder (steering + GPS)
│   ├─ voice_alerts.py       VoiceAlertLibrary (varied phrases) + VoiceAlertController (thread)
│   ├─ behaviour_model.py    NEW fusion AI (wheel⊗face⊗context); heuristic fallback shipped
│   ├─ fusion.py             fuse() → Suspicion (hard tripwire + soft AI; can_clear always False)
│   ├─ orchestrator.py       GuardApp — wires everything per tick
│   ├─ config_v1.yaml        v1 thresholds
│   └─ test_*.py             unit tests: turn intent, tiers, voice, fusion
├─ training\                preserved training/validation artifacts (from the Code Ocean capsule)
│   ├─ train.py, train2.py, detect.py, dataset.py, alert_labeling.py, run_capsule.py
│   ├─ validate_lopo.py, validate_nthu.py, validate_yawdd.py, validate_external_datasets.py
│   ├─ utils\feature_extractor.py, utils\landmarks.py
│   ├─ checkpoints\best_lopo_model.pth, checkpoints\scaler_lopo.pkl
│   └─ data\all_features_fixed.csv (31.7 MB), data\all_features_improved.csv (24.5 MB)
├─ server\                  FYP-I fleet backend (stand-in for the SRS cloud)
│   ├─ app.py               FastAPI: POST/GET /api/alerts, GET /api/vehicles, /api/health, WS /ws/alerts
│   ├─ db.py                SQLite store (alert dedupe by alert_id = FR-31; per-vehicle state = FR-33)
│   └─ requirements.txt     fastapi, uvicorn[standard], websockets
├─ web\                     Vite + React fleet dashboard (built; matches SRS Table 67 style)
│   ├─ src\App.jsx          Dashboard / Map / Reports / Settings + inspector + live modal
│   ├─ src\api.js           talks to server\app.py (/api, /ws) or demo fallback
│   ├─ src\styles.css       neumorphic style, SRS status colours, light/dark
│   ├─ index.html, vite.config.js, package.json
│   └─ dist\                production build served by server\app.py at /
└─ docs\                    preserved provenance (not code)
    ├─ V1_PROJECT.md        v1 design rationale (from the old lockstep_v1\)
    └─ provenance\          MODEL_LICENSE.txt, DATA_LICENSE.txt, REPRODUCING.md, capsule_metadata.yml
```

**Run it**

```
# backend (serves the built dashboard at http://localhost:8000)
cd d:\FYP\project\CORE\FYP_DDD\lockstep_v1
pip install -r server\requirements.txt
uvicorn server.app:app --reload --port 8000

# frontend (dev, http://localhost:5173, proxies /api and /ws to :8000)
cd d:\FYP\project\CORE\FYP_DDD\lockstep_v1\web
npm install && npm run dev        # or: npm run build  (outputs web\dist, auto-served by the backend)
```

*Verified this session:* `npm install` OK, `npm run build` OK → `web\dist\` (index.html,
`assets/index-*.js` 163 kB, `assets/index-*.css` 9.6 kB). Python: the sandbox has only a blocked
Windows-Store Python stub, so `core`/`app` **cannot be executed here** — they are code-read
verified, not run verified.

---

## 2. HEADLINE ANSWER — what is implemented vs not

| Area | SRS module | Status | One-line reality |
|---|---|---|---|
| Steering telemetry (Dot BLE → steering state) | M1 | `[PARTIAL]` | Dot firmware now **runs on hardware** (`LockStep_IMU v3-batt`, adds pack-% battery); parse/calibration/state logic written + unit-tested offline. Host `ble_receiver.py` pairing against the real Dot still to be run. |
| Vision capture (RGB + NoIR, light switch) | M2 | `[PARTIAL]` | Feature extraction + time-based pipeline done; **camera capture / NoIR / CLAHE switching not coded**. |
| Feature extraction + LSTM classification | M3 | `[DONE]` | 10 features, frozen ONNX wired through `models\`, parity checker present. |
| Sanity Gate fusion + degraded modes | M4 | `[DONE]` (vision rules) | Deterministic state machine + fusion invariant ("AI never clears") implemented. |
| In-cabin alerts + recovery | M5 | `[PARTIAL]` | Tier ladder + varied voice library + non-blocking controller done; **buzzer/LED/TTS/STT hardware not connected** (`_dispatch` is a no-op TODO). |
| Event evidence | M6 | `[TODO]` | No recorder (clip/screenshots) yet. |
| Telemetry sync + Fleet Dashboard | M7 | `[PARTIAL]` | Dashboard prototype `[DONE]` (FastAPI+SQLite+WS+Vite); **offline queue + MQTT publish** `[TODO]`. |
| Caretaker notify / location / SOS | M8 | `[TODO]` | Only a UI SOS stub button; no notification, no map tiles, no SOS record. |
| The **NEW fusion AI** (BehaviourModel) | — (v1 add-on) | `[PARTIAL]` | Interface + deterministic heuristic fallback shipped; **the learned ONNX is not trained yet**. |

Bottom line: **FYP-I vision loop is real** (extract → classify → gate → tier → voice-thread).
**FYP-II steering fusion, evidence, cloud sync and caretaker/SOS are still to build.**

---

## 3. Module status (M1–M8, SRS Table 1)

| ID | Name | SRS phase | Our status | Evidence in repo |
|---|---|---|---|---|
| M1 | Steering Telemetry | FYP-II | `[PARTIAL]` | `core\ble_packet.py`, `core\ble_receiver.py`, `core\steering_activity.py`; Dot firmware works (`v3-batt`, incl. pack-% telemetry — see `core\FIRMWARE_NOTES.md`). |
| M2 | Vision Capture | FYP-I | `[PARTIAL]` | `core\pipeline.py`, `core\features.py` (capture layer missing) |
| M3 | Feature Extraction & Classification | FYP-I | `[DONE]` | `core\features.py`, `core\classifier.py`, `models\*` |
| M4 | Sanity Gate Fusion | FYP-I vision / FYP-II steering | `[DONE]` (vision) | `core\sanity_gate.py`, `app\fusion.py` |
| M5 | In-Cabin Alerts & Recovery | FYP-I / FYP-II | `[PARTIAL]` | `app\alert_tiers.py`, `app\voice_alerts.py`, `app\orchestrator.py` |
| M6 | Event Evidence | FYP-I rec / FYP-II online | `[TODO]` | — |
| M7 | Telemetry Sync & Fleet Dashboard | FYP-II (proto FYP-I) | `[PARTIAL]` | `server\*`, `web\*` |
| M8 | Caretaker Notify / Location / SOS | FYP-II | `[TODO]` | UI stub only in `web\src\App.jsx` |

---

## 4. Functional requirements (FR-01 … FR-40)

Legend: status as in §0. "Where" points at the canonical file that owns it.

| FR | Title | Priority / phase | Status | Where / gap |
|---|---|---|---|---|
| FR-01 | Pair the Dot over BLE GATT | High, FYP-II | `[PARTIAL]` | Dot advertises/notifies on hardware (`LockStep_IMU v3-batt`); `ble_receiver.py` scans/connects & falls back to vision-only. Host pairing against the real Dot not yet run. |
| FR-02 | Receive + checksum steering @60 Hz, stale >1 s | High, FYP-II | `[DONE]` | `ble_packet.py` (CRC8 + `StreamHealth`), `pipeline.SPEED_STALE_S`; Dot sends 60 Hz (200 Hz sampled), 23-byte frame incl. `batt` %; failsafe `ver=0x01` frames are dropped by `pipeline.on_imu_packet` so the gate sees the lost-sensor path, not a fake still wheel. |
| FR-03 | Calibrate gyro bias (2 s) + steering axis | High, FYP-II | `[DONE]` | `steering_activity.AxisCalibrator`, `GyroBias`. |
| FR-04 | Fixed-rule steering state (active/quiet + quiet_s) | High, FYP-II | `[DONE]` | `steering_activity.SteeringActivity`. |
| FR-05 | Log raw steering + entropy for replay | Medium, FYP-II | `[PARTIAL]` | Design/format in `core\FIRMWARE_NOTES.md`; logger not wired into `orchestrator`. |
| FR-06 | Start session, load classifier, announce | High, FYP-I | `[PARTIAL]` | `_core.build_classifier()`/`build_extractor()`; session announce = `voice_alerts` phrase, no power-on hook. |
| FR-07 | Capture 640×480 from RGB + NoIR | High, FYP-I | `[TODO]` | No `cv2.VideoCapture` code. **Blocked on camera.** |
| FR-08 | Switch camera by brightness + 850 nm NIR + CLAHE | High, FYP-I | `[TODO]` | Depends on FR-07 + NoIR ring. **Blocked on camera.** |
| FR-09 | Keep raw frames in RAM only | High, FYP-I | `[PARTIAL]` | `pipeline` keeps only features/deques (no video buffers), so RAM-only holds by construction once capture exists. |
| FR-10 | 478 MediaPipe landmarks, report no-face time | High, FYP-I | `[DONE]` | `features.FeatureExtractor`, `vision_monitor.face_lost_s`. |
| FR-11 | Compute the 10 classifier features in model order | High, FYP-I | `[DONE]` | `features.FEATURE_ORDER` + `feature_parity_check.py`. |
| FR-12 | Gaze fixation from iris (separate output) | High, FYP-I | `[PARTIAL]` | `REFINE_LANDMARKS`/gaze handled in features SPEC; `distraction_monitor.py` **planned, not written**. |
| FR-13 | Classify 1.0 s window → 4 classes + confidence | High, FYP-I | `[DONE]` | `classifier.py` (ONNX) + `pipeline._resample`. |
| FR-14 | Low frame rate: <4 FPS → eye closure rule only | Medium, FYP-I | `[DONE]` | `pipeline.MIN_FPS = 4`, votes reset. |
| FR-15 | Closed-eye event (whatever steering) | High, FYP-I | `[DONE]` | `sanity_gate` + `fusion.hard_alarm_closed_s = 1.5`. |
| FR-16 | Open-eye microsleep (speed + quiet + gaze) | High, FYP-II | `[PARTIAL]` | `sanity_gate` logic + `on_speed`; real GPS speed not in. `[BLOCKED]` on GPS/equipment. |
| FR-17 | Suppress false alarms (open eyes + active steering) | High, FYP-II | `[PARTIAL]` | `fusion` demotes severe→pre-alert, `Suspicion.tier_for_evidence`; blindspot suppression wired to `turn_intent`. |
| FR-18 | Pre-alert on yawning / sustained head drop | Medium, FYP-I | `[DONE]` | `vision_monitor.yawns_5min` → gate pre-alert path. |
| FR-19 | Lost-sensor → degrade + announce; both lost → blue LED | High, FYP-I/FYP-II | `[DONE]` (logic) | `sanity_gate` degraded modes + `voice_alerts.sensors_degraded`; Dot-side, `pipeline.on_imu_packet` drops `ver=0x01` (MPU-missing) frames so steering goes stale → the gate takes its lost-sensor path; LED is a plan field (hardware pending). |
| FR-20 | Accept speed (sim + GPS); no speed → disable open-eye rule | High, FYP-II | `[PARTIAL]` | `GuardApp.on_speed` + `pipeline.on_speed`; sim injectable, GPS reader not written. |
| FR-21 | Warn: buzzer + red LED + offline voice | High, FYP-I | `[PARTIAL]` | Voice `[DONE]`; buzzer/LED are `AlertPlan` fields consumed by a no-op `_dispatch`. |
| FR-22 | Four graded levels | High, FYP-I | `[DONE]` | `alert_tiers.Tier` T0–T4 (mapped to SRS pre-alert/alarm/supervisor/emergency). |
| FR-23 | Stop alarm on recovery (steering+eyes held) | High, FYP-I/FYP-II | `[DONE]` | `sanity_gate` recovery-hold; vision-only mode supported (BR-14). |
| FR-24 | Escalate uncleared alarm | High, FYP-I log/FYP-II send | `[PARTIAL]` | Gate raises `escalate` (tier T4); **FYP-I log + FYP-II send not wired**. |
| FR-25 | 45 s cooldown (eye-closure exempt) | Medium, FYP-I | `[DONE]` | `sanity_gate` cooldown + `config_lockstep.yaml` (cooldown 45 s). |
| FR-26 | Record evidence (10 s before/after or screenshots) | Medium, FYP-I | `[TODO]` | No recorder. |
| FR-27 | Evidence unique ID + link to alert | Medium, FYP-I | `[TODO]` | — |
| FR-28 | View evidence online (supervisor) | Medium, FYP-II | `[TODO]` | Dashboard has no evidence viewer yet. |
| FR-29 | Queue alerts offline | High, FYP-II | `[TODO]` | `db.py` stores alerts locally (partial), but no outbound queue/ack loop. |
| FR-30 | Publish alerts as JSON over MQTT, oldest first, 30 s heartbeat | High, FYP-II | `[TODO]` | Prototype uses HTTP POST + WebSocket instead of MQTT. |
| FR-31 | Store alerts once (dedupe + reject invalid) | High, FYP-II | `[DONE]` | `server\db.py` `insert_alert` returns False on duplicate `alert_id`. |
| FR-32 | Sign in by role (supervisor/caretaker) | High, FYP-II | `[TODO]` | No auth; dashboard is open (dev CORS `*`). |
| FR-33 | View live fleet status (no video) | High, proto FYP-I | `[DONE]` | Dashboard fleet table + `GET /api/vehicles`. |
| FR-34 | Review alert history + risk summary | Medium, proto FYP-I | `[PARTIAL]` | Reports screen + `GET /api/alerts` (list + level counts); **no vehicle/driver/date/type filter server-side**. |
| FR-35 | Manage vehicle/driver/caretaker records | Medium, FYP-II | `[TODO]` | `vehicles` table exists; no CRUD UI/API. |
| FR-36 | Notify caretakers + record delivery | High, FYP-II | `[TODO]` | — |
| FR-37 | Show vehicle location on a map | Medium, FYP-II | `[PARTIAL]` | Map screen renders lat/lng markers from `vehicles`; **no real tiles/geocoding**. |
| FR-38 | Confirm/cancel SOS + record who/when | High, FYP-II | `[TODO]` | Inspector "Dispatch SOS" is a UI stub only. |
| FR-39 | Close an incident with a note | Low, FYP-II | `[TODO]` | — |
| FR-40 | Upload evidence when online (keep local until ack; never upload continuous video) | Medium, FYP-II | `[TODO]` | — |

---

## 5. Use cases (UC-01 … UC-20)

| UC | Name | Primary actor | Module | Status | Note |
|---|---|---|---|---|---|
| UC-01 | Pair LockStep Dot | Driver | M1 | `[PARTIAL]` | BLE receiver written; untested on device. |
| UC-02 | Calibrate Steering Movement | Driver | M1 | `[DONE]` (code) | `AxisCalibrator`/`GyroBias`. |
| UC-03 | Start Monitoring Session | Driver | M2 | `[PARTIAL]` | Loads model; no power-on announce/self-check. |
| UC-04 | Capture Cabin Video | Driver | M2 | `[TODO]` | Capture layer missing. |
| UC-05 | Classify Fatigue State | System | M3 | `[DONE]` | Pipeline → ONNX. |
| UC-06 | Detect Microsleep | System | M4 | `[PARTIAL]` | Closed-eye `[DONE]`; open-eye needs GPS. |
| UC-07 | Suppress False Alarm | System | M4 | `[PARTIAL]` | Fusion demotion + blindspot suppression; steering term needs Dot. |
| UC-08 | Switch to Degraded Mode | Driver | M4 | `[DONE]` (logic) | Gate degraded modes + announcement. |
| UC-09 | Receive In-Cabin Alert | Driver | M5 | `[PARTIAL]` | Voice yes; buzzer/LED no. |
| UC-10 | Clear Alarm Through Recovery | Driver | M5 | `[DONE]` | Gate recovery-hold. |
| UC-11 | Record Event Evidence | System | M6 | `[TODO]` | — |
| UC-12 | View Event Evidence | Supervisor | M6 | `[TODO]` | — |
| UC-13 | Log In to Fleet Dashboard | Supervisor, Caretaker | M7 | `[TODO]` | — |
| UC-14 | View Live Fleet Status | Supervisor | M7 | `[DONE]` | Dashboard. |
| UC-15 | Review Alert History and Risk | Supervisor | M7 | `[PARTIAL]` | Basic history; no filters. |
| UC-16 | Manage Vehicle and Driver Records | Supervisor | M7 | `[TODO]` | — |
| UC-17 | Synchronise Alerts and Evidence | System | M7 | `[TODO]` | — |
| UC-18 | Receive Caretaker Notification | Caretaker | M8 | `[TODO]` | — |
| UC-19 | Track Vehicle Location | Supervisor, Caretaker | M8 | `[PARTIAL]` | Approx markers only. |
| UC-20 | Confirm Emergency SOS | Supervisor | M8 | `[TODO]` | UI stub. |

---

## 6. Business rules (BR-01 … BR-14)

| BR | Rule (short) | Status | Where |
|---|---|---|---|
| BR-01 | Eyes closed > limit always alarms; steering never downgrades it | `[DONE]` | `fusion` hard_alarm path; `Suspicion.can_clear` always False |
| BR-02 | Open-eye microsleep needs speed ≥ 60, quiet ≥ 20 s, gaze fixed | `[PARTIAL]` | `config_lockstep.yaml` + `sanity_gate`; speed source pending |
| BR-03 | Alarm stops only on steering + alert-vision held, or stopped vehicle | `[DONE]` | `sanity_gate` recovery-hold |
| BR-04 | "mild fatigue" never alerts on its own | `[DONE]` | `vision_monitor`/gate ignore mild class |
| BR-05 | Raw video RAM-only; only confirmed-event evidence persisted | `[PARTIAL]` | Holds by construction (no video buffering); recorder `[TODO]` |
| BR-06 | Evidence saved locally first; never continuous video; no live video on dashboard | `[PARTIAL]` | Dashboard has no live video (compliant); evidence path `[TODO]` |
| BR-07 | 45 s cooldown; eye-closure exempt | `[DONE]` | `sanity_gate` |
| BR-08 | Mode change must last 8 s before announced | `[DONE]` | `sanity_gate` (degraded-mode dwell) |
| BR-09 | Steering data older than 1 s is stale | `[DONE]` | `ble_packet.StreamHealth`, `pipeline.SPEED_STALE_S` |
| BR-10 | Role-scoped data; caretaker sees only linked drivers | `[TODO]` | No auth/roles yet |
| BR-11 | SOS requires supervisor confirmation; system never auto-calls | `[DONE]` (by design) | No auto-call anywhere; SOS is manual + UI stub |
| BR-12 | Advisory only; never controls the vehicle | `[DONE]` | No actuation code exists |
| BR-13 | Severe + eyes open + active steering → pre-alert | `[DONE]` | `fusion.tier_for_evidence`, gate demotion |
| BR-14 | Single-sensor mode clears on that sensor's signs, held | `[DONE]` | `sanity_gate` vision-only clearing |

---

## 7. Non-functional requirements

| ID | Requirement (short) | Status | Note |
|---|---|---|---|
| REL-1 | Run ≥ 2 h without crash/leak | `[BLOCKED]` | Needs the Pi/laptop run; not measured. |
| REL-2 | Detection + alerts + evidence work offline | `[PARTIAL]` | Detection/voice offline-capable; evidence `[TODO]`. |
| REL-3 | One sensor fails → continue + announce after 8 s | `[DONE]` (logic) | `sanity_gate` degraded modes. |
| REL-4 | No queued alert lost in outage | `[TODO]` | Queue `[TODO]` (FR-29). |
| REL-5 | Dot reconnects without driver action | `[PARTIAL]` | Firmware re-advertises 300 ms after a drop; host `ble_receiver` auto-reconnects. End-to-end unverified. |
| USE-1 | No button/screen/speech needed to clear | `[DONE]` | Recovery is automatic (BR-03). |
| USE-2 | No driver-facing display | `[DONE]` | Only sound/light/voice. |
| USE-3 | Voice short, one message at a time | `[DONE]` | `voice_alerts` queue, `min_gap_s`. |
| USE-4 | PSSUQ study of 5 drivers | `[TODO]` | FYP-II. |
| PER-1 | ≥10 FPS laptop / ≥5 FPS Pi 4 | `[PARTIAL]` | Pipeline supports ≥4 FPS; not benchmarked here. |
| PER-2 | Buzzer/LED within 100 ms of alarm | `[BLOCKED]` | No hardware. |
| PER-3 | Dot 60 Hz, stale >1 s unused | `[DONE]` | `ble_packet`, `pipeline`. |
| PER-4 | Report false alarms/hour + detection delay | `[TODO]` | Needs drive data. |
| SEC-1 | Video/landmarks never leave the unit | `[PARTIAL]` | Nothing transmits video today (compliant); evidence path must preserve this. |
| SEC-2 | Cloud traffic unreadable to third parties | `[TODO]` | Dev server is plain HTTP; TLS/encryption FYP-II. |
| SEC-3 | Role prevents unauthorised data access | `[TODO]` | No roles (BR-10). |
| SEC-4 | Log evidence access / record changes / SOS with user+time | `[TODO]` | — |
| SUR-1 | Every limit configurable without code change | `[DONE]` | `config_lockstep.yaml` + `config_v1.yaml`. |
| SUR-2 | Logged steering replayable | `[PARTIAL]` | Format documented; logger `[TODO]` (FR-05). |
| SUR-3 | Module replaceable behind a stable interface | `[DONE]` | Duck-typed components; `_core.py` shim. |
| SUR-4 | Run on 64-bit OS; nothing real uploaded to Colab/Kaggle | `[DONE]` | Pure-Python/ONNX; no such uploads. |

---

## 8. External interfaces

| ID | Interface | Status | Note |
|---|---|---|---|
| SI-1 | MediaPipe Face Landmarker 0.10.18 | `[DONE]` | `features.py`; protobuf pinned 4.25.3. |
| SI-2 | Attention-LSTM ONNX (1×30×10 → 4) | `[DONE]` | `models\fatigue_lstm.onnx`. |
| SI-3 | ONNX Runtime (CPU) | `[DONE]` | `classifier.py`. |
| SI-4 | OpenCV (camera, CLAHE, clip writing) | `[TODO]` | Not used yet. |
| SI-5 | Bleak (BLE to Dot) | `[PARTIAL]` | `ble_receiver.py`; UUIDs match the working firmware; version pinned in FYP-II. |
| SI-6 | SQLite (local queue) | `[PARTIAL]` | `server\db.py` stores alerts; not a sync queue. |
| SI-7 | Paho MQTT | `[TODO]` | Replaced by HTTP+WS in prototype. |
| SI-8 | FastAPI cloud services | `[DONE]` (prototype) | `server\app.py`. |
| SI-9 | PostgreSQL cloud DB | `[TODO]` | SQLite stands in for FYP-I. |
| SI-10 | Fleet Dashboard (static → React) | `[DONE]` (React already) | `web\` — ahead of the SRS's "static in FYP-I" plan. |
| SI-11 | Mobile app (React Native) | `[TODO]` | Not started. |
| HI-1/2 | RGB + NoIR 850 nm cameras | `[BLOCKED]` | Equipment pending. |
| HI-3/4 | LockStep Dot (ESP32 + MPU6050) | `[DONE]` | **Working** — AI-Thinker ESP32-CAM + MPU6050 running `LockStep_IMU v3-batt` (source: `d:\FYP\project\esp\firmware\firmware.ino`). |
| HI-5 | Dot power (18650/TP4056/MT3608) | `[PARTIAL]` | Power chain still pending, but the Dot now **reads its pack**: ADC1 GPIO32 divider (`ENABLE_BATTERY`) → `batt` % in the packet + `[BATT]` serial log. Set `BATT_DIV_RATIO`/`BATT_V_FULL`/`BATT_V_EMPTY` for the real cell. |
| HI-6 | GPS receiver (u-blox, NMEA) | `[BLOCKED]` | Not present → FR-16/FR-20 blocked. |
| HI-7 | Buzzer + red/blue LED | `[BLOCKED]` | Plan fields only. |
| HI-8 | Speaker | `[PARTIAL]` | Sink injectable; real TTS engine not connected. |
| HI-9 | 4G LTE modem | `[BLOCKED]` | Equipment pending. |
| CI-1 | Dot → Guard over BLE GATT notifications | `[PARTIAL]` | Dot-side GATT notify works; host `ble_receiver.py` not yet run against it. |
| CI-2 | Alerts + 30 s heartbeat over encrypted MQTT | `[TODO]` | WS heartbeat not implemented; MQTT `[TODO]`. |
| UI-1 | Red LED alarm / blue LED unavailable | `[TODO]` | LED is a plan string; no GPIO. |
| UI-2 | Consistent title/user/nav per screen | `[PARTIAL]` | Title + fixed left nav `[DONE]`; signed-in user `[TODO]` (no auth). |
| UI-3 | Alert levels use text label + colour | `[DONE]` | Badges show words (CLEAR/WARNING/EMERGENCY/OFFLINE) + colour. |
| UI-4 | Show last-update time | `[PARTIAL]` | "Last update" via alert age; per-row timestamps not everywhere. |
| UI-5 | Irreversible actions ask for confirmation | `[TODO]` | SOS has no confirm dialog yet. |
| UI-6 | Error messages say what/next | `[PARTIAL]` | Empty/demo states exist; broader error UX `[TODO]`. |
| UI-7 | Mobile portrait parity with web | `[TODO]` | — |
| UI-8 | Dynamic components from live data (no fixed values) | `[DONE]` | Table/map/reports render from API state. |
| UI-9 | Evidence-only media; no live video; no cabin temperature | `[PARTIAL]` | No temperature shown `[DONE]`; "Live" modal is a **prototype-only placeholder** (see §9 mismatch). |

---

## 9. Match / mismatch report — SRS vs the other inputs

Inputs compared: the **SRS v2** (authoritative), **`defense_proposal.pdf`/`.pptx`**,
**`D:\FYP\notes.txt`**, and the **`designs\deepseek_html_20261214_bc7868.html`** mockup.

### 9.1 Defense proposal — matches
- Team, supervisor and title match ("Smart AI-Based Driver Drowsiness and Safety Monitoring
  System using Computer Vision and IoT").
- Problem statement matches SRS rationale: fatigue ≈ half of motorway accidents (NHMP), existing
  monitors "miss open-eye microsleeps and are deterministic" → SRS M4/FR-16/FR-17.
- Feature list matches SRS scope: dashboard-mounted camera, facial monitoring, eye-movement,
  head-movement, gaze/distraction detection, microsleep detection, automatic alerts, custom
  voice alerts, alert sounds, caretaker alert system with dashboard (SRS M2–M8).
- Statistics cited (54% fatal per NHMP 2014; 43.42% 2024 NHMP; WHO/UNECE 20%) are background
  only — they do not add requirements.

### 9.2 Defense proposal — does NOT match
- It calls the system "**multi-modal**"; the SRS's multimodality for **FYP-I** is vision-only
  (steering fusion is FYP-II). No contradiction, but the slide over-promises for semester 1.
- No use cases, FRs, NFRs or interfaces — it is a pitch, not a spec. **Treat slides as narrative,
  not requirements.**

### 9.3 `notes.txt` — matches
- "**Highway speed-gated detection from the Dot alone**" ≈ SRS FR-16/FR-20 (speed gate + wheel
  quiet). Maps for speed ≈ SRS GPS (HI-6).
- "**Degraded modes**" ≈ SRS FR-19 / REL-3.
- "**Headless / inference-only**" ≈ SRS USE-2 (no driver display).

### 9.4 `notes.txt` — does NOT match
- "**Hybrid YOLO + CNN + LSTM**" — the SRS uses a single **Attention-LSTM** over 10 landmark
  features (SI-2). **No YOLO anywhere in the SRS.** Do not add YOLO without an SRS change.
- "**Crash detection**" — **absent from the SRS.** Out of scope unless the SRS is revised.
- These are ideas, not requirements. Recorded here so they are not mistaken for spec.

### 9.5 HTML mockup — matches (SRS Table 67)
- Fixed left nav with **Dashboard / Map / Reports / Settings** — matches.
- Status colours **green #059669 / amber #D97706 / red #E11D48 / offline grey** — matches (ported
  into `web\src\styles.css`).
- White rounded cards, filter buttons, status badges, light theme (+ dark) — matches.

### 9.6 HTML mockup — does NOT match (deliberate corrections in our build)
- Mockup columns "**Outside 24°C / Cabin 22°C**" = **cabin temperature**, which SRS **UI-9
  forbids**. → We replaced them with **Outside = steering (quiet_s)** and **Cabin = EAR/MAR**.
- Mockup "**Live**" button opens a live camera feed → **violates BR-06 / SEC-1 / UI-9** (no live
  video to the dashboard). → We kept a clearly-labelled **prototype placeholder modal** and
  documented the conflict (see §13 open items).
- Mockup hardcodes "6 vehicles · Calgary, AB" → SRS **UI-8** requires dynamic components. → Our
  build renders from live API state (demo rows only when the backend is down, clearly flagged).
- "SIM" signal bars and "Dot" battery are **not** in the SRS but are consistent telemetry; kept.

**Net:** SRS wins on every conflict. Where the mockup conflicted, we changed the mockup, not the SRS.

---

## 10. Code inventory — canonical files and what each owns

See §1 for the tree. Ownership map (who satisfies which requirement) is embedded in the
Status/Where column of §3–§8, so there is no second list to keep in sync.

---

## 11. Archive / scattered copies — **NOT deleted** (documented only)

Per instruction "do not remove things from our project we will update the documentation instead",
none of the following were deleted **by us**. Since this list was written the project was
consolidated and the canonical root **moved to `d:\FYP\project\CORE\FYP_DDD\lockstep_v1\`** (the
older scattered copies below were removed by the author). The rows are kept as a historical record:

| Path | What it is | Keep? |
|---|---|---|
| `d:\FYP\project\CORE\FYP_DDD\lockstep_v1\` | **CANONICAL** (moved here from `…\core\lockstep\`) | Keep — work only here. |
| `d:\FYP\project\core\claude's_plan\` | Original tested core the canonical `core\` was copied from | Redundant once `core\` verified; contains `__pycache__` + a stray `all_features_fixed.csv`. |
| `d:\FYP\project\core\lockstep_v1\` | v1 design scaffold + tests (source of `app\`), incl. `V1_PROJECT.md` | **Fully redundant now** — all `.py/.yaml` are in `app\`, and `V1_PROJECT.md` was copied to `lockstep\docs\V1_PROJECT.md`. Safe to delete. |
| `d:\FYP\project\core\capsule-3889228\code\` | Code Ocean capsule (origin of the ONNX + train code) | Redundant; canonical copies live in `models\` and `training\`. |
| `d:\FYP\project\core\backup\capsule-3889228\` | Duplicate capsule **with unique training artifacts** (`train2.py`, `validate_*`, `best_lopo_model.pth`, `scaler_lopo.pkl`, the two CSVs) | **Unique content already copied into `canonical\training\`**; the folder itself is now redundant. |
| `d:\FYP\project\core\deepseek_text_20261226_18d307.txt`, `…2e0045.txt` | Prior design briefs | Historical notes only. |
| `d:\FYP\project\bluetooth-test\test.py` | Early BLE test scratch script (outside `core\`) | Historical scratch. |

Safe to delete **once you confirm** `core\` + `models\` + `training\` are complete for you. I have
**not** deleted anything.

---

## 12. The model question — "find another LSTM / SafeDriverAI? fine-tune on internet data?"

Answers, with reasoning.

**Do we need a different LSTM?** No. For the vision branch the current
`fatigue_lstm.onnx` (10 features → alert/mild/severe/yawning) is adequate and is **not** where our
edge comes from. Its upstream 99.53% (LOPO) figure is **not** reproduced and **does not describe
microsleep** (SRS §3.5.3 says so explicitly) — so we never quote it as a performance claim.
**Replacing it with SafeDriverAI or another vendor SDK would give us a black box we cannot
ablate, cannot guarantee "AI never clears an alarm" with, and cannot score against our own
false-alarm metric.** Keep the pretrained model as the *vision estimator*.

**Where the real false-alarm problem is solved** (the "beat Seeing Machines Guardian" goal):
- Vision-only thresholds cannot separate *a sleeping driver from a legitimately still one*
  (junctions, queueing, red lights). That is the exact failure mode of deterministic systems.
- Our counter is the **steering-wheel MPU microsleep signature** — long `quiet_s` **at speed**,
  collapsing `angle_std`/SRR, then a startle `jerk` on recovery — fused with face + speed +
  context. This is the **BehaviourModel** (`app\behaviour_model.py`), and it must be **trained by
  us**: no public model maps wheel-IMU microsleep + gaze + speed to a risk score, and **no public
  dataset (NTHU-DDD, YawDD, UTA-RLDD) contains steering IMU**, so they can only sanity-check the
  vision branch.
- Safety guardrails that make this comparable to a Tier-1 product: deterministic tripwire owns
  the hard alarm (FR-15/BR-01); AI is **soft evidence that can raise suspicion but never clear**
  (`fusion.Suspicion.can_clear == False`); every alarm logs fast-path evidence **and** AI score
  for replayable ablation.

**Fine-tuning on internet data — allowed vs not.**
- **Allowed now:** the CC0 pretrained weights and the public face datasets (NTHU-DDD/YawDD/
  UTA-RLDD) for **sanity-checking / fine-tuning the vision branch only**; the CCS/CC0-published
  feature CSVs already in `training\data\`.
- **NOT allowed / not possible:** training the *fusion* model on internet data — there is no
  public dataset with synchronised steering IMU + in-cabin video + speed. And the SRS/data policy
  forbids uploading real-driver footage to Colab/Kaggle (SUR-4, SEC-1). So **fusion training data
  must be recorded by us** (weak labels from the deterministic gate + manual review on
  simulator/car-park and closed-route drives). This is the honest constraint, not a shortcut.

**Recommendation:** keep the pretrained vision LSTM; **build and train our own BehaviourModel
ONNX**; run the deterministic gate in production always. That is the defensible "AI beats
deterministic" claim.

---

## 13. Open items / next steps

1. **Equipment approval pending** — the target platform (Pi 4 vs Mini PC vs laptop, and which
   cameras/GPS) is **not fixed**, so the capture and BLE layers are deliberately hardware-agnostic
   and injectable. Nothing here hard-codes a device.
2. Decide the two SRS-vs-mockup conflicts: (a) the "Live" video button (keep as prototype stub vs
   remove to satisfy UI-9/BR-06), (b) whether to log per-row last-update timestamps (UI-4).
3. Build `core\capture.py` + NoIR/CLAHE switch (FR-07/08, SI-4) once cameras arrive.
4. Build `app\notifications.py` (buzzer/LED/TTS sink) — referenced by `orchestrator._dispatch`
   TODO — and connect espeak-ng/Piper + whisper.cpp tiny (FR-21, USE-3).
5. Build `core\distraction_monitor.py` (iris gaze-off-road) (FR-12).
6. Build evidence recorder + upload (FR-26/27/28/40, M6).
7. Add auth/roles to `server\` (FR-32, BR-10, SEC-3/4) and the offline queue + MQTT publish
   (FR-29/30, CI-2).
8. Train the BehaviourModel ONNX and run the deterministic-vs-AI ablation (V1_PROJECT.md §5/§6).
9. Build the Dot's pack divider on **GPIO32** (R_top/R_bot + 100 nF to GND), set `BATT_DIV_RATIO`/
   `BATT_V_FULL`/`BATT_V_EMPTY` to the real cell, and confirm the reported `batt` % against a
   multimeter at two charge levels (see `core\FIRMWARE_NOTES.md`). Then surface `batt %` in the
   dashboard's existing `dot_battery` field (already in `server\db.py` + `web\src\App.jsx`).

---

## 14. Provenance

- SRS v2 (authoritative): `D:\FYP\LockStep_Guard_SRS_and_Design_Document_v2.docx`.
- Defense deck: `D:\FYP\defense_proposal.pptx` / `.pdf`.
- Project plan: `D:\FYP\LockStep-Guard_Project-Plan.docx`.
- Model origin: Code Ocean capsule 3889228 by Linxi Shi (CC0 1.0), `…/capsule-3889228/tree/v1`.
- v1 design rationale: `d:\FYP\project\CORE\FYP_DDD\lockstep_v1\docs\V1_PROJECT.md`.
- Dot firmware (working): release sketch `d:\FYP\project\esp\firmware\firmware.ino` (`LockStep_IMU v3-batt`, flash this one; `commands.txt` beside it). Dev copy: `d:\FYP\project\esp\SteeringRelay\v1.ino`.
- Dashboard style reference: `d:\FYP\project\designs\deepseek_html_20261214_bc7868.html`.
