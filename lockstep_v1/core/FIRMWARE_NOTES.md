# LockStep Dot firmware: the ESP32 -> host contract

**Rule: the ESP32 makes the signal clean and trustworthy. The main device interprets it.**

## Shipping firmware (VERIFIED on hardware)

Firmware: **`LockStep_IMU v3-batt`**. Flash the release sketch
**`d:\FYP\project\esp\firmware\firmware.ino`** (its `commands.txt` sits beside it; the CLI commands
use `.`, so run them from inside that folder). The same code is kept as the dev copy at
`d:\FYP\project\esp\SteeringRelay\v1.ino`. Verified on an AI-Thinker ESP32-CAM + MPU6050 breakout;
`v3-batt` adds the battery byte to the earlier `v2-debug` stream (everything else is unchanged).
The header comment of `firmware.ino` lists exactly what changed vs `v2-debug` — re-flash and update
the host (`ble_packet.py`) together.

| Constant | Value |
|---|---|
| BLE device name | `LockStep_IMU` |
| Service UUID | `4fafc201-1fb5-459e-8fcc-c5c9c331914b` |
| TX notify char UUID | `beb5483e-36e1-4688-b7f5-ea07361b26a8` |
| I2C | SDA = IO15, SCL = IO14, 100 kHz |
| MPU6050 address | 0x68 or 0x69 (WHO_AM_I at 0x75, scanned at boot) |
| Registers | PWR_MGMT_1(0x6B)=0x00; CONFIG(0x1A)=0x04 (DLPF ~21 Hz); SMPLRT_DIV(0x19)=0x04 (200 Hz); GYRO_CONFIG(0x1B)=0x10 (+-1000 dps); ACCEL_CONFIG(0x1C)=0x08 (+-4 g) |
| Sample rate | 200 Hz (`MPU_SAMPLE_US 5000`) |
| Send rate | 60 Hz (`SEND_INTERVAL_US 16667`), MTU 64, BLE power N6, CPU 80 MHz |
| Battery sense | ADC1 **GPIO32** (`BATT_ADC_PIN`), divider ratio `BATT_DIV_RATIO`, read at 1 Hz + EMA |

These UUIDs match `core\ble_receiver.py` exactly, so the host pairs with no changes.

## What the ESP32 does (and why)

1. **Anti-alias before decimating.** The MPU DLPF (CONFIG=0x04, ~21 Hz) is set first; the sensor is
   read at 200 Hz and each axis is summed, then **averaged over the samples collected since the last
   send** (≈3 samples per 60 Hz frame). Without the DLPF, road vibration (10-100+ Hz) folds into the
   steering band the host cares about.
2. **Timestamp + sequence + CRC** on every packet (layout in `ble_packet.py`). Sequence and timestamp
   are what let the host detect loss, duplicates and reboots.
3. **Vibration byte**: RMS of (accel magnitude − its ~0.5 s EMA) computed over the internal 200 Hz
   samples, quantised at **2 mg per LSB** (clamped 0..255). Lets the host reject bumps and estimate
   "car is moving" without trusting a single raw sample.
4. **Full-scale ranges**: accel +-4 g, gyro +-1000 dps (an emergency steering input can exceed 500 dps).
5. **Failsafe / simulated mode**: if no MPU answers at 0x68/0x69 (or 20 consecutive I2C reads fail),
   the Dot stops touching I2C and streams a synthetic 60 Hz heartbeat `{0,0,8192,0,0,0}` with the
   **version byte = 0x01**. Live IMU frames use **version byte = 0x00**. The host can therefore tell
   real data from a test/failsafe stream (see the `ver` field in `ble_packet.py`).
6. **Reconnect**: on disconnect it re-advertises after 300 ms; connection interval 6..12 units.
7. **Battery telemetry**: the pack divider taps into ADC1 **GPIO32** (ADC2 is dead while BLE is on,
   and 34/35/36/39 are the camera bus; GPIO32 is the unused camera PWDN line). `analogReadMilliVolts()`
   is read once per second and rolled through an EMA, then quantised to **pack % 0..100** in the packet's
   `batt` byte (`0xFF` = unknown / no divider sensed, e.g. below `BATT_V_EMPTY * 0.6`). Set
   `BATT_DIV_RATIO`, `BATT_V_FULL`, `BATT_V_EMPTY` to match your pack (defaults: ratio 2.0, 3.30–4.20 V
   ≈ a 1S Li-ion). Battery is reported in failsafe/simulated frames too.

## On the main device (needs tuning and logging, do NOT put on the ESP32)

Axis calibration, gravity/gyro fusion, reversal detection, quiet time, entropy, all thresholds.
Reasons: (a) you retune without reflashing; (b) you log the RAW stream, so every algorithm change can
be replayed on the same recorded drives (that replay is your ablation study); (c) debugging Python
beats debugging C over BLE. Bandwidth is irrelevant (23 B x 60 Hz = 1.4 kB/s).

## Packet layout (23 bytes, little-endian)

Byte 1 is the firmware **`ver`** field, **not** a bitfield of flags: `0x00` = live MPU data,
`0x01` = simulated/failsafe packet. Byte 21 is the **`batt`** pack percentage (`0xFF` = unknown).
Everything else (magic `0xA5`, seq u16, t_ms u32, six i16 axes, vib u8, crc8 poly 0x07) is parsed by
`core\ble_packet.py`, which is the single place the frame is defined.

**Host guard:** `pipeline.on_imu_packet` drops `ver != 0x00` frames (it only advances the health
counter) so the gate sees a *stale* steering stream — its lost-sensor path — instead of a fake
dead-still wheel.

## Mounting

Rigid (screws/strap), not foam tape. Anything that lets the Dot rattle adds noise that no filter
removes. The Dot can sit anywhere on the rim; the software finds the axis itself during the first
wheel turns ("turn the wheel left and right once after power-on"). Keep the wheel still for 2 s at
power-on.
