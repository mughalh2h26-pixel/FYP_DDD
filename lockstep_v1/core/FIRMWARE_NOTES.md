# LockStep Dot firmware: what the ESP32 should and should not do

**Rule: the ESP32 makes the signal clean and trustworthy. The main device interprets it.**

## On the ESP32 (cheap, must happen at the sensor)
1. **Anti-alias before you decimate.** A 20 Hz stream with no filter folds road vibration (10-100+ Hz) into
   the steering band. Configure the MPU6050 digital low-pass filter (DLPF ~21 Hz or 10 Hz), sample internally
   at 200 Hz, **average 10 samples**, send the average at 20 Hz.
2. **Timestamp + sequence number + CRC** on every packet (layout in `ble_packet.py`). The host detects loss,
   reboots and duplicates from these.
3. **Vibration byte**: RMS of (accel magnitude - its 0.5 s moving average) over the 10 internal samples.
   Cheap; lets the host reject bumps and guess "car is moving".
4. **Full-scale ranges**: accel +-4 g, gyro +-1000 dps (an emergency steering input can exceed 500 dps).
5. Optional: gyro bias at boot (wheel still for 2 s). The host also estimates bias, so this is only a bonus.
6. Disconnect watchdog: if BLE drops, blink a status LED and keep trying to reconnect.

## On the main device (needs tuning and logging, do NOT put on the ESP32)
Axis calibration, gravity/gyro fusion, reversal detection, quiet time, entropy, all thresholds.
Reasons: (a) you retune without reflashing; (b) you log the RAW stream, so every algorithm change can be
replayed on the same recorded drives (that replay is your ablation study); (c) debugging Python beats
debugging C over BLE. Bandwidth is irrelevant (22 B x 20 Hz = 440 B/s).

## Mounting
Rigid (screws/strap), not foam tape. Anything that lets the Dot rattle adds noise that no filter removes.
The Dot can sit anywhere on the rim; the software finds the axis itself during the first wheel turns
("turn the wheel left and right once after power-on"). Keep the wheel still for 2 s at power-on.

## Sketch of the sampling loop (UNTESTED on hardware, check register values against the MPU6050 datasheet)
```cpp
// setup: PWR_MGMT_1(0x6B)=0x00; CONFIG(0x1A)=0x04 (DLPF ~21 Hz); SMPLRT_DIV(0x19)=0x04 (1 kHz/5 = 200 Hz);
//        GYRO_CONFIG(0x1B)=0x10 (+-1000 dps); ACCEL_CONFIG(0x1C)=0x08 (+-4 g)
// loop @200 Hz: read 14 bytes from 0x3B (accel, temp, gyro, big-endian int16)
//   accumulate ax..gz sums, accumulate |a| and keep a 100-sample running mean of |a| for the vib byte
//   every 10th sample: average, build packet {0xA5, flags, seq++, millis(), ax..gz, vib, crc8}, notify()
```
