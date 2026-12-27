# lockstep/ble_packet.py
"""
Parse LockStep Dot packets and track link health.

Packet layout (22 bytes, little-endian) -- PROPOSED. If your firmware already
sends a different layout, change ONLY the LAYOUT / scale constants below.

  off  size  field
   0    1    magic  0xA5
   1    1    flags  (bit0 = firmware applied gyro bias, bit1 = sensor clipped)
   2    2    seq    u16, increments by 1 per packet, wraps
   4    4    t_ms   u32, ESP32 millis() at the moment of the sample
   8    2    ax     i16   (+-4 g   -> 8192 LSB/g)
  10    2    ay     i16
  12    2    az     i16
  14    2    gx     i16   (+-1000 dps -> 32.8 LSB/dps)
  16    2    gy     i16
  18    2    gz     i16
  20    1    vib    u8    high-frequency accel RMS computed on the ESP32 at
                          its internal 200 Hz rate, 2 mg per LSB (0..0.51 g)
  21    1    crc8   poly 0x07 over bytes 0..20

NOTE: the default BLE payload is only 20 bytes. Negotiate a bigger MTU (bleak
and NimBLE both support it) or drop fields until it fits.
"""

import struct
from collections import deque
from dataclasses import dataclass
from typing import Optional

MAGIC = 0xA5
LAYOUT = struct.Struct('<BBHIhhhhhhBB')          # 22 bytes
ACC_LSB_PER_G = 8192.0
GYRO_LSB_PER_DPS = 32.8
VIB_G_PER_LSB = 0.002


def crc8(data: bytes, poly: int = 0x07) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


@dataclass
class ImuSample:
    seq: int
    t_dev: float          # seconds, ESP32 clock (monotonic, starts at boot)
    t_host: float         # seconds, host clock when the packet arrived
    ax: float             # g
    ay: float
    az: float
    gx: float             # deg/s
    gy: float
    gz: float
    vib_g: float          # g, HF accel RMS from the ESP32
    flags: int = 0


def encode(seq, t_ms, ax, ay, az, gx, gy, gz, vib_g=0.0, flags=0) -> bytes:
    """Used by tests / simulators (the real encoder lives in the firmware)."""
    def q(v, lsb):
        return int(max(-32768, min(32767, round(v * lsb))))
    body = struct.pack('<BBHIhhhhhhB', MAGIC, flags, seq & 0xFFFF, int(t_ms) & 0xFFFFFFFF,
                       q(ax, ACC_LSB_PER_G), q(ay, ACC_LSB_PER_G), q(az, ACC_LSB_PER_G),
                       q(gx, GYRO_LSB_PER_DPS), q(gy, GYRO_LSB_PER_DPS), q(gz, GYRO_LSB_PER_DPS),
                       int(max(0, min(255, round(vib_g / VIB_G_PER_LSB)))))
    return body + bytes([crc8(body)])


class StreamHealth:
    """Tracks sequence gaps, bad packets, device resets and staleness."""

    def __init__(self, stale_after_s: float = 1.0):
        self.stale_after_s = stale_after_s
        self.last_host: Optional[float] = None
        self.last_seq: Optional[int] = None
        self.last_t_dev: Optional[float] = None
        self.received = 0
        self.dropped = 0
        self.bad = 0
        self.resets = 0
        self._recent = deque(maxlen=200)       # 1 = received, 0 = dropped

    def parse(self, buf: bytes, t_host: float) -> Optional[ImuSample]:
        if len(buf) != LAYOUT.size or buf[0] != MAGIC or crc8(buf[:-1]) != buf[-1]:
            self.bad += 1
            return None
        (_, flags, seq, t_ms, ax, ay, az, gx, gy, gz, vib, _crc) = LAYOUT.unpack(buf)
        s = ImuSample(seq=seq, t_dev=t_ms / 1000.0, t_host=t_host,
                      ax=ax / ACC_LSB_PER_G, ay=ay / ACC_LSB_PER_G, az=az / ACC_LSB_PER_G,
                      gx=gx / GYRO_LSB_PER_DPS, gy=gy / GYRO_LSB_PER_DPS, gz=gz / GYRO_LSB_PER_DPS,
                      vib_g=vib * VIB_G_PER_LSB, flags=flags)
        self._track(s)
        return s

    def _track(self, s: ImuSample):
        if self.last_seq is not None:
            gap = (s.seq - self.last_seq) & 0xFFFF
            if self.last_t_dev is not None and s.t_dev + 0.5 < self.last_t_dev:
                self.resets += 1                       # the ESP32 rebooted
            elif gap == 0:
                pass                                   # duplicate
            elif gap > 1:
                lost = min(gap - 1, 1000)
                self.dropped += lost
                self._recent.extend([0] * min(lost, 50))
        self._recent.append(1)
        self.received += 1
        self.last_seq, self.last_t_dev, self.last_host = s.seq, s.t_dev, s.t_host

    def age(self, now: float) -> float:
        return float('inf') if self.last_host is None else now - self.last_host

    def is_stale(self, now: float) -> bool:
        return self.age(now) > self.stale_after_s

    @property
    def loss_ratio(self) -> float:
        n = len(self._recent)
        return 0.0 if n == 0 else 1.0 - sum(self._recent) / n
