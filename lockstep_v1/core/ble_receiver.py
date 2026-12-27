# ble_receiver.py
"""
Host-side BLE receiver for the LockStep Dot.

Connects to device "LockStep_IMU", subscribes to the TX notify characteristic,
and forwards each raw packet to pipeline.on_imu_packet(buf, now).
Packet layout, CRC, sequence tracking and staleness all live in ble_packet.py
and pipeline.py, not here.

Requires: pip install bleak

Usage:
    async def main():
        rx = BleReceiver(pipeline)
        await rx.run()
    asyncio.run(main())
"""
import asyncio
import time

from bleak import BleakClient, BleakScanner

SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
TX_CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
DEVICE_NAME = "LockStep_IMU"


class BleReceiver:
    def __init__(self, pipeline, device_name=DEVICE_NAME, on_status=None,
                 scan_timeout_s=15.0, reconnect_delay_s=2.0):
        self.pipeline = pipeline
        self.device_name = device_name
        self.on_status = on_status
        self.scan_timeout_s = scan_timeout_s
        self.reconnect_delay_s = reconnect_delay_s
        self._running = True
        self._disconnected = asyncio.Event()

    def _notify(self, _sender, data: bytearray):
        self.pipeline.on_imu_packet(bytes(data), time.time())

    def _on_disconnect(self, _client):
        self._disconnected.set()

    def _status(self, s):
        if self.on_status:
            self.on_status(s)
        else:
            print(f"[ble] {s}")

    async def _find(self):
        while self._running:
            self._status(f"scanning for {self.device_name}")

            def match(device, adv):
                if adv.local_name == self.device_name:
                    return True
                uuids = [u.lower() for u in (adv.service_uuids or [])]
                return SERVICE_UUID in uuids

            device = await BleakScanner.find_device_by_filter(
                match, timeout=self.scan_timeout_s)
            if device is not None:
                return device
            self._status("scan timeout, retrying")
        return None

    async def run(self):
        while self._running:
            device = await self._find()
            if device is None:
                return
            self._status(f"found {device.name} [{device.address}]")
            self._disconnected.clear()
            try:
                async with BleakClient(
                    device,
                    disconnected_callback=self._on_disconnect,
                    timeout=20,
                ) as client:
                    self._status("connected")
                    await client.start_notify(TX_CHAR_UUID, self._notify)
                    await self._disconnected.wait()
                    self._status("disconnected")
            except Exception as e:
                self._status(f"connection error: {e!r}")
            if self._running:
                await asyncio.sleep(self.reconnect_delay_s)

    def stop(self):
        self._running = False
