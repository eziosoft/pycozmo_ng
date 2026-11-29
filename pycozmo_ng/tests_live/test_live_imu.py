"""Live high-rate IMU check (COZMO-92) — read-only, never moves the robot.

Run on the robot network (Mac joined to the Cozmo AP, or on the Pi)::

    pytest pycozmo_ng/tests_live/test_live_imu.py -v -s

Skips when the robot is unreachable, and also skips (with a diagnostic) when no
``imuDataChunk`` arrives — that itself is the answer to "is ImuRequest required /
what duration unit?". The first chunk's values and trailing bytes are printed so
the channel order and the 3 unknown bytes can be confirmed against COZMO-DOC-27.
"""

from __future__ import annotations

import math
import time

import pytest

from pycozmo_ng.protocol import protocol_encoder as pe


def test_high_rate_imu_streams(cozmo):
    cli = cozmo._brain.cli
    chunks: list = []
    cli.add_handler(pe.ImuDataChunk, lambda _cli, pkt: chunks.append(pkt))

    try:
        cli.conn.send(pe.ImuRequest(duration=2.0))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ImuRequest send failed: {exc!r}")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not chunks:
        time.sleep(0.1)

    if not chunks:
        pytest.skip("no imuDataChunk (0xBF) within 5s — ImuRequest unit/format may differ")

    pkt = chunks[0]
    assert len(pkt.accel_x) == 8
    accel0 = (pkt.accel_x[0], pkt.accel_y[0], pkt.accel_z[0])
    gyro0 = (pkt.gyro_x[0], pkt.gyro_y[0], pkt.gyro_z[0])
    print(f"\n0xBF chunks: {len(chunks)}")
    print(f"accel[0] = {accel0}  |a| = {math.sqrt(sum(v * v for v in accel0)):.4f}")
    print(f"gyro[0]  = {gyro0}  |w| = {math.sqrt(sum(v * v for v in gyro0)):.5f}")
    print(f"trailing bytes = {(pkt.unknown0, pkt.unknown1, pkt.unknown2)}")
    assert all(math.isfinite(v) for v in accel0 + gyro0)
