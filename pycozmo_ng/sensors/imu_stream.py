"""High-rate IMU sample buffer (COZMO-92).

``imuDataChunk`` (0xBF) carries eight buffered samples per packet, channel-major
(``accel_x[8]`` … ``gyro_z[8]``). :class:`ImuStream` fans that back out into a
per-sample history the attitude filter (COZMO-93) can consume, newest last.

The chunk has no per-sample timestamp (the 3 trailing bytes are unidentified —
COZMO-DOC-27), so samples are ordered, not time-stamped; consumers that need a
dt use the nominal IMU rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from pycozmo_ng.util.util import Vector3

__all__ = ["ImuSample", "ImuStream"]

#: Samples kept per axis history (8 samples/packet * a few packets).
DEFAULT_MAXLEN = 256


@dataclass
class ImuSample:
    """One high-rate sample: accelerometer + gyro in the body frame."""

    accel: Vector3
    gyro: Vector3


class ImuStream:
    """Rolling history of high-rate IMU samples from ``imuDataChunk`` packets."""

    def __init__(self, maxlen: int = DEFAULT_MAXLEN) -> None:
        self._samples: deque[ImuSample] = deque(maxlen=maxlen)

    def on_imu_data(self, cli, pkt) -> None:
        """Client packet handler for ``ImuDataChunk`` (0xBF)."""
        del cli
        for i in range(len(pkt.accel_x)):
            accel = Vector3(pkt.accel_x[i], pkt.accel_y[i], pkt.accel_z[i])
            gyro = Vector3(pkt.gyro_x[i], pkt.gyro_y[i], pkt.gyro_z[i])
            self._samples.append(ImuSample(accel=accel, gyro=gyro))

    @property
    def samples(self) -> tuple[ImuSample, ...]:
        """All buffered samples, oldest first."""
        return tuple(self._samples)

    def latest(self) -> ImuSample | None:
        """The most recent sample, or ``None`` if nothing has arrived."""
        return self._samples[-1] if self._samples else None

    def clear(self) -> None:
        """Drop all buffered samples."""
        self._samples.clear()
