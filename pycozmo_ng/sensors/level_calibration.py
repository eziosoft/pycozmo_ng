"""Automatic "level" calibration — zero the attitude offset at rest (COZMO-93).

A level Cozmo does not read exactly 0/0: the head-mounted accelerometer has a
fixed mount offset (roll reads a fraction of a degree even when the body is
flat) and the pose carries a small pitch bias. This calibrator captures the
*level reference* — the mean roll/pitch while the robot rests still on the
floor at startup — and reports attitude as the deviation from it, so a level
robot reads 0/0 and the 3D body sits flat.

Only the **body's** stillness matters (wheels still + body gyro below the
engine's stationary gate, the same gate as :class:`GyroCalibration`); the head
may move freely. Roll is taken from the accelerometer's head-pitch-invariant Y
component and pitch from the pose (body pitch), so head animation at startup
cannot corrupt either reference.

The reference is captured once (one-shot). Call :meth:`reset` to re-capture —
e.g. after the robot is picked up and put down somewhere new.
"""

from __future__ import annotations

import math

from pycozmo_ng.logger import logger
from pycozmo_ng.sensors.gyro_calibration import STATIONARY_GYRO_GATE_RADPS
from pycozmo_ng.util.util import Vector3

__all__ = ["LevelCalibrator"]


class LevelCalibrator:
    """Captures the level roll/pitch reference and reports deviation from it.

    Feed it every ``RobotState`` via :meth:`observe` with the *raw* roll (from
    the accelerometer) and pitch (from the pose); read the corrected pair with
    :meth:`calibrate`. Until enough still samples are gathered the offsets are
    zero, so the raw attitude passes through unchanged.

    Args:
        window: Consecutive still samples to average before the reference is
            frozen. At the ~10 Hz ``RobotState`` rate, 30 ≈ 3 s.
        stationary_gate_radps: Body-gyro magnitude below which a sample counts
            as still (defaults to the engine's 10 deg/s gate).
    """

    def __init__(
        self,
        window: int = 30,
        stationary_gate_radps: float = STATIONARY_GYRO_GATE_RADPS,
    ) -> None:
        self._window = max(1, int(window))
        self._gate = float(stationary_gate_radps)
        self._sum_roll = 0.0
        self._sum_pitch = 0.0
        self._count = 0
        self._roll_offset = 0.0
        self._pitch_offset = 0.0
        self._calibrated = False

    def is_still(self, gyro: Vector3, robot_moving: bool = False) -> bool:
        """True when the body is still enough to feed the level reference.

        Wheels still *and* body-gyro magnitude below the stationary gate. The
        head is not considered — it does not affect roll or body pitch.
        """
        if robot_moving:
            return False
        return (gyro.x * gyro.x + gyro.y * gyro.y + gyro.z * gyro.z) <= self._gate * self._gate

    def observe(self, roll_raw: float, pitch_raw: float, gyro: Vector3, robot_moving: bool = False) -> None:
        """Fold one ``RobotState`` sample in.

        While the body is still and the reference is not yet frozen, the raw
        roll/pitch are accumulated; once ``window`` consecutive still samples
        are collected the mean becomes the frozen offset. Any moving/too-fast
        sample clears the accumulator so motion never pollutes the reference.
        """
        if self._calibrated:
            return
        if not self.is_still(gyro, robot_moving):
            self._reset_accumulator()
            return
        self._sum_roll += roll_raw
        self._sum_pitch += pitch_raw
        self._count += 1
        if self._count >= self._window:
            self._roll_offset = self._sum_roll / self._count
            self._pitch_offset = self._sum_pitch / self._count
            self._calibrated = True
            logger.info(
                "Level calibrated: roll offset %+.3f deg, pitch offset %+.3f deg",
                math.degrees(self._roll_offset),
                math.degrees(self._pitch_offset),
            )
            self._reset_accumulator()

    def calibrate(self, roll_raw: float, pitch_raw: float) -> tuple[float, float]:
        """Return ``(roll, pitch)`` with the frozen level offset removed."""
        return roll_raw - self._roll_offset, pitch_raw - self._pitch_offset

    def reset(self) -> None:
        """Drop the reference and re-capture on the next still window."""
        self._roll_offset = 0.0
        self._pitch_offset = 0.0
        self._calibrated = False
        self._reset_accumulator()

    def _reset_accumulator(self) -> None:
        self._sum_roll = 0.0
        self._sum_pitch = 0.0
        self._count = 0

    @property
    def calibrated(self) -> bool:
        """Whether the level reference has been frozen."""
        return self._calibrated

    @property
    def roll_offset(self) -> float:
        """Frozen roll offset (radians)."""
        return self._roll_offset

    @property
    def pitch_offset(self) -> float:
        """Frozen pitch offset (radians)."""
        return self._pitch_offset

    @property
    def samples(self) -> int:
        """Still samples accumulated toward the next capture (0..window-1)."""
        return self._count
