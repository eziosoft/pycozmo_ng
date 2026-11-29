"""Body attitude (roll, pitch, yaw) — the one deep module for how Cozmo's
body is tilted (COZMO-90/91/93).

Three concerns used to be smeared across three shallow classes with the
orchestration sequence living in ``Brain``: the gyro bias, the startup level
reference, and the smoothed attitude. This module composes them behind one
small interface so the sequence has a single home:

* :class:`~pycozmo_ng.sensors.gyro_calibration.GyroCalibration` — running-mean
  gyro bias over still samples.
* :class:`~pycozmo_ng.sensors.level_calibration.LevelCalibrator` — the startup
  level reference (roll/pitch offset), so a level robot reads 0/0.
* :class:`~pycozmo_ng.sensors.attitude.AttitudeEstimator` — the smoothed
  roll/pitch/yaw holder.

Feed it one ``RobotState`` per call via :meth:`update`; read the corrected
attitude through ``roll``/``pitch``/``yaw`` (radians) or ``*_deg``. The body
roll/pitch the vision frame stage tilts cube measurements by is published into
the injected ``FrameState`` *inside* :meth:`update`, so there is exactly one
writer and no ordering contract between event handlers.

Pitch/yaw come from the pose (the firmware-fused orientation the engine itself
uses); roll comes from the accelerometer (the head only pitches, never rolls).
Call :meth:`reset` after a pick-up/put-down to re-capture the level reference.
"""

from __future__ import annotations

from pycozmo_ng.sensors.attitude import AttitudeEstimator
from pycozmo_ng.sensors.gyro_calibration import GyroCalibration
from pycozmo_ng.sensors.level_calibration import LevelCalibrator
from pycozmo_ng.util.util import Vector3
from pycozmo_ng.vision.frame_state import FrameState

__all__ = ["BodyAttitude"]


class BodyAttitude:
    """Fused body attitude, fed one ``RobotState`` at a time.

    Args:
        frame_state: The typed frame container; :meth:`update` publishes the
            body roll/pitch the frame stage reads into it.
        alpha: Attitude smoothing in ``[0, 1]`` — ``0`` passes samples through
            (default; the pose is already smooth).
    """

    def __init__(self, frame_state: FrameState, *, alpha: float = 0.0) -> None:
        self._frame_state = frame_state
        self._gyro = GyroCalibration()
        self._level = LevelCalibrator()
        self._attitude = AttitudeEstimator(alpha=alpha)

    def update(
        self,
        gyro: Vector3,
        accel: Vector3,
        pose_pitch_rad: float,
        pose_yaw_rad: float,
        robot_moving: bool = False,
    ) -> None:
        """Fold one ``RobotState`` in and publish the corrected attitude.

        Updates the gyro bias, derives raw roll from the accelerometer, feeds
        the level reference, then stores the smoothed roll/pitch/yaw and writes
        body roll/pitch into the frame state. ``robot_moving`` (wheels still +
        body gyro gate) keeps motion out of the gyro/level references.
        """
        self._gyro.update(gyro, robot_moving=robot_moving)
        roll_raw = AttitudeEstimator.roll_from_accel(accel.x, accel.y, accel.z)
        self._level.observe(roll_raw, pose_pitch_rad, gyro, robot_moving=robot_moving)
        roll, pitch = self._level.calibrate(roll_raw, pose_pitch_rad)
        self._attitude.update(pitch, pose_yaw_rad, roll)
        self._frame_state.body_roll_rad = self._attitude.roll
        self._frame_state.body_pitch_rad = self._attitude.pitch

    def reset(self) -> None:
        """Drop the gyro bias and level reference and re-capture on the next
        still window (call after a pick-up/put-down somewhere new)."""
        self._gyro.reset()
        self._level.reset()
        self._attitude.reset()

    @property
    def roll(self) -> float:
        """Roll about body +X (radians, positive = rolled right)."""
        return self._attitude.roll

    @property
    def pitch(self) -> float:
        """Pitch about body +Y (radians, positive = nose up)."""
        return self._attitude.pitch

    @property
    def yaw(self) -> float:
        """Yaw about body +Z (radians)."""
        return self._attitude.yaw

    @property
    def roll_deg(self) -> float:
        return self._attitude.roll_deg

    @property
    def pitch_deg(self) -> float:
        return self._attitude.pitch_deg

    @property
    def yaw_deg(self) -> float:
        return self._attitude.yaw_deg

    @property
    def bias_xyz(self) -> tuple[float, float, float]:
        """Estimated gyro bias (rad/s, body frame) as ``(x, y, z)``."""
        return self._gyro.bias_xyz

    @property
    def calibrated(self) -> bool:
        """Whether the level reference has been frozen."""
        return self._level.calibrated
