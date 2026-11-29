"""Body attitude (roll, pitch, yaw) from the robot pose (COZMO-93).

The engine does **not** derive attitude from the raw accelerometer:
``Robot::GetPitchAngle`` (libcozmoEngine.so ``0xbd94cc``) just returns a stored
``Radians`` that the firmware's localization fills from the fused pose. Cozmo's
accelerometer has a fixed mount offset — a level robot reads gravity split
across axes (observed live: ``accel ≈ (-4132, -89, 8718)`` at rest, i.e. ~25°
off +Z) — so an accel-derived pitch is wrong by that offset.

``RobotState`` carries the authoritative attitude: ``pose_pitch_rad`` (0 when
upright, ±π on face/back) and ``pose_angle_rad`` (yaw). Roll is not reported;
a two-wheel differential-drive robot doesn't roll, so it stays 0.

This holder is fed the pose each ``RobotState`` and exposes roll/pitch/yaw in
radians (and degrees) for the HUD, the 3D viewer tilt, and cube tracking.
"""

from __future__ import annotations

import math

__all__ = ["AttitudeEstimator"]


class AttitudeEstimator:
    """Body attitude (roll, pitch, yaw) in radians, from the robot pose.

    Args:
        alpha: Smoothing in ``[0, 1]`` — ``0`` passes the pose through
            (default; the pose is already smooth), higher eases toward it.
    """

    def __init__(self, alpha: float = 0.0) -> None:
        self._alpha = float(alpha)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._initialised = False

    def update(self, pitch_rad: float, yaw_rad: float, roll_rad: float = 0.0) -> None:
        """Fold one pose sample in (pitch, yaw from ``RobotState``; roll 0)."""
        if not self._initialised:
            self._pitch = pitch_rad
            self._yaw = yaw_rad
            self._roll = roll_rad
            self._initialised = True
            return
        a = self._alpha
        self._pitch = a * self._pitch + (1.0 - a) * pitch_rad
        self._yaw = a * self._yaw + (1.0 - a) * yaw_rad
        self._roll = a * self._roll + (1.0 - a) * roll_rad

    def reset(self) -> None:
        """Forget the current attitude (re-seeds on the next update)."""
        self._roll = self._pitch = self._yaw = 0.0
        self._initialised = False

    def set_yaw(self, yaw_rad: float) -> None:
        """Override yaw (e.g. from the world-map pose)."""
        self._yaw = float(yaw_rad)

    @property
    def roll(self) -> float:
        """Roll about body +X (radians)."""
        return self._roll

    @property
    def pitch(self) -> float:
        """Pitch about body +Y (radians, positive = nose up)."""
        return self._pitch

    @property
    def yaw(self) -> float:
        """Yaw about body +Z (radians)."""
        return self._yaw

    @property
    def roll_deg(self) -> float:
        return math.degrees(self._roll)

    @property
    def pitch_deg(self) -> float:
        return math.degrees(self._pitch)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self._yaw)

    @property
    def initialised(self) -> bool:
        """Whether a first sample has been applied."""
        return self._initialised
