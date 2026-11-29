"""Body attitude (roll, pitch, yaw) for Cozmo (COZMO-93).

Attitude comes from two complementary sources, each chosen because the other is
contaminated:

* **Pitch and yaw** come from the robot **pose** (``pose_pitch_rad`` /
  ``pose_angle_rad``) — the firmware-fused orientation the engine itself uses
  (``Robot::GetPitchAngle`` at ``libcozmoEngine.so`` ``0xbd94cc`` returns a
  pose-derived ``Radians``). ``pose_pitch_rad`` is 0 upright, +π on the back,
  −π on the face; ``pose_angle_rad`` is the heading (yaw).

* **Roll** comes from the **accelerometer**. Cozmo's accelerometer is
  head-mounted, but the head only *pitches* (about the body's left/Y axis) — it
  never *rolls*. A head-tilt rotation leaves the accelerometer's Y (left)
  component untouched, so ``roll = atan2(a_y, hypot(a_x, a_z))`` is a clean
  body roll, independent of head angle. (The same sensor's *pitch* is useless:
  at rest the head's −24.5° tilt splits gravity across X/Z and reads ~25°.)

The pose reports no roll axis (a two-wheel differential-drive robot doesn't roll
on flat ground), which is why roll has to come from the accelerometer.

This holder is fed each ``RobotState`` and exposes roll/pitch/yaw in radians
(and degrees) for the HUD, the 3D viewer tilt, and cube tracking.
"""

from __future__ import annotations

import math

__all__ = ["AttitudeEstimator"]


class AttitudeEstimator:
    """Body attitude (roll, pitch, yaw) in radians.

    Pitch/yaw are fed from the pose; roll is derived from the accelerometer via
    :meth:`roll_from_accel`.

    Args:
        alpha: Smoothing in ``[0, 1]`` — ``0`` passes samples through (default;
            the pose is already smooth), higher eases toward them.
    """

    def __init__(self, alpha: float = 0.0) -> None:
        self._alpha = float(alpha)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._initialised = False

    def update(self, pitch_rad: float, yaw_rad: float, roll_rad: float = 0.0) -> None:
        """Fold one sample in (pitch/yaw from ``RobotState``, roll from accel)."""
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

    @staticmethod
    def roll_from_accel(ax: float, ay: float, az: float) -> float:
        """Body roll (radians) from the accelerometer.

        ``roll = atan2(a_y, hypot(a_x, a_z))`` — positive = rolled right. The
        head only pitches (about Y), which leaves ``a_y`` untouched, so this is
        independent of head angle. A level robot reads ~0 (the small residual is
        a fixed mount misalignment, well under a degree).
        """
        return math.atan2(ay, math.hypot(ax, az))

    def reset(self) -> None:
        """Forget the current attitude (re-seeds on the next update)."""
        self._roll = self._pitch = self._yaw = 0.0
        self._initialised = False

    def set_yaw(self, yaw_rad: float) -> None:
        """Override yaw (e.g. from the world-map pose)."""
        self._yaw = float(yaw_rad)

    @property
    def roll(self) -> float:
        """Roll about body +X (radians, positive = rolled right)."""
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
