"""Attitude estimation — complementary filter over gyro + accelerometer (COZMO-93).

Cozmo's ``RobotState`` carries body-frame angular rate (gyro) and specific force
(accel). Gyro integration gives a smooth short-term orientation but drifts;
the accelerometer's gravity vector gives an absolute pitch/roll but is noisy and
useless for yaw. A complementary filter blends them: trust the gyro for the
fast term, correct pitch/roll toward gravity slowly.

Body axes are Anki's: +X forward, +Y left, +Z up. At rest level the accelerometer
reads ``+g`` on Z. Euler order is roll (about X) -> pitch (about Y) -> yaw (about Z).

This is the attitude the cube tracker needs (COZMO-90): today the camera->body
transform only knows the head servo angle, so a body that pitches or rolls (ramp,
bump, carried) skews every fused cube pose. The filter is source-agnostic —
:meth:`AttitudeEstimator.update` takes any ``(accel, gyro, dt)`` — so it can be
fed by ``RobotState`` (~10 Hz) now, or by a high-rate ``imuDataChunk`` stream
once that wire layout is verified on the robot (COZMO-92, currently reverted).
"""

from __future__ import annotations

import math

from pycozmo_ng.util.util import Vector3

__all__ = ["AttitudeEstimator"]

#: Complementary weight on the gyro term (engine-style: trust gyro short-term).
DEFAULT_ALPHA = 0.98


class AttitudeEstimator:
    """Complementary-filter attitude (roll, pitch, yaw) in radians.

    Args:
        alpha: Gyro weight in ``[0, 1]``; ``1-alpha`` is the accelerometer
            correction strength for roll/pitch. Higher = smoother, slower to
            recover from a disturbance.
    """

    def __init__(self, alpha: float = DEFAULT_ALPHA) -> None:
        self._alpha = float(alpha)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._initialised = False

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, accel: Vector3, gyro: Vector3, dt: float) -> None:
        """Fold one sample in. ``dt`` is the seconds since the previous sample.

        The first call seeds roll/pitch from gravity (yaw stays 0); later calls
        integrate the gyro and correct roll/pitch toward gravity.
        """
        if dt <= 0.0:
            return

        roll_accel, pitch_accel = self._accel_angles(accel)

        if not self._initialised:
            self._roll = roll_accel
            self._pitch = pitch_accel
            self._yaw = 0.0
            self._initialised = True
            return

        # Body rates -> Euler-angle rates (standard aerospace chain).
        sr, cr = math.sin(self._roll), math.cos(self._roll)
        tp = math.tan(self._pitch)
        roll_rate = gyro.x + (sr * tp) * gyro.y + (cr * tp) * gyro.z
        pitch_rate = cr * gyro.y - sr * gyro.z
        yaw_rate = (sr * gyro.y + cr * gyro.z) / max(0.1, abs(math.cos(self._pitch)))

        a = self._alpha
        self._roll = a * (self._roll + roll_rate * dt) + (1.0 - a) * roll_accel
        self._pitch = a * (self._pitch + pitch_rate * dt) + (1.0 - a) * pitch_accel
        self._yaw += yaw_rate * dt

    @staticmethod
    def _accel_angles(accel: Vector3) -> tuple[float, float]:
        """Roll/pitch from the gravity vector (level, +Z up, reads +g on Z)."""
        ax, ay, az = accel.x, accel.y, accel.z
        roll = math.atan2(ay, az)
        pitch = math.atan2(-ax, math.hypot(ay, az))
        return roll, pitch

    def reset(self) -> None:
        """Forget the current attitude (re-seeds on the next update)."""
        self._roll = self._pitch = self._yaw = 0.0
        self._initialised = False

    def set_yaw(self, yaw_rad: float) -> None:
        """Override yaw (e.g. from the world-map pose, COZMO-90)."""
        self._yaw = float(yaw_rad)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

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
        """Whether a first sample has seeded the filter."""
        return self._initialised
