"""Gyro bias calibration — running mean over stationary samples.

Cozmo's gyro (``RobotState.gyro``, body-frame, assumed rad/s) has a non-zero
MEMS bias that grows with temperature. The engine estimates it at runtime
(``RobotGyroDriftDetector`` in ``libcozmoEngine.so``): it watches the gyro while
the robot is known to be still and flags a drift once the integrated angle
exceeds a threshold. This module keeps the engine's *stationary gate* but turns
the detector into a usable running-mean bias that :meth:`GyroCalibration.correct`
subtracts from raw samples — which is what the attitude filter and the cube
motion gate need.

Engine reference (Ghidra / objdump virtual addresses):

- ``RobotGyroDriftDetector::DetectGyroDrift`` (``0xbb8dc8``) and
  ``::DetectBias`` (``0xbb9294``): stationary gate ``|gyro| < 0.1745 rad/s``
  (10 deg/s), bias-detect deltas 0.1 deg / 0.05 deg, large-rotation gate
  0.8 rad/s. Look-back window ``kNumImuDataToLookBackPet/Face = 5``.
- NVRAM ``NVEntry_IMUInfo`` (``0x80000006``) unpacks to a single float;
  ``NVEntry_IMUAverages`` (``0xC0000004``) holds factory averages — read here as
  an optional seed by :class:`GyroCalibrationRetriever`.

The gyro's units are not independently verified (see
``vision/cube_motion_gate.py``); the engine's thresholds are rad/s, so the bias
is a *relative* correction, not an absolute calibration. The 3 trailing bytes of
the high-rate ``imuDataChunk`` and the accel/gyro channel order still need a
live check (see tracker page COZMO-DOC-27).
"""

from __future__ import annotations

import struct
from threading import Event

from pycozmo_ng.logger import logger
from pycozmo_ng.protocol import protocol_encoder
from pycozmo_ng.util.util import Vector3

__all__ = [
    "BIAS_DETECT_DELTA_RAD",
    "LARGE_ROTATION_GATE_RADPS",
    "RAD_TO_DEG",
    "STATIONARY_GYRO_GATE_RADPS",
    "GyroCalibration",
    "GyroCalibrationRetriever",
]

#: Stationary gate from ``DetectGyroDrift`` — 10 deg/s in rad/s.
STATIONARY_GYRO_GATE_RADPS = 0.1745329201221466

#: Above this the robot is treated as deliberately rotating, never as bias.
LARGE_ROTATION_GATE_RADPS = 0.8

#: Smallest integrated-angle change the engine treats as real (0.1 deg).
BIAS_DETECT_DELTA_RAD = 0.001745329238474369

#: rad -> deg (engine ``0x51ce3c``).
RAD_TO_DEG = 57.29578018188477


class GyroCalibration:
    """Running-mean gyro bias, sampled only while the robot is stationary.

    Feed it every ``RobotState`` via :meth:`update`; read the current estimate
    from :attr:`bias` and remove it from a raw sample with :meth:`correct`.
    The accumulator resets whenever the robot is moving or turning faster than
    the stationary gate, so motion never pollutes the estimate.

    Args:
        window: Stationary samples to average before the bias is published.
            At the ~10 Hz ``RobotState`` rate, 50 ≈ 5 s.
        stationary_gate_radps: Magnitude below which a sample counts as still.
        seed: Optional initial bias (e.g. from NVRAM) as an ``(x, y, z)`` tuple.
    """

    def __init__(
        self,
        window: int = 50,
        stationary_gate_radps: float = STATIONARY_GYRO_GATE_RADPS,
        seed: tuple[float, float, float] | None = None,
    ) -> None:
        self._window = max(1, int(window))
        self._gate = float(stationary_gate_radps)
        self._bias = Vector3(*seed) if seed is not None else Vector3(0.0, 0.0, 0.0)
        self._sum = Vector3(0.0, 0.0, 0.0)
        self._count = 0

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def is_stationary(self, gyro: Vector3, robot_moving: bool = False) -> bool:
        """True when the sample should feed the bias estimate.

        A sample is usable only when the wheels are still *and* the measured
        rate is below the stationary gate (the engine's ``DetectGyroDrift``
        gate). Squ-magnitude avoids a needless ``sqrt``.
        """
        if robot_moving:
            return False
        return (gyro.x * gyro.x + gyro.y * gyro.y + gyro.z * gyro.z) <= self._gate * self._gate

    def update(self, gyro: Vector3, robot_moving: bool = False) -> None:
        """Fold one ``RobotState`` gyro sample into the estimate.

        While stationary the sample is accumulated; once ``window`` samples are
        collected the mean becomes the published :attr:`bias` and the
        accumulator restarts. Any moving/too-fast sample clears the accumulator
        so a turn never biases the estimate.
        """
        if not self.is_stationary(gyro, robot_moving):
            self._reset_accumulator()
            return
        self._sum = self._sum + gyro
        self._count += 1
        if self._count >= self._window:
            self._bias = self._sum / self._count
            self._reset_accumulator()

    def correct(self, gyro: Vector3) -> Vector3:
        """Return ``gyro`` with the current bias removed."""
        return gyro - self._bias

    def reset(self) -> None:
        """Zero the bias and clear the accumulator."""
        self._bias = Vector3(0.0, 0.0, 0.0)
        self._reset_accumulator()

    def _reset_accumulator(self) -> None:
        self._sum = Vector3(0.0, 0.0, 0.0)
        self._count = 0

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def bias(self) -> Vector3:
        """The current bias estimate (rad/s, body frame)."""
        return self._bias

    @property
    def bias_xyz(self) -> tuple[float, float, float]:
        """The bias as a plain ``(x, y, z)`` tuple."""
        return self._bias.x_y_z

    @property
    def samples(self) -> int:
        """Samples accumulated toward the next publish (0..window-1)."""
        return self._count


class GyroCalibrationRetriever:
    """Best-effort read of the factory gyro bias from NVRAM.

    Reads ``NVEntry_IMUAverages`` with the same ``NvStorageOp`` pattern as
    :class:`~pycozmo_ng.vision.calibration.camera_calibration.CameraCalibrationRetriever`.
    The entry's exact layout is **unverified**; only a 12-byte payload (three
    little-endian floats) is accepted as a bias seed. Anything else is logged
    and ignored, so a wrong guess can never poison the estimate.
    """

    def __init__(self, client) -> None:
        self.client = client
        self._data: list[int] = []
        self._event = Event()
        self._success = False

    def get_bias(self, timeout: float = 10.0) -> Vector3 | None:
        """Return the NVRAM gyro bias, or ``None`` if unavailable/unrecognised."""
        logger.info("Requesting gyro bias (IMUAverages) from Cozmo...")
        self._data = []
        self._event.clear()
        self._success = False

        self.client.add_handler(protocol_encoder.NvStorageOpResult, self._on_nv_result)
        try:
            pkt = protocol_encoder.NvStorageOp(
                tag=protocol_encoder.NvEntryTag.NVEntry_IMUAverages,
                length=1,
                op=protocol_encoder.NvOperation.NVOP_READ,
            )
            self.client.conn.send(pkt)
            if not self._event.wait(timeout=timeout):
                logger.warning("Timeout waiting for gyro bias (IMUAverages)")
                return None
        except Exception as e:  # noqa: BLE001
            logger.exception("Error retrieving gyro bias: %s", e)
            return None

        if not self._success or not self._data:
            return None
        return self._parse_bias(self._data)

    def _on_nv_result(self, cli, pkt) -> None:
        del cli
        if pkt.tag != protocol_encoder.NvEntryTag.NVEntry_IMUAverages:
            return
        if pkt.data:
            self._data.extend(pkt.data)
        if pkt.result != protocol_encoder.NvResult.NV_MORE:
            self._success = pkt.result == protocol_encoder.NvResult.NV_OKAY
            self._event.set()

    @staticmethod
    def _parse_bias(data: list[int]) -> Vector3 | None:
        """Accept only a 12-byte (3 float) payload; log and skip anything else."""
        raw = bytes(data)
        if len(raw) != 12:
            logger.debug("IMUAverages: %d bytes, layout unverified — ignoring as seed", len(raw))
            return None
        bx, by, bz = struct.unpack("<3f", raw)
        logger.info("Gyro bias seed from NVRAM: (%.5f, %.5f, %.5f) rad/s", bx, by, bz)
        return Vector3(bx, by, bz)
