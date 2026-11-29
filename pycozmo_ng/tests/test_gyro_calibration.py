"""Tests for gyro bias calibration (COZMO-91).

The engine's ``RobotGyroDriftDetector`` only *detects* drift; this module turns
its stationary gate into a usable running-mean bias. These tests pin the
accumulate/reset/correct behaviour and the conservative NVRAM seed parsing.
"""

import struct
from types import SimpleNamespace

import pytest

from pycozmo_ng.sensors.gyro_calibration import (
    STATIONARY_GYRO_GATE_RADPS,
    GyroCalibration,
    GyroCalibrationRetriever,
)
from pycozmo_ng.util.util import Vector3


def test_accumulates_mean_while_stationary():
    cal = GyroCalibration(window=3)
    bias = Vector3(0.01, -0.02, 0.005)  # small, below the 10 deg/s gate
    for _ in range(3):
        cal.update(bias)
    assert cal.bias_xyz == (bias.x, bias.y, bias.z)
    assert cal.samples == 0  # accumulator restarted after publishing


def test_partial_window_does_not_publish():
    cal = GyroCalibration(window=5)
    cal.update(Vector3(0.01, 0.0, 0.0))
    cal.update(Vector3(0.01, 0.0, 0.0))
    assert cal.bias_xyz == (0.0, 0.0, 0.0)
    assert cal.samples == 2


def test_motion_resets_accumulator():
    cal = GyroCalibration(window=5)
    cal.update(Vector3(0.01, 0.0, 0.0))
    cal.update(Vector3(0.01, 0.0, 0.0))
    # A moving sample clears the partial accumulator.
    cal.update(Vector3(0.01, 0.0, 0.0), robot_moving=True)
    assert cal.samples == 0
    assert cal.bias_xyz == (0.0, 0.0, 0.0)


def test_fast_turn_is_not_stationary():
    cal = GyroCalibration(window=5)
    fast = Vector3(STATIONARY_GYRO_GATE_RADPS * 2, 0.0, 0.0)
    assert not cal.is_stationary(fast)
    cal.update(fast)
    assert cal.samples == 0


def test_correct_subtracts_bias():
    cal = GyroCalibration(window=1, seed=(0.0, 0.0, 0.0))
    cal.update(Vector3(0.02, 0.03, -0.01))
    corrected = cal.correct(Vector3(0.05, 0.06, 0.02))
    assert corrected.x_y_z == (
        abs(0.05 - 0.02),
        abs(0.06 - 0.03),
        abs(0.02 - -0.01),
    )


def test_seed_sets_initial_bias():
    cal = GyroCalibration(seed=(0.1, 0.2, 0.3))
    assert cal.bias_xyz == (0.1, 0.2, 0.3)


def test_reset_clears_bias_and_accumulator():
    cal = GyroCalibration(window=5, seed=(0.1, 0.2, 0.3))
    cal.update(Vector3(0.01, 0.0, 0.0))
    cal.reset()
    assert cal.bias_xyz == (0.0, 0.0, 0.0)
    assert cal.samples == 0


def test_retriever_accepts_only_12_byte_payload():
    good = list(struct.pack("<3f", 0.01, -0.02, 0.03))
    bias = GyroCalibrationRetriever._parse_bias(good)
    assert bias is not None
    assert bias.x_y_z == pytest.approx((0.01, -0.02, 0.03))


def test_retriever_rejects_unknown_length():
    # 4 bytes (IMUInfo-style single float) and 24 bytes are not a 3-float bias.
    assert GyroCalibrationRetriever._parse_bias(list(struct.pack("<f", 1.0))) is None
    assert GyroCalibrationRetriever._parse_bias([0] * 24) is None
    assert GyroCalibrationRetriever._parse_bias([]) is None


class _FakeClient:
    """Minimal client: records handlers and replays a dispatched event."""

    def __init__(self):
        self.handlers = {}
        self.gyro = Vector3(0.0, 0.0, 0.0)
        self.accel = Vector3(0.0, 0.0, 9.8)
        self.robot_moving = False
        self.pose_pitch = SimpleNamespace(radians=0.0)
        self.pose = SimpleNamespace(rotation=SimpleNamespace(angle_z=SimpleNamespace(radians=0.0)))

    def add_handler(self, evt, f, one_shot=False):
        self.handlers.setdefault(evt, []).append(f)

    def dispatch(self, evt, *args):
        for f in self.handlers.get(evt, []):
            f(*args)


def test_brain_setup_sensors_feeds_gyro_calibration():
    from pycozmo_ng import event
    from pycozmo_ng.brain import Brain

    brain = Brain()
    cli = _FakeClient()
    brain.cli = cli
    brain.setup_sensors()

    assert event.EvtRobotStateUpdated in cli.handlers
    # Default gyro window is 50 still samples.
    for _ in range(50):
        cli.gyro = Vector3(0.01, 0.0, 0.0)
        cli.dispatch(event.EvtRobotStateUpdated, cli)
    assert brain.body_attitude.bias_xyz == pytest.approx((0.01, 0.0, 0.0))


def test_setup_sensors_is_idempotent_per_client():
    from pycozmo_ng import event
    from pycozmo_ng.brain import Brain

    brain = Brain()
    cli = _FakeClient()
    brain.cli = cli
    brain.setup_sensors()
    brain.setup_sensors()  # second call must not double-register
    assert len(cli.handlers[event.EvtRobotStateUpdated]) == 1
