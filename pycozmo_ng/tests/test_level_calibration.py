"""Tests for automatic level calibration (COZMO-93).

The calibrator captures the mean roll/pitch while the body rests still at
startup, then reports deviation so a level robot reads 0/0.
"""

import math

import pytest

from pycozmo_ng.sensors.level_calibration import LevelCalibrator
from pycozmo_ng.util.util import Vector3

STILL = Vector3(0.0, 0.0, 0.0)


def test_not_calibrated_initially():
    cal = LevelCalibrator(window=3)
    assert not cal.calibrated
    assert cal.roll_offset == 0.0
    assert cal.pitch_offset == 0.0


def test_partial_window_does_not_freeze():
    cal = LevelCalibrator(window=3)
    cal.observe(0.01, -0.02, STILL)
    cal.observe(0.01, -0.02, STILL)
    assert not cal.calibrated
    assert cal.samples == 2
    # Offsets still zero -> raw passes through.
    assert cal.calibrate(0.01, -0.02) == (0.01, -0.02)


def test_freezes_mean_after_window():
    cal = LevelCalibrator(window=3)
    for _ in range(3):
        cal.observe(0.02, -0.01, STILL)
    assert cal.calibrated
    assert cal.roll_offset == pytest.approx(0.02)
    assert cal.pitch_offset == pytest.approx(-0.01)
    assert cal.samples == 0  # accumulator restarted


def test_calibrate_subtracts_offset():
    cal = LevelCalibrator(window=1)
    cal.observe(0.02, -0.01, STILL)  # level reference
    roll, pitch = cal.calibrate(0.02, -0.01)
    assert roll == pytest.approx(0.0)
    assert pitch == pytest.approx(0.0)
    # A real tilt is reported relative to the reference.
    roll, pitch = cal.calibrate(0.10, 0.05)
    assert roll == pytest.approx(0.08)
    assert pitch == pytest.approx(0.06)


def test_motion_resets_accumulator():
    cal = LevelCalibrator(window=3)
    cal.observe(0.02, -0.01, STILL)
    cal.observe(0.02, -0.01, STILL)
    cal.observe(0.02, -0.01, STILL, robot_moving=True)
    assert cal.samples == 0
    assert not cal.calibrated


def test_fast_turn_is_not_still():
    cal = LevelCalibrator(window=3)
    fast = Vector3(1.0, 0.0, 0.0)
    assert not cal.is_still(fast)
    cal.observe(0.0, 0.0, fast)
    assert cal.samples == 0


def test_reset_re_captures():
    cal = LevelCalibrator(window=1)
    cal.observe(0.02, -0.01, STILL)
    assert cal.calibrated
    cal.reset()
    assert not cal.calibrated
    assert cal.roll_offset == 0.0
    cal.observe(0.05, 0.03, STILL)
    assert cal.calibrated
    assert cal.roll_offset == pytest.approx(0.05)
    assert cal.pitch_offset == pytest.approx(0.03)


def test_level_robot_reads_zero():
    # A level robot with a fixed mount offset: raw roll/pitch are constant, so
    # after calibration the deviation is exactly zero.
    raw_roll = math.radians(0.8)
    raw_pitch = math.radians(-0.55)
    cal = LevelCalibrator(window=5)
    for _ in range(5):
        cal.observe(raw_roll, raw_pitch, STILL)
    roll, pitch = cal.calibrate(raw_roll, raw_pitch)
    assert roll == pytest.approx(0.0)
    assert pitch == pytest.approx(0.0)


class _FakeClient:
    def __init__(self):
        self.handlers = {}
        self.gyro = Vector3(0.0, 0.0, 0.0)
        # A level robot's head-mounted accel reads gravity split across axes.
        self.accel = Vector3(-4090.0, -135.0, 8727.0)
        self.robot_moving = False
        from types import SimpleNamespace

        self.pose_pitch = SimpleNamespace(radians=math.radians(-0.55))
        self.pose = SimpleNamespace(rotation=SimpleNamespace(angle_z=SimpleNamespace(radians=0.0)))

    def add_handler(self, evt, f, one_shot=False):
        self.handlers.setdefault(evt, []).append(f)

    def dispatch(self, evt, *args):
        for f in self.handlers.get(evt, []):
            f(*args)


def test_brain_calibrates_level_into_attitude():
    from pycozmo_ng import event
    from pycozmo_ng.brain import Brain

    brain = Brain()
    brain.level_calibration = LevelCalibrator(window=3)
    cli = _FakeClient()
    brain.cli = cli
    brain.setup_sensors()

    for _ in range(3):
        cli.dispatch(event.EvtRobotStateUpdated, cli)

    assert brain.level_calibration.calibrated
    # The fixed mount/pitch offset is removed -> a level robot reads ~0/0.
    assert brain.attitude.roll_deg == pytest.approx(0.0, abs=1e-6)
    assert brain.attitude.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert brain.frame_state.body_roll_rad == pytest.approx(0.0, abs=1e-6)
