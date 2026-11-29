"""Tests for the pose-fed attitude holder (COZMO-93).

Attitude comes from the robot pose (pose_pitch_rad / pose_angle_rad), not the
raw accelerometer — the engine's Robot::GetPitchAngle is pose-derived and the
accel has a fixed mount offset.
"""

import math

import pytest

from pycozmo_ng.sensors.attitude import AttitudeEstimator


def test_first_sample_sets_attitude():
    att = AttitudeEstimator()
    att.update(0.1, 0.2)
    assert att.initialised
    assert att.pitch == pytest.approx(0.1)
    assert att.yaw == pytest.approx(0.2)
    assert att.roll == pytest.approx(0.0)


def test_level_reads_zero():
    att = AttitudeEstimator()
    att.update(0.0, 0.0)
    assert att.pitch == 0.0
    assert att.roll == 0.0
    assert att.yaw == 0.0


def test_roll_is_passed_through():
    att = AttitudeEstimator()
    att.update(0.1, 0.2, roll_rad=0.3)
    assert att.roll == pytest.approx(0.3)


def test_alpha_smooths_toward_the_pose():
    att = AttitudeEstimator(alpha=0.5)
    att.update(0.0, 0.0)  # seed
    att.update(1.0, 0.0)
    assert att.pitch == pytest.approx(0.5)
    att.update(1.0, 0.0)
    assert att.pitch == pytest.approx(0.75)


def test_reset_reseeds():
    att = AttitudeEstimator()
    att.update(0.1, 0.2)
    att.reset()
    assert not att.initialised
    assert att.pitch == 0.0
    assert att.yaw == 0.0


def test_set_yaw_overrides():
    att = AttitudeEstimator()
    att.update(0.0, 0.0)
    att.set_yaw(1.2)
    assert att.yaw == pytest.approx(1.2)


def test_degrees_properties():
    att = AttitudeEstimator()
    att.update(math.pi / 2, 0.0)
    assert att.pitch_deg == pytest.approx(90.0)


def test_roll_from_accel_level_is_zero():
    # Level: gravity all on +Z (head pitch doesn't touch Y) -> roll 0.
    assert AttitudeEstimator.roll_from_accel(0.0, 0.0, 9.8) == pytest.approx(0.0)


def test_roll_from_accel_head_pitch_independent():
    # A head-mounted accel at rest splits gravity across X/Z (~25 deg) but the
    # Y (left) component stays ~0, so roll reads ~0 regardless of head pitch.
    roll = AttitudeEstimator.roll_from_accel(-4126.6, -92.2, 8694.5)
    assert roll == pytest.approx(math.radians(-0.55), abs=math.radians(0.1))


def test_roll_from_accel_positive_when_rolled_right():
    # Gravity's left (+Y) component positive -> rolled right (positive roll).
    roll = AttitudeEstimator.roll_from_accel(0.0, 9.8, 0.0)
    assert roll == pytest.approx(math.pi / 2)
