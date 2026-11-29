"""Tests for the complementary attitude estimator (COZMO-93)."""

import math

import pytest

from pycozmo_ng.sensors.attitude import AttitudeEstimator
from pycozmo_ng.util.util import Vector3

G = 9.8


def test_first_sample_seeds_from_gravity():
    att = AttitudeEstimator()
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 0.0), dt=0.1)
    assert att.initialised
    assert att.roll == pytest.approx(0.0)
    assert att.pitch == pytest.approx(0.0)
    assert att.yaw == 0.0


def test_accel_tilt_maps_to_roll():
    att = AttitudeEstimator()
    # +Y (left) gravity component -> roll about +X.
    att.update(Vector3(0.0, G, 0.0), Vector3(0.0, 0.0, 0.0), dt=0.1)
    assert att.roll == pytest.approx(math.pi / 2)
    assert att.pitch == pytest.approx(0.0)


def test_gyro_integrates_yaw_when_alpha_one():
    att = AttitudeEstimator(alpha=1.0)
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 0.0), dt=0.1)  # seed
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 1.0), dt=0.1)
    assert att.yaw == pytest.approx(0.1)


def test_alpha_zero_snaps_to_accel():
    att = AttitudeEstimator(alpha=0.0)
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 0.0), dt=0.1)  # seed level
    # Now gravity says tilted; alpha=0 trusts accel entirely.
    att.update(Vector3(0.0, G, 0.0), Vector3(0.0, 0.0, 0.0), dt=0.1)
    assert att.roll == pytest.approx(math.pi / 2)


def test_nonpositive_dt_is_ignored():
    att = AttitudeEstimator()
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 0.0), dt=0.0)
    assert not att.initialised


def test_set_yaw_and_reset():
    att = AttitudeEstimator()
    att.update(Vector3(0.0, 0.0, G), Vector3(0.0, 0.0, 0.0), dt=0.1)
    att.set_yaw(1.234)
    assert att.yaw == pytest.approx(1.234)
    att.reset()
    assert not att.initialised
    assert att.yaw == 0.0


def test_degrees_properties():
    att = AttitudeEstimator()
    att.update(Vector3(0.0, G, 0.0), Vector3(0.0, 0.0, 0.0), dt=0.1)
    assert att.roll_deg == pytest.approx(90.0)
