"""Body-attitude correction in the cube measurement path (COZMO-90)."""

import numpy as np

from pycozmo_ng.navigation.world_map import WorldMap
from pycozmo_ng.util import coords


def test_camera_to_world_level_matches_no_tilt():
    p = np.array([0.0, 0.0, 200.0])
    level = coords.camera_to_world(p, np.eye(3), 0.0, np.zeros(3), 0.0)
    explicit = coords.camera_to_world(p, np.eye(3), 0.0, np.zeros(3), 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(level[0], explicit[0])
    assert np.allclose(level[1], explicit[1])


def test_body_pitch_changes_world_position():
    p = np.array([0.0, 0.0, 200.0])
    level = coords.camera_to_world(p, np.eye(3), 0.0, np.zeros(3), 0.0)
    tilted = coords.camera_to_world(p, np.eye(3), 0.0, np.zeros(3), 0.0, 0.0, 0.0, np.pi / 6)
    assert not np.allclose(level[0], tilted[0])


def test_body_roll_changes_world_rotation():
    r = np.eye(3)
    level = coords.camera_to_world(np.array([0.0, 0.0, 200.0]), r, 0.0, np.zeros(3), 0.0)
    tilted = coords.camera_to_world(np.array([0.0, 0.0, 200.0]), r, 0.0, np.zeros(3), 0.0, 0.0, np.pi / 6, 0.0)
    assert not np.allclose(level[1], tilted[1])


def test_update_cube_measurement_accepts_body_attitude():
    wm = WorldMap()
    wm.update_cube_measurement(
        0,
        np.array([0.0, 0.0, 200.0]),
        np.eye(3),
        0.9,
        0.0,
        body_roll_rad=0.1,
        body_pitch_rad=0.2,
    )
    # A pose was produced (no error) and is finite.
    cube = wm.get_cube(0)
    assert cube is not None
    assert np.all(np.isfinite(cube.position))


# -- physical direction of the tilt (sign conventions) ---------------------
#
# Body frame: X forward, Y left, Z up. Positive pitch = nose up; positive roll
# = rolled right. These pin the signs so a future refactor can't silently flip
# them and misplace every landmark when the robot is at an angle.


def test_pitch_nose_up_lifts_a_forward_point():
    # A point straight ahead in the body must sit ABOVE the level plane when the
    # body is pitched nose-up.
    p_body = np.array([100.0, 0.0, 0.0])
    p_level = coords.R_pitch(np.deg2rad(30.0)) @ p_body
    assert p_level[2] > 0.0  # above level
    assert p_level[0] > 0.0  # still forward


def test_roll_right_tilts_the_up_axis_right():
    # Rolled right: the body up axis leans toward -Y (right).
    up_level = coords.R_roll(np.deg2rad(30.0)) @ np.array([0.0, 0.0, 100.0])
    assert up_level[1] < 0.0  # toward -Y (right)
    assert up_level[2] > 0.0  # still mostly up


def test_camera_to_world_pitch_moves_a_far_point_up():
    # A far-ahead point rises in world Z under a nose-up body (the visible
    # symptom the user reported: landmarks drifting when the robot is angled).
    p_cam = np.array([0.0, 0.0, 1000.0])
    level = coords.camera_to_world(p_cam, np.eye(3), 0.0, np.zeros(3), 0.0)
    nose_up = coords.camera_to_world(p_cam, np.eye(3), 0.0, np.zeros(3), 0.0, 0.0, 0.0, np.deg2rad(20.0))
    assert nose_up[0][2] > level[0][2]


def test_update_face_measurement_accepts_body_attitude():
    wm = WorldMap()
    wm.update_face_measurement(1, np.array([0.0, 0.0, 300.0]), 0.9, 0.0, body_roll_rad=0.1, body_pitch_rad=0.2)
    face = wm.get_faces()[1]
    assert np.all(np.isfinite(face.position))


def test_update_charger_measurement_accepts_body_attitude():
    wm = WorldMap()
    wm.update_charger_measurement(
        np.array([0.0, 0.0, 300.0]), np.eye(3), 0.9, 0.0, body_roll_rad=0.1, body_pitch_rad=0.2
    )
    charger = wm.get_charger()
    assert charger is not None
    assert np.all(np.isfinite(charger.position))


def test_update_aruco_measurement_accepts_body_attitude():
    wm = WorldMap()
    wm.update_aruco_measurement(
        3, np.array([0.0, 0.0, 300.0]), np.eye(3), 0.9, 0.0, 50.0, body_roll_rad=0.1, body_pitch_rad=0.2
    )
    marker = wm.get_aruco_markers()[3]
    assert marker is not None
    assert np.all(np.isfinite(marker.position))
