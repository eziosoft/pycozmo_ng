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
