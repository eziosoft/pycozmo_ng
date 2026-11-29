"""WorldMapFeeder forwards body attitude to every measurement path (COZMO-90).

When the robot is tilted, cubes, faces, the charger, and ArUco markers must all
be transformed into the level world frame with the same roll/pitch — not just
cubes. This guards the plumbing that passes the attitude through the feeder.
"""

from types import SimpleNamespace
from unittest.mock import Mock

from pycozmo_ng.vision.world_map_feeder import WorldMapFeeder


def _pipeline(cube_measurements=None):
    p = Mock()
    p.robot_center_calibration = SimpleNamespace(offset_mm=0.0, last_result=None)
    p.get_cube_measurements.return_value = cube_measurements or [
        {
            "cube_index": 0,
            "position": (100.0, 0.0, 15.0),
            "rotation_matrix": [[1.0, 0.0, 0.0]] * 3,
            "confidence": 0.9,
            "num_faces": 2,
            "rotation_source": "pnp",
        }
    ]
    return p


def _cli():
    return SimpleNamespace(
        head_angle=SimpleNamespace(radians=0.5),
        anim_controller=None,
    )


def _feeder(world_map):
    return WorldMapFeeder(_pipeline(), world_map, Mock())


def test_feeder_forwards_attitude_to_cube():
    wm = Mock()
    _feeder(wm).feed(_cli(), [], SimpleNamespace(ended=None), body_roll_rad=0.1, body_pitch_rad=0.2)
    kwargs = wm.update_cube_measurement.call_args.kwargs
    assert kwargs["body_roll_rad"] == 0.1
    assert kwargs["body_pitch_rad"] == 0.2


def test_feeder_forwards_attitude_to_face():
    wm = Mock()
    face = SimpleNamespace(face_id=1, position_mm=(0.0, 0.0, 300.0), confidence=0.9)
    _feeder(wm).feed(_cli(), [face], SimpleNamespace(ended=None), body_roll_rad=0.1, body_pitch_rad=0.2)
    kwargs = wm.update_face_measurement.call_args.kwargs
    assert kwargs["body_roll_rad"] == 0.1
    assert kwargs["body_pitch_rad"] == 0.2


def test_feeder_forwards_attitude_to_charger():
    wm = Mock()
    charger = SimpleNamespace(position_mm=(0.0, 0.0, 300.0), rotation_matrix=[[1.0, 0.0, 0.0]] * 3, confidence=0.9)
    _feeder(wm).feed(
        _cli(), [], SimpleNamespace(ended=None), charger_detections=[charger], body_roll_rad=0.1, body_pitch_rad=0.2
    )
    kwargs = wm.update_charger_measurement.call_args.kwargs
    assert kwargs["body_roll_rad"] == 0.1
    assert kwargs["body_pitch_rad"] == 0.2


def test_feeder_forwards_attitude_to_aruco():
    wm = Mock()
    aruco = SimpleNamespace(
        marker_id=3, position_mm=(0.0, 0.0, 300.0), rotation_matrix=[[1.0, 0.0, 0.0]] * 3, confidence=0.9, size_mm=50.0
    )
    _feeder(wm).feed(
        _cli(), [], SimpleNamespace(ended=None), aruco_detections=[aruco], body_roll_rad=0.1, body_pitch_rad=0.2
    )
    kwargs = wm.update_aruco_measurement.call_args.kwargs
    assert kwargs["body_roll_rad"] == 0.1
    assert kwargs["body_pitch_rad"] == 0.2


def test_feeder_defaults_attitude_to_zero():
    wm = Mock()
    _feeder(wm).feed(_cli(), [], SimpleNamespace(ended=None))
    kwargs = wm.update_cube_measurement.call_args.kwargs
    assert kwargs.get("body_roll_rad", 0.0) == 0.0
    assert kwargs.get("body_pitch_rad", 0.0) == 0.0
