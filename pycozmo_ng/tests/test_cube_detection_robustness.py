"""Robustness gate for the cube detector against the synthetic renderer.

Renders cubes with known pose/identity (CubeSceneRenderer) and asserts the
detector finds the right cube and face, never invents a face, stays quiet on
distractor frames, and recovers the correct cube orientation. These are the
properties that make detection trustworthy in the world map; a regression here is
a detection regression.

The renderer uses the detector's own face templates on the cube-canonical face
normals, so this measures detection correctness (identity, orientation, false
positives), not absolute distance scale — that is COZMO-16 (square_size_mm
calibration on real hardware).
"""

import numpy as np

from pycozmo_ng.tests import cube_detection_bench as bench
from pycozmo_ng.vision.cube_detector.cube_detector import CubeFusionTracker


def _scenes():
    r = bench.CubeSceneRenderer()
    out = []
    for cube in (1, 2, 3):
        for dist in (220, 340):
            for yaw in (0, 25, 50):
                out.append(
                    {
                        "cube": cube,
                        "position_mm": (0, 0, dist),
                        "yaw_deg": yaw,
                        "pitch_deg": 12,
                        "roll_deg": 0,
                        "blur": 0.4,
                        "noise": 1.5,
                    }
                )
    return r, out


def test_detection_is_robust():
    renderer, scenes = _scenes()
    det = bench.make_detector(margin=0.05)  # frame mask (default 4) + margin gate
    m = bench.evaluate(det, renderer, scenes)

    # Finds a cube in the large majority of scenes.
    assert m["det_rate"] >= 0.85, m
    # When it fires, the cube *and* face identity are right (no upside-down /
    # wrong-face detections in a scene).
    assert m["ident_rate"] >= 0.85, m
    # Of all raw detections, almost all are correct (no phantom faces).
    assert m["precision"] >= 0.95, m
    # Essentially silent on distractors (walls, tiles, frames, noise, atlas).
    assert m["fp_frames"] <= 1, m


def test_pose_rotation_is_accurate():
    """The detected face normal matches the rendered face normal (not flipped)."""
    renderer, scenes = _scenes()
    det = bench.make_detector(margin=0.05)
    m = bench.evaluate(det, renderer, scenes)
    # Median angular error between detected and true face normal is small;
    # a 180-degree (upside-down) error would show up as ~180 here.
    assert m["ang_err_med"] < 10.0, m


def _angle_between(a, b):
    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def test_cube_orientation_is_correct():
    """A cube at a known yaw is recovered at that yaw, not 180/90 off.

    This is the regression that made the viewer render every cube rotated: the
    per-face marker flip was wrong, so the fused cube rotation came back 180 deg
    from the truth. Face identity is checked too (the right face for each yaw).
    """
    import cv2

    renderer = bench.CubeSceneRenderer()
    det = bench.make_detector(margin=0.05)
    fuse = CubeFusionTracker(cube_size_mm=44.0)
    for cube in (1, 2, 3):
        for yaw, want_face in ((0, 0), (90, 1), (180, 2), (270, 3)):
            s = renderer.render_cube(
                cube=cube, position_mm=(0, 0, 220), yaw_deg=yaw, pitch_deg=0, roll_deg=0, blur=0.4, noise=1.5
            )
            dets = det.detect(cv2.cvtColor(s.image, cv2.COLOR_GRAY2BGR))
            assert dets, f"cube{cube} yaw{yaw}: no detection"
            assert any(d["id"] % 6 == want_face for d in dets), f"cube{cube} yaw{yaw}: wrong face"
            rc = fuse.update(dets)[cube - 1]["rotation_matrix"]
            rt = bench._rotation(yaw, 0, 0)
            err = _angle_between(rc, rt)
            # Small markers carry a few degrees of pose error; a flip is ~180.
            assert err < 20.0, f"cube{cube} yaw{yaw}: orientation error {err:.1f} deg"
