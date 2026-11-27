"""Robustness measurement for the cube detector against the synthetic renderer.

Prints detection rate, identity accuracy, pose error and false-positive rate
across distance / yaw / blur / noise / all cubes. Run directly for numbers; the
same helpers back the pytest assertions in test_cube_detection_robustness.py.
"""

import os
import sys

import cv2
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from pycozmo_ng.tests.cube_scene_fixtures import (
    FACE_NORMALS,
    CubeSceneRenderer,
    default_camera_matrix,
)
from pycozmo_ng.vision.cube_detector.cube_detector import CozmoCubeDetector
from pycozmo_ng.vision.cube_detector.detection_pipeline import load_marker_templates


def _rotation(yaw, pitch, roll):
    yaw, pitch, roll = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return rz @ rx @ ry


def make_detector(**overrides):
    cam = default_camera_matrix()
    markers = load_marker_templates()
    cfg = {"use_clahe": True, "denoise_strength": 0, "max_detections": 9, "square_size_mm": 40.0}
    cfg.update(overrides)
    return CozmoCubeDetector(cam, np.zeros(5), markers, **cfg)


def scene_set(renderer):
    """A spread of scenes spanning the operating envelope."""
    scenes = []
    for cube in (1, 2, 3):
        for dist in (200, 300, 420):
            for yaw in (0, 20, 40, 60):
                scenes.append(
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
    return scenes


def evaluate(det, renderer, scenes):
    n = len(scenes)
    detected = 0
    ident_ok = 0
    total_dets = 0
    correct_dets = 0
    pos_err = []
    ang_err = []
    for kw in scenes:
        s = renderer.render_cube(**kw)
        dets = det.detect(cv2.cvtColor(s.image, cv2.COLOR_GRAY2BGR))
        truth_faces = {f.face_index: f for f in s.faces}
        rot = _rotation(kw["yaw_deg"], kw["pitch_deg"], kw.get("roll_deg", 0))
        scene_ok = False
        for d in dets:
            total_dets += 1
            fi = d["id"] % 6
            ck = d["cube_index"] == s.cube_index and fi in truth_faces
            if ck:
                correct_dets += 1
                scene_ok = True
                tf = truth_faces[fi]
                pos_err.append(float(np.linalg.norm(d["position"] - tf.center_mm)))
                n_true = rot @ np.asarray(FACE_NORMALS[fi], float)
                n_det = d["rotation_matrix"][:, 2]
                ang = np.degrees(np.arccos(np.clip(abs(float(n_true @ n_det)), -1, 1)))
                ang_err.append(float(ang))
        if scene_ok:
            detected += 1
        if dets and all(d["cube_index"] == s.cube_index and (d["id"] % 6) in truth_faces for d in dets):
            ident_ok += 1
    fp = false_positives(det, renderer)
    return {
        "scenes": n,
        "detected": detected,
        "det_rate": detected / n,
        "ident_rate": ident_ok / n,
        "total_dets": total_dets,
        "correct_dets": correct_dets,
        "precision": correct_dets / total_dets if total_dets else 0.0,
        "pos_err_med": float(np.median(pos_err)) if pos_err else float("nan"),
        "pos_err_p90": float(np.percentile(pos_err, 90)) if pos_err else float("nan"),
        "ang_err_med": float(np.median(ang_err)) if ang_err else float("nan"),
        "fp_frames": fp,
    }


def false_positives(det, renderer, per_kind=6):
    kinds = ("wall", "tiles", "frames", "noise", "atlas", "blank")
    bad = 0
    for k in kinds:
        for seed in range(per_kind):
            s = renderer.distractor_frame(k, seed=seed)
            if det.detect(cv2.cvtColor(s.image, cv2.COLOR_GRAY2BGR)):
                bad += 1
    return bad


def report(tag, m):
    print(
        f"[{tag}] det_rate={m['det_rate']:.2f} ident_rate={m['ident_rate']:.2f} "
        f"precision={m['precision']:.2f} pos_med={m['pos_err_med']:.1f}mm "
        f"pos_p90={m['pos_err_p90']:.1f}mm ang_med={m['ang_err_med']:.1f}deg "
        f"FP={m['fp_frames']}/36  ({m['correct_dets']}/{m['total_dets']} dets correct)"
    )


if __name__ == "__main__":
    renderer = CubeSceneRenderer()
    scenes = scene_set(renderer)
    print(f"{len(scenes)} scenes, 36 distractor frames\n")
    report("default", evaluate(make_detector(margin=0.05), renderer, scenes))
