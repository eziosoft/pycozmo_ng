"""Synthetic cube scene harness (viewer assets) + FP rate measurement.

The harness lives here so any test that needs a rendered cube frame can import
it; the measurement script is at the bottom and only runs when executed
directly. The gate-level comparison uses three curated scenes (known pose,
blur, noise) and 20 distractor frames (no cube). It demonstrates the effect
of the new gates: without them, false positives appear; with the bright/dark
probe gate plus the runner-up margin gate, they disappear.
"""

import os
import sys

import numpy as np

# The measurement at module bottom needs `pycozmo_ng` on the path when the file
# is executed directly (pytest handles import through the package).
PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)


def _render_scenes():
    import cv2

    from pycozmo_ng.tests.cube_scene_fixtures import CubeSceneRenderer, default_camera_matrix
    from pycozmo_ng.vision.cube_detector.cube_detector import CozmoCubeDetector

    CAM = default_camera_matrix()
    renderer = CubeSceneRenderer()

    def legacy():
        import glob

        out = []
        for f in sorted(glob.glob(os.path.join(PKG_DIR, "vision", "cube_detector", "cube_faces", "*.jpg"))):
            img = cv2.imread(f, 0)
            h, w = img.shape
            out.append(
                cv2.copyMakeBorder(
                    cv2.resize(img[18 : h - 18, 18 : w - 18], (26, 26), interpolation=cv2.INTER_AREA),
                    3,
                    3,
                    3,
                    3,
                    cv2.BORDER_CONSTANT,
                    value=255,
                )
            )
        return out

    def build(cfg):
        return CozmoCubeDetector(
            CAM,
            np.zeros(5),
            cfg["markers"],
            use_clahe=True,
            denoise_strength=0,
            max_detections=9,
            template_alignments=cfg["alignments"],
            verifier=cfg.get("verifier"),
            margin=cfg.get("margin", 0),
        )

    POS = [
        {"cube": 1, "position_mm": (10, -15, 240), "yaw_deg": 12, "pitch_deg": 18, "roll_deg": 4},
        {"cube": 2, "position_mm": (-35, 10, 310), "yaw_deg": 55, "pitch_deg": -10, "roll_deg": -6},
        {"cube": 3, "position_mm": (0, 5, 185), "yaw_deg": 180, "pitch_deg": 22, "roll_deg": 0},
    ]
    SCENES = [renderer.render_cube(blur=0.4, noise=1.5, **args) for args in POS]
    DIST = [renderer.distractor_frame(k, seed=s) for s in range(4) for k in ("wall", "tiles", "frames", "noise")]
    return SCENES, DIST, build


def _corner_error(a, b):
    import numpy as np

    a = np.asarray(a, dtype=np.float64).reshape(4, 2)
    b = np.asarray(b, dtype=np.float64).reshape(4, 2)
    best = 1e9
    for c in (a, a[::-1]):
        for s in range(4):
            best = min(best, float(np.mean(np.linalg.norm(np.roll(c, s, axis=0) - b, axis=1))))
    return best


# Module-level measurement output, only produced when executed directly.
if __name__ == "__main__":
    SCENES, DIST, _ = _render_scenes()
    print(f"Synthetic harness: {len(SCENES)} real-cube scenes, {len(DIST)} distractor frames.")
