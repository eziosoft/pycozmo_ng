"""Synthetic camera frames of Cozmo light cubes, rendered from the detector's templates.

Rendering a cube from the same face templates the detector uses gives frames whose
marker geometry is *known* — the corner positions, the pose, which cube is in view —
which is what a false-positive / false-negative rate needs and what no live test can
provide on a desk.

The renderer is deliberately small: a cube is six textured quads, projected through a
pinhole camera and composited far-to-near. There is no z-buffer, no shading model beyond
Lambert, and no attempt at photorealism — only the parts that matter for marker
detection: correct perspective, correct relative marker size, and enough shading/defocus
variation to keep the detector from being tested on one idealised frame.

Frames with no cube at all come from :meth:`CubeSceneRenderer.distractor_frame`, which
renders the kinds of content that reach the template matcher by accident.

Everything here is deterministic: the same request always renders the same frame, so a
rate measured today is comparable to a rate measured tomorrow.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

#: Cube edge length in mm (Cozmo's light cubes).
CUBE_SIZE_MM = 44.0

#: Where the viewer keeps the cube atlases (used only for distractor scraps).
DEFAULT_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "static", "models"
)

#: Where the detector keeps the per-face cube templates.
DEFAULT_TEMPLATES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vision", "cube_detector", "cube_faces"
)

#: Cube face normals in the cube-canonical frame (CONTEXT.md "Face index mapping"):
#: 0-3 are the four walls (0 deg = -Z front, then +X, +Z, -X), 4 is the bottom (-Y),
#: 5 is the top (+Y). This matches the detector's cube rotation convention and the
#: viewer's corrected model, so a synthetic identity render is a real identity cube.
FACE_NORMALS = (
    (0.0, 0.0, -1.0),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (-1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0),
)

#: Default intrinsics for a 320x240 frame: ~60 degree horizontal field of view,
#: close to the robot camera's.
DEFAULT_FRAME = (320, 240)
DEFAULT_FOCAL = 280.0


def default_camera_matrix(width: int = DEFAULT_FRAME[0], height: int = DEFAULT_FRAME[1], focal: float = DEFAULT_FOCAL):
    """Pinhole intrinsics with the principal point at the frame centre."""
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class FaceTruth:
    """One visible marker face in a rendered frame.

    :param cube_index: World-map cube index (0-2) the face belongs to.
    :param face_index: Face index (0-5).
    :param corners: Projected marker corners in image pixels, clockwise.
    :param center_mm: The marker's centre in the camera frame (mm).
    """

    cube_index: int
    face_index: int
    corners: np.ndarray
    center_mm: np.ndarray


@dataclass(frozen=True)
class CubeScene:
    """A rendered frame plus the ground truth it was rendered from."""

    image: np.ndarray
    faces: tuple[FaceTruth, ...]
    cube_index: int | None
    position_mm: np.ndarray | None


class CubeSceneRenderer:
    """Renders synthetic frames of Cozmo light cubes from the detector's templates.

    Each face uses the detector's own template image
    (``cube_faces/cube{N}_face_*.jpg``), so the renderer and the detector share one
    definition of which physical face is which.

    :param models_dir: Directory holding ``cube.obj`` (used for distractor atlas scraps).
    :param templates_dir: Directory holding ``cube{N}_face_*.jpg`` templates.
    :param face_margin: Fraction of the cube face left unprinted around the marker
        (the cube's plastic rim); the template is padded out to the face's real extent.
    :param face_px: Resolution each face texture is rendered at.
    """

    def __init__(
        self,
        models_dir: str | None = None,
        templates_dir: str | None = None,
        face_margin: float = 0.04,
        face_px: int = 128,
    ):
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self.templates_dir = templates_dir or DEFAULT_TEMPLATES_DIR
        self.face_margin = float(face_margin)
        self.face_px = int(face_px)
        self._faces = {cube: self._load_faces(cube) for cube in (1, 2, 3)}

    # -- assets ---------------------------------------------------------
    def _load_faces(self, cube: int) -> list[np.ndarray]:
        """The six printed faces of one cube, padded out to the face extent."""
        names = ["face_0", "face_1", "face_2", "face_3", "face_bottom", "face_top"]
        faces = []
        margin = round(self.face_px * self.face_margin)
        for name in names:
            path = os.path.join(self.templates_dir, f"cube{cube}_{name}.jpg")
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Cube face template missing: {path}")
            face = cv2.resize(img, (self.face_px, self.face_px), interpolation=cv2.INTER_AREA)
            faces.append(cv2.copyMakeBorder(face, margin, margin, margin, margin, cv2.BORDER_REPLICATE))
        return faces

    @staticmethod
    def _marker_boxes(atlas: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Bounding boxes of the atlas' dark-framed printed faces, in sheet order."""
        _, binary = cv2.threshold(atlas, 110, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 70 and h > 70 and 0.9 < w / h < 1.1:
                boxes.append((x, y, w, h))
        return sorted(boxes, key=lambda box: (box[1] // 50, box[0]))

    # -- rendering ------------------------------------------------------
    @staticmethod
    def _rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        """Cube-to-camera rotation from yaw (about Y), pitch (about X), roll (about Z)."""
        yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])
        ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
        rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
        return rz @ rx @ ry

    def render_cube(
        self,
        cube: int = 1,
        position_mm=(0.0, 0.0, 300.0),
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        camera_matrix: np.ndarray | None = None,
        size: tuple[int, int] = DEFAULT_FRAME,
        background: int = 205,
        blur: float = 0.0,
        noise: float = 0.0,
    ) -> CubeScene:
        """Render one cube at a known pose."""
        width, height = size
        camera = default_camera_matrix(width, height) if camera_matrix is None else np.asarray(camera_matrix, float)
        faces = self._faces[int(cube)]
        rotation = self._rotation(yaw_deg, pitch_deg, roll_deg)
        centre = np.asarray(position_mm, dtype=np.float64)
        half = CUBE_SIZE_MM / 2.0

        image = np.full((height, width), float(background), dtype=np.float64)
        truth = []

        visible = []
        for face_index, face_normal in enumerate(FACE_NORMALS):
            normal = np.asarray(face_normal, dtype=np.float64)
            normal_cam = rotation @ normal
            face_centre = centre + normal_cam * half
            if float(normal_cam @ (face_centre - np.zeros(3))) >= 0.0:
                continue  # facing away from the camera
            visible.append((float(face_centre[2]), face_index, normal_cam, face_centre))
        visible.sort(reverse=True)

        for _depth, face_index, normal_cam, face_centre in visible:
            tangent = np.cross(normal_cam, [0.0, 1.0, 0.0])
            if np.linalg.norm(tangent) < 1e-6:
                tangent = np.cross(normal_cam, [1.0, 0.0, 0.0])
            tangent /= np.linalg.norm(tangent)
            bitangent = np.cross(normal_cam, tangent)
            corners_3d = np.array(
                [
                    face_centre - tangent * half - bitangent * half,
                    face_centre + tangent * half - bitangent * half,
                    face_centre + tangent * half + bitangent * half,
                    face_centre - tangent * half + bitangent * half,
                ]
            )
            projected = self._project(corners_3d, camera)
            if projected is None:
                continue

            shading = self._shade(normal_cam)
            # The (tangent, bitangent) basis is left-handed as seen from outside the
            # cube, which would mirror every face's marker. Flip the texture
            # horizontally so the printed marker reads unmirrored (the 4-rotation
            # matcher cannot undo a reflection).
            texture = np.clip(faces[face_index].astype(np.float64) * shading, 0, 255)[:, ::-1]
            quad = projected.astype(np.float32)
            homography = cv2.getPerspectiveTransform(
                np.array(
                    [[0, 0], [texture.shape[1], 0], [texture.shape[1], texture.shape[0]], [0, texture.shape[0]]],
                    dtype=np.float32,
                ),
                quad,
            )
            warped = cv2.warpPerspective(texture, homography, (width, height), flags=cv2.INTER_LINEAR)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
            image[mask > 0] = warped[mask > 0]

            truth.append(
                FaceTruth(
                    cube_index=int(cube) - 1,
                    face_index=face_index,
                    corners=quad,
                    center_mm=face_centre,
                )
            )

        return CubeScene(
            image=self._finish(image, blur, noise),
            faces=tuple(truth),
            cube_index=int(cube) - 1,
            position_mm=centre,
        )

    @staticmethod
    def _project(points_3d: np.ndarray, camera: np.ndarray) -> np.ndarray | None:
        """Project camera-frame points; ``None`` when any point is behind it."""
        if np.any(points_3d[:, 2] <= 1.0):
            return None
        homogeneous = (camera @ points_3d.T).T
        return homogeneous[:, :2] / homogeneous[:, 2:3]

    @staticmethod
    def _shade(normal_cam: np.ndarray) -> float:
        """Lambert term for a light above and in front of the camera."""
        light = np.array([-0.35, -0.55, -0.76])
        light /= np.linalg.norm(light)
        return float(0.62 + 0.38 * max(0.0, float(normal_cam @ light)))

    @staticmethod
    def _finish(image: np.ndarray, blur: float, noise: float) -> np.ndarray:
        out = np.clip(image, 0, 255)
        if blur > 0:
            out = cv2.GaussianBlur(out, (0, 0), blur)
        if noise > 0:
            out = out + np.random.default_rng(0).normal(0.0, noise, out.shape)
        return np.clip(out, 0, 255).astype(np.uint8)

    # -- frames with nothing in them ------------------------------------
    def distractor_frame(
        self,
        kind: str,
        size: tuple[int, int] = DEFAULT_FRAME,
        seed: int = 0,
        blur: float = 0.0,
    ) -> CubeScene:
        """Render a frame that contains no cube — the false-positive bait."""
        width, height = size
        rng = np.random.default_rng(seed)
        image = np.full((height, width), 190.0)

        if kind == "wall":
            ramp = np.linspace(150, 235, width)[None, :] + np.linspace(-12, 12, height)[:, None]
            image = ramp + rng.normal(0, 2.5, (height, width))
        elif kind == "tiles":
            step = max(18, width // 7)
            for y in range(0, height, step):
                for x in range(0, width, step):
                    tone = 120 + rng.integers(-25, 45)
                    cv2.rectangle(image, (x + 2, y + 2), (x + step - 3, y + step - 3), float(tone), -1)
            image = cv2.GaussianBlur(image, (3, 3), 0)
        elif kind == "frames":
            for _ in range(3):
                x, y = int(rng.integers(0, width // 2)), int(rng.integers(0, height // 2))
                side = int(rng.integers(40, 90))
                cv2.rectangle(image, (x, y), (x + side, y + side), 45.0, -1)
                cv2.rectangle(image, (x + 9, y + 9), (x + side - 9, y + side - 9), 245.0, -1)
                cv2.circle(image, (x + side // 2, y + side // 2), side // 5, 60.0, -1)
        elif kind == "atlas":
            atlas_img = cv2.imread(os.path.join(self.models_dir, "cube1.jpg"), cv2.IMREAD_GRAYSCALE)
            atlas = atlas_img if atlas_img is not None else np.zeros((512, 512), dtype=np.uint8)
            for _ in range(4):
                side = int(rng.integers(30, 70))
                x, y = int(rng.integers(0, atlas.shape[1] - side)), int(rng.integers(0, atlas.shape[0] - side))
                patch = cv2.resize(atlas[y : y + side, x : x + side], (int(rng.integers(30, 80)),) * 2)
                side_new = patch.shape[0]
                px, py = int(rng.integers(0, max(1, width - side_new))), int(rng.integers(0, max(1, height - side_new)))
                image[py : py + side_new, px : px + side_new] = patch
        elif kind == "noise":
            image = rng.integers(0, 255, (height, width)).astype(np.float64)
            image = cv2.GaussianBlur(image, (5, 5), 0)
        elif kind == "blank":
            image = np.full((height, width), 235.0)
        else:
            raise ValueError(f"Unknown distractor kind: {kind}")

        return CubeScene(image=self._finish(image, blur, 1.5), faces=(), cube_index=None, position_mm=None)


__all__ = [
    "CUBE_SIZE_MM",
    "DEFAULT_FOCAL",
    "DEFAULT_FRAME",
    "CubeScene",
    "CubeSceneRenderer",
    "FaceTruth",
    "default_camera_matrix",
]
