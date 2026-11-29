from collections import defaultdict

import cv2
import numpy as np

from pycozmo_ng.vision.cube_detector.marker_match import MarkerMatch
from pycozmo_ng.vision.cube_detector.marker_verification import MarkerVerifier

#: Fractions of each template image cropped off every side before it is
#: resized to the 32x32 patch grid.
#:
#: A candidate quad can be recovered from two different contours of the same
#: printed marker — its outer boundary (the whole marker, black frame included)
#: and the inner boundary of that frame (the white field alone) — and which one
#: the contour stage finds first depends on lighting and blur. The two differ
#: by the frame's width (~9 % of the marker), so a single crop cannot cover
#: both. Scoring against several crops costs a few extra rows in the matcher's
#: matrix and removes the coin-flip: the engine's own idea of a marker is the
#: full printed square (its bright/dark probes sit on the frame), so a small
#: crop is primary and the larger ones search inward.
#:
#: The ladder is shared by both marker families; each family's black frame sits
#: at a slightly different relative inset in its source photo (cube faces ~4 %,
#: the charger's rectangle ~10 %), and every step resamples downwards so the
#: matching work stays the same.
TEMPLATE_ALIGNMENTS = (0.04, 0.10, 0.18)

#: Side length every template and every candidate patch is resized to.
PATCH_SIZE = 32

#: Side length marker sources are normalised to at load time. Twice the patch
#: grid, so every alignment crop still resamples downwards (no invented
#: detail) while leaving the crops enough resolution to differ.
TEMPLATE_SOURCE_SIZE = 64

#: Markers per physical object: six faces per light cube. Used to decide which
#: runner-up scores count against a match.
MARKERS_PER_CUBE = 6

#: Minimum lead a cube's best face must hold over the best face of *another*
#: cube. The bottom and top faces of different cubes are near-identical prints
#: (they correlate ~0.6 with each other), so within-cube ambiguity is normal and
#: ignored; between-cube ambiguity is not — that is what turns a random quad
#: into a phantom cube in the world map.
CUBE_MATCH_MARGIN = 0.05


def _is_convex_quad(pts: np.ndarray) -> bool:
    """True when the 4 points form a convex, consistently wound quadrilateral."""
    signs = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        ab = b - a
        bc = c - b
        # 2-D cross product (np.cross no longer accepts 2-D vectors in NumPy 2).
        signs.append(float(ab[0] * bc[1] - ab[1] * bc[0]))
    signs_arr = np.asarray(signs)
    return bool(np.all(signs_arr > 0) or np.all(signs_arr < 0))


def _intersect_lines(point_a: np.ndarray, dir_a: np.ndarray, point_b: np.ndarray, dir_b: np.ndarray):
    """Intersection of two lines given as point + direction; ``None`` if parallel."""
    # Closed-form 2x2 solve — this runs four times per candidate quad, so a
    # np.linalg.solve call per corner is needlessly heavy.
    determinant = float(dir_b[0] * dir_a[1] - dir_a[0] * dir_b[1])
    if abs(determinant) < 1e-9:
        return None
    delta = point_b - point_a
    t = float((delta[0] * -dir_b[1] + delta[1] * dir_b[0]) / determinant)
    return point_a + t * dir_a


class CubeFusionTracker:
    """
    Fuses multiple face detections of the same cube into a single coherent cube pose.

    Stateless per-frame fuser: given the marker detections from one camera frame,
    it returns one pose per cube in **camera frame** (OpenCV: X right, Y down,
    Z forward). All temporal smoothing, head-tilt compensation, and the
    camera→body→world transform live in ``WorldMap`` (pycozmo_ng/world_map.py), so
    fusion happens in world frame and a stationary cube stays put while Cozmo
    drives.
    """

    def __init__(self, cube_size_mm: float = 44.0):
        """
        :param cube_size_mm: Physical size of the cube (44mm for Cozmo cubes).
        """
        self.cube_size = cube_size_mm

        # Precompute half size for cube center calculations
        self.half_size = cube_size_mm / 2.0

    def update(self, detections):
        """
        Fuse all face detections from one frame into per-cube camera-frame poses.

        :param detections: List of detection dicts with 'cube_index'
            (world index 0-2), 'face_type', 'position', 'rotation_matrix',
            etc. (camera frame).
        :return: Dict of {cube_index: fused_cube_state} in camera frame.
        """

        # Group detections by cube index (world index 0-2)
        detections_by_cube = defaultdict(list)
        for det in detections:
            detections_by_cube[det["cube_index"]].append(det)

        fused = {}
        for cube_index, cube_detections in detections_by_cube.items():
            fused[cube_index] = self._fuse_detections(cube_detections)

        return fused

    def _fuse_detections(self, detections):
        """
        Fuse multiple face detections of the same cube into a single cube pose
        :param detections: List of detections for the same cube_index
        :return: Fused cube state dict
        """
        if len(detections) == 1:
            # Single face detected - calculate cube center from face position
            det = detections[0]
            cube_center = self._calculate_cube_center_from_face(
                det["position"], det["rotation_matrix"], det["face_type"]
            )
            cube_rotation = self._calculate_cube_rotation_from_face(
                det["rotation_matrix"], det["face_type"], det["rotation"]
            )
            rotation_source = f"{det['face_type']}_{det['rotation']}deg"
            return {
                "position": cube_center,
                "rotation_matrix": cube_rotation,
                "cube_index": det["cube_index"],
                "confidence": det["score"],
                "num_faces": 1,
                "rotation_source": rotation_source,
            }
        else:
            # Multiple faces detected - use geometric constraints
            # Average positions weighted by confidence
            total_weight = sum(d["score"] for d in detections)

            # Calculate cube center from each face and average
            centers = []
            for det in detections:
                center = self._calculate_cube_center_from_face(
                    det["position"], det["rotation_matrix"], det["face_type"]
                )
                weight = det["score"] / total_weight
                centers.append(center * weight)

            fused_center = np.sum(centers, axis=0)

            # For rotation: use the most confident detection
            # Averaging rotation matrices is mathematically incorrect (they live on SO(3) manifold)
            # The best simple solution is to use the highest confidence detection
            best_detection = max(detections, key=lambda d: d["score"])
            fused_rotation = self._calculate_cube_rotation_from_face(
                best_detection["rotation_matrix"],
                best_detection["face_type"],
                best_detection["rotation"],
            )

            # Store which face was used for rotation (useful for debugging)
            best_face_info = f"{best_detection['face_type']}_{best_detection['rotation']}deg"

            # Weighted confidence: each face's score is weighted by its own score,
            # which gives the dominant face a quadratic influence and matches
            # the weighting used for the position average. (COZMO-18)
            avg_confidence = sum(d["score"] ** 2 for d in detections) / total_weight

            return {
                "position": fused_center,
                "rotation_matrix": fused_rotation,
                "cube_index": detections[0]["cube_index"],
                "confidence": avg_confidence,
                "num_faces": len(detections),
                "rotation_source": best_face_info,  # Which face determined the rotation
            }

    def _calculate_cube_center_from_face(self, face_position, face_rotation, face_type):
        """
        Calculate the cube's center position from a detected face position
        :param face_position: 3D position of face center (from tvec)
        :param face_rotation: 3x3 rotation matrix of the face
        :param face_type: 'wall', 'top', or 'bottom'
        :return: 3D position of cube center
        """
        # The face normal in camera coordinates (Z-axis of face coordinate system).
        # Its SIGN is not reliable: solvePnP (IPPE_SQUARE) may return the normal
        # pointing toward the camera or away from it depending on the solution and
        # whether the disambiguation in ``_solve_pose`` fired (it only flips when
        # there are two candidates). The cube body is always *behind* the visible
        # face from the camera, so pick the normal direction that points away from
        # the camera (positive dot with the face position, which points camera->face)
        # and step half a cube that way. Stepping the wrong way put the center in
        # front of the face and made every distance read ~half a cube short.
        face_normal = face_rotation[:, 2]
        if float(face_normal @ face_position) < 0.0:
            face_normal = -face_normal
        offset = face_normal * self.half_size

        return face_position + offset

    def _calculate_cube_rotation_from_face(self, face_rotation, face_type, face_rotation_deg):
        """
        Calculate the cube's canonical rotation from a detected face rotation
        :param face_rotation: 3x3 rotation matrix of the detected face
        :param face_type: 'wall', 'top', or 'bottom'
        :param face_rotation_deg: Rotation of the face (0, 90, 180, 270 degrees)
        :return: 3x3 rotation matrix representing the cube's orientation

        Cube Canonical Orientation:
        - X-axis: Right (when viewing face_0)
        - Y-axis: Up
        - Z-axis: Forward (face_0 normal points in -Z direction)

        Wall Faces:
        - face_0: Front (reference orientation, 0° rotation)
        - face_1: Rotated 90° clockwise from face_0 (viewed from above)
        - face_2: Rotated 180° from face_0
        - face_3: Rotated 270° clockwise (or 90° CCW) from face_0

        Top/Bottom Faces:
        - Top face: +Y direction in cube frame
        - Bottom face: -Y direction in cube frame
        """
        # The face rotation matrix R_face tells us: R_face @ face_point = camera_point
        # We want the cube's rotation R_cube such that: R_cube @ cube_point = camera_point
        #
        # The relationship between face and cube coordinate systems depends on which face:
        # - For face_0 (0°): face frame = cube frame
        # - For face_1 (90°): face is rotated 90° around Y-axis relative to cube
        # - For face_2 (180°): face is rotated 180° around Y-axis relative to cube
        # - For face_3 (270°): face is rotated 270° around Y-axis relative to cube

        if face_type == "wall":
            # Wall face: undo the Y-axis rotation from cube canonical (face_0) to this face
            angle_rad = np.deg2rad(-face_rotation_deg)

            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            R_cube_to_face = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]], dtype=np.float32)

            cube_rotation = face_rotation @ R_cube_to_face.T

            # Wall faces: undo the 180° about Y that the marker's printed
            # orientation carries relative to the face frame solvePnP returns.
            R_flip = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)
            cube_rotation = cube_rotation @ R_flip

        elif face_type == "top":
            # Top face: cube's +Y (up) points toward camera
            # The top marker is rotated 180° relative to cube frame
            # Transform: pitch -90° around X (Y->Z, Z->-Y)
            R_cube_to_face = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)

            cube_rotation = face_rotation @ R_cube_to_face.T

            # Top marker is mounted upside-down: rotate 180° around Z-axis
            R_flip_marker = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)
            cube_rotation = cube_rotation @ R_flip_marker

        elif face_type == "bottom":
            # Bottom face: cube's -Y (bottom) points toward camera
            # Transform: pitch +90° around X (Y->-Z, Z->Y)
            R_cube_to_face = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)

            cube_rotation = face_rotation @ R_cube_to_face.T

            # Bottom marker orientation correction
            R_flip_marker = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)
            cube_rotation = cube_rotation @ R_flip_marker

        else:
            # Fallback: use face rotation as-is
            cube_rotation = face_rotation

        return cube_rotation


class CozmoCubeDetector:
    def __init__(
        self,
        camera_matrix,
        dist_coeffs,
        target_markers,
        square_size_mm=25.0,
        score_threshold=0.6,
        use_clahe=True,
        max_detections=None,
        min_area=100,
        max_area_ratio=0.8,
        denoise_strength=7,
        aspect_range=(0.3, 3.0),
        reject_markers=None,
        verifier: MarkerVerifier | None = None,
        margin: float = 0.0,
        template_alignments=TEMPLATE_ALIGNMENTS,
        markers_per_object: int = MARKERS_PER_CUBE,
        match_mask_px: int = 4,
    ):
        """
        :param target_markers: Marker images (square, any resolution above
            32x32) — one per printable marker.
        :param square_size_mm: Real life square side length in mm (default 25.0).
            This is the **outer** edge of the printed black-bordered square — the
            extent the contour edge-fit (``_quad_from_contour``) extrapolates to
            — measured off a real cube (COZMO-16). The inner white field is ~20 mm;
            using that value here under-scaled every distance by 20/25 = 0.8 (a cube
            at 100 mm read as 80 mm). It controls the absolute scale of every
            distance/position reported by the pipeline.
        :param score_threshold: Minimum score for marker matching (default 0.6).
        :param use_clahe: Use CLAHE enhancement (slower but better in varied lighting)
        :param max_detections: Stop processing after finding N markers (None = find all)
        :param min_area: Minimum contour area in pixels (default 100)
        :param max_area_ratio: Maximum contour area as fraction of image area (default 0.8)
        :param denoise_strength: Strength of noise reduction (0=disabled, 3-10 recommended, higher=more smoothing)
        :param aspect_range: Accepted (min, max) width/height ratio of the candidate quad bbox.
        :param reject_markers: Negative templates (e.g. the charger marker, COZMO-65).
            A quad is skipped when the best score among these beats the best
            target-marker score — symmetric guard keeping the two detector
            families from claiming the same quad.
        :param verifier: Bright/dark probe test applied to the patch before the
            pose is solved. ``None`` disables it — the charger detector, whose
            marker is a rectangle with different probes, leaves it off.
        :param margin: Minimum lead the winner must hold over the best score of
            a *different* object. A patch that fits two cubes equally well is
            not evidence for either, and those are exactly the quads that
            wander into the world map as phantom cubes.
        :param template_alignments: Template crop fractions to score against
            (see ``TEMPLATE_ALIGNMENTS``).
        :param markers_per_object: Markers that share one object identity (six
            faces per cube); scores within a group never count as a runner-up.
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.target_markers = target_markers
        self.square_size = square_size_mm
        self.score_threshold = score_threshold
        self.use_clahe = use_clahe
        self.max_detections = max_detections
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.denoise_strength = denoise_strength
        self.aspect_range = aspect_range
        self.verifier = verifier
        self.margin = float(margin)
        self.template_alignments = tuple(template_alignments)
        self.markers_per_object = max(1, int(markers_per_object))
        self.match_mask_px = max(0, int(match_mask_px))
        m = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        if self.match_mask_px > 0:
            k = self.match_mask_px
            m[:k, :] = 0.0
            m[-k:, :] = 0.0
            m[:, :k] = 0.0
            m[:, -k:] = 0.0
        self._match_mask = m
        self._match_mask_bool = m.astype(bool)
        self.pnp_flags = cv2.SOLVEPNP_IPPE_SQUARE
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_clahe else None

        # Define 3D object points for Pose Estimation (SolvePnP)
        s = self.square_size / 2.0
        self.obj_points = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)

        # Pre-compute all rotations of the primary alignment (the patches a
        # frontal marker produces); the full bank below adds the other
        # alignments on top.
        self.rotated_markers = self._rotate_markers(
            self._aligned_variants(self.target_markers, self.template_alignments[:1])
        )

        # Negative templates for symmetric rejection (COZMO-65)
        self.reject_rotated = self._rotate_markers(
            self._aligned_variants(reject_markers or [], self.template_alignments)
        )

        # Matching matrices: ``cv2.TM_CCOEFF_NORMED`` on equal-sized patches is
        # exactly the zero-mean normalised correlation, so every template can be
        # scored in one matrix-vector product instead of one ``matchTemplate``
        # call each. On a busy frame that is the difference between 27 ms and a
        # few ms per frame (72 calls per candidate quad).
        self._marker_ids, self._marker_rotations, self._marker_groups, self._marker_alignments, self._marker_matrix = (
            self._build_match_matrix(self._aligned_bank(self.target_markers, self.template_alignments))
        )
        self._reject_matrix = self._build_match_matrix(
            self._aligned_bank(reject_markers or [], self.template_alignments)
        )[4]

        # Perspective transform points
        self.dst_pts = np.array(
            [[0, 0], [PATCH_SIZE - 1, 0], [PATCH_SIZE - 1, PATCH_SIZE - 1], [0, PATCH_SIZE - 1]], dtype=np.float32
        )

        # Face type and rotation lookup tables
        self.face_type_lookup = ["wall", "wall", "wall", "wall", "bottom", "top"]
        self.rotation_lookup = [0, 90, 180, 270, 0, 0]

    # -- quad recovery from the contour -------------------------------------
    #
    # The printed markers have rounded corners (radius ~20 % of the side), so a
    # contour vertex sits on the corner arc and is pulled inward by up to
    # 0.41 * radius (~8 % of the side). Those vertices are also why
    # ``approxPolyDP`` returns 5-8 points at a tight epsilon, so a
    # ``len(approx) == 4`` gate silently drops most markers.
    #
    # Rather than localising corners, the four *straight edges* are fitted to
    # the contour points and the corners are taken where adjacent edges
    # intersect — i.e. the sharp corners are extrapolated past the rounded
    # arcs. This is the principle the robot firmware uses in
    # ``VisionMarker::RefineCorners`` / ``RefineQuadrilateral``.

    #: Contour points closer than this fraction of an edge length belong to it.
    QUAD_EDGE_BAND = 0.2
    #: Fraction of an edge trimmed at each end (the rounded corners live there).
    QUAD_EDGE_TRIM = 0.15
    #: Edge-fitting iterations.
    QUAD_FIT_ITERATIONS = 3
    #: Minimum contour points on an edge for a trustworthy line fit.
    QUAD_MIN_EDGE_POINTS = 6
    #: Contour points are strided down to this many before fitting — a line fit
    #: over a few hundred points is as accurate as over thousands, and much
    #: cheaper on a full-resolution frame.
    QUAD_MAX_POINTS = 128

    @classmethod
    def _quad_from_contour(cls, cnt: np.ndarray) -> np.ndarray | None:
        """Recover the marker's ideal sharp corners from its contour.

        Starts from the min-area rectangle, then repeatedly fits a line to the
        contour points along each edge (middle span only — the rounded corners
        carry no usable edge) and replaces the quad with the intersections of
        adjacent lines.

        Returns ``None`` only when the contour cannot form a quad at all; when a
        line fit is not trustworthy the min-area rectangle is returned instead,
        so the marker still gets a (rougher) chance to match.
        """
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 4 * cls.QUAD_MIN_EDGE_POINTS:
            return None
        if len(pts) > cls.QUAD_MAX_POINTS:
            pts = pts[:: int(np.ceil(len(pts) / cls.QUAD_MAX_POINTS))]

        quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
        if not _is_convex_quad(quad):
            return None
        seed_area = abs(cv2.contourArea(quad.reshape(-1, 1, 2)))

        for _ in range(cls.QUAD_FIT_ITERATIONS):
            lines = []
            for i in range(4):
                a, b = quad[i], quad[(i + 1) % 4]
                edge = b - a
                length = float(np.linalg.norm(edge))
                if length < 2.0:
                    return quad
                direction = edge / length
                rel = pts - a
                along = (rel @ direction) / length
                across = np.abs(rel[:, 0] * -direction[1] + rel[:, 1] * direction[0])
                selected = (
                    (along > cls.QUAD_EDGE_TRIM)
                    & (along < 1.0 - cls.QUAD_EDGE_TRIM)
                    & (across < cls.QUAD_EDGE_BAND * length)
                )
                if np.count_nonzero(selected) < cls.QUAD_MIN_EDGE_POINTS:
                    return quad
                vx, vy, x0, y0 = cv2.fitLine(pts[selected], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                lines.append((np.array([x0, y0], dtype=np.float32), np.array([vx, vy], dtype=np.float32)))

            corners = []
            for i in range(4):
                corner = _intersect_lines(*lines[i], *lines[(i - 1) % 4])
                if corner is None or not np.all(np.isfinite(corner)):
                    return quad
                corners.append(corner)
            candidate = np.asarray(corners, dtype=np.float32)

            # Reject a fit that collapsed or exploded.
            area = abs(cv2.contourArea(candidate.reshape(-1, 1, 2)))
            if not _is_convex_quad(candidate) or seed_area <= 1e-6 or not (0.5 <= area / seed_area <= 1.6):
                return quad
            settled = float(np.max(np.linalg.norm(candidate - quad, axis=1))) < 0.05
            quad = candidate
            if settled:
                break

        return quad

    @staticmethod
    def _aligned_variants(markers, alignments):
        """Resize each marker to the patch grid at every crop alignment.

        :param markers: Marker images (any resolution; square for cubes).
        :param alignments: Fractions cropped off each side before resizing.
        :return: One list of 32x32 variants per marker.
        """
        variants = []
        for marker in markers:
            height, width = marker.shape[:2]
            per_marker = []
            for alignment in alignments:
                ox = round(width * alignment)
                oy = round(height * alignment)
                crop = marker[oy : height - oy, ox : width - ox] if ox or oy else marker
                per_marker.append(cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA))
            variants.append(per_marker)
        return variants

    @staticmethod
    def _aligned_bank(markers, alignments):
        """Flatten aligned variants into ``(marker_id, alignment, image)``."""
        bank = []
        for marker_id, per_marker in enumerate(CozmoCubeDetector._aligned_variants(markers, alignments)):
            for alignment, variant in zip(alignments, per_marker):
                bank.append((marker_id, float(alignment), variant))
        return bank

    @staticmethod
    def _rotate_markers(variants):
        """Pre-compute all four 90-degree rotations of each marker variant."""
        rotations = []
        for per_marker in variants:
            for variant in per_marker:
                rotations.append([np.ascontiguousarray(np.rot90(variant, rot)) for rot in range(4)])
        return rotations

    def _build_match_matrix(self, bank):
        """Flatten the bank into a zero-mean, unit-norm row matrix.

        Rows are ``(marker_id, alignment, rotation)`` triples in scan order, so
        a single dot product scores a patch against every template at once.
        Rows that carry no signal (a constant image) are dropped.
        """
        rows = []
        ids = []
        rotations = []
        groups = []
        alignments = []
        mask = self._match_mask
        mask_bool = self._match_mask_bool
        for marker_id, alignment, variant in bank:
            for rotation in range(4):
                t = np.rot90(variant, rotation).astype(np.float32)
                t = (t - t[mask_bool].mean()) * mask
                flat = t.ravel()
                norm = float(np.linalg.norm(flat))
                if norm <= 1e-6:
                    continue
                rows.append(flat / norm)
                ids.append(marker_id)
                rotations.append(rotation)
                groups.append(marker_id // self.markers_per_object)
                alignments.append(alignment)
        if not rows:
            empty = np.empty(0, dtype=int)
            return empty, empty, empty, np.empty(0), np.empty((0, PATCH_SIZE * PATCH_SIZE), dtype=np.float32)
        return (
            np.asarray(ids, dtype=int),
            np.asarray(rotations, dtype=int),
            np.asarray(groups, dtype=int),
            np.asarray(alignments, dtype=float),
            np.vstack(rows).astype(np.float32),
        )

    def _normalized_patch(self, patch: np.ndarray) -> np.ndarray | None:
        """Zero-mean, unit-norm flattening of a patch; ``None`` when featureless.

        The outer frame is masked out and excluded from the mean, matching the
        template matrix built by :meth:`_build_match_matrix`.
        """
        p = patch.astype(np.float32)
        p = (p - p[self._match_mask_bool].mean()) * self._match_mask
        flat = p.ravel()
        norm = float(np.linalg.norm(flat))
        if norm <= 1e-6:
            return None
        return flat / norm

    def _match_reject_markers(self, patch):
        """Best score of the patch against the negative (reject) templates.

        Returns -1.0 when no reject markers are configured, so the guard is
        a no-op for callers that did not opt in (COZMO-65).
        """
        if self._reject_matrix.shape[0] == 0:
            return -1.0
        vector = self._normalized_patch(patch)
        if vector is None:
            return -1.0
        return float(np.max(self._reject_matrix @ vector))

    def detect(self, frame):
        """Processes a frame to find cubes."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply noise reduction if enabled
        if self.denoise_strength > 0:
            gray = self._denoise_image(gray)

        # Apply CLAHE if enabled
        enhanced = self.clahe.apply(gray) if self.use_clahe else gray

        return self._run_detection_pass(enhanced)

    def _denoise_image(self, gray_image):
        """
        Apply noise reduction to grayscale image.

        Uses bilateralFilter by default (fast, edge-preserving). Falls back to
        fastNlMeansDenoising only for very high denoise_strength (>10).

        :param gray_image: Input grayscale image
        :return: Denoised grayscale image
        """
        if self.denoise_strength > 10:
            # NLMeans for extreme denoising (slow, ~40-200ms)
            return cv2.fastNlMeansDenoising(
                gray_image,
                h=self.denoise_strength,
                templateWindowSize=7,
                searchWindowSize=21,
            )
        else:
            # BilateralFilter: fast (~2-5ms), edge-preserving
            # Map denoise_strength (1-10) to bilateral d parameter (5-15)
            d = max(3, self.denoise_strength)
            return cv2.bilateralFilter(gray_image, d, 75, 75)

    def _run_detection_pass(self, img):
        """Internal detection logic for a single enhanced grayscale image."""
        # Binary threshold with blur
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find contours
        # CHAIN_APPROX_NONE: the edge line fit needs the points along the
        # straight runs, which SIMPLE collapses to their endpoints.
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        # Filter and sort contours by area
        h, w = img.shape[:2]
        max_area = w * h * self.max_area_ratio
        contours = [c for c in contours if self.min_area < cv2.contourArea(c) < max_area]
        contours.sort(key=cv2.contourArea, reverse=True)

        results = []
        for cnt in contours[:20]:  # Check up to 20 largest contours
            # Recover the ideal sharp corners from the marker's straight edges
            # (the printed corners are rounded).
            quad = self._quad_from_contour(cnt)
            if quad is None:
                continue

            _x, _y, rw, rh = cv2.boundingRect(quad.reshape(4, 1, 2).astype(np.int32))
            aspect = rw / rh if rh != 0 else 0
            aspect_min, aspect_max = self.aspect_range
            if not (aspect_min < aspect < aspect_max):
                continue

            pts = quad

            patch = self._extract_patch(img, pts)
            match = self._score_patch(patch)

            if match.score > self.score_threshold:
                # Symmetric guard (COZMO-65): another marker family
                # matches this quad better — it is not ours.
                if self._match_reject_markers(patch) > match.score:
                    continue

                # Ambiguity gate: a patch that fits two different objects
                # equally well is not evidence for either.
                if match.margin < self.margin:
                    continue

                # Structural gate: a printed marker is a bright field inside a
                # dark frame. Anything else that reached the matcher (a photo
                # frame, a floor tile) fails here.
                if self.verifier is not None and not self.verifier.verify(patch).ok:
                    continue

                marker_id, score, marker_rotation = match.marker_id, match.score, match.rotation

                # Drop clips: a quad touching the image border is truncated
                # and its solvePnP pose is garbage.
                px, py = pts[:, 0], pts[:, 1]
                if px.min() < 2 or py.min() < 2 or px.max() > w - 3 or py.max() > h - 3:
                    continue

                # Order points by angle from center (stable across all rotations)
                center = pts.mean(axis=0)

                # Calculate angle of each point from center
                angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])

                # Sort by angle to get clockwise ordering
                sorted_indices = np.argsort(angles)
                pts = pts[sorted_indices]

                # Find which corner is closest to top-left (min x+y)
                sums = pts.sum(axis=1)
                top_left_idx = np.argmin(sums)

                # Roll so top-left is at index 0
                pts = np.roll(pts, -top_left_idx, axis=0)

                # Apply marker_rotation correction
                if marker_rotation != 0:
                    pts = np.roll(pts, marker_rotation, axis=0)

                ordered_pts = pts
                ordered_pts_int = ordered_pts.astype(np.int32)

                # Solve PnP for pose estimation.
                success, rvec, tvec = self._solve_pose(ordered_pts)
                if success:
                    # Get cube orientation info
                    cube_index, face_type, rotation_deg = self._get_cube_orientation(marker_id)

                    # Convert to position and rotation matrix
                    position = tvec.flatten()
                    rotation_matrix, _ = cv2.Rodrigues(rvec)

                    results.append(
                        {
                            "id": marker_id,
                            "score": score,
                            "rvec": rvec,
                            "tvec": tvec,
                            "corners": ordered_pts_int.reshape(4, 1, 2),
                            "ordered_corners": ordered_pts_int,
                            "marker_rotation": marker_rotation,
                            "cube_index": cube_index,
                            "face_type": face_type,
                            "rotation": rotation_deg,
                            "position": position,
                            "rotation_matrix": rotation_matrix,
                        }
                    )

                    # Early exit if we found enough markers
                    if self.max_detections is not None and len(results) >= self.max_detections:
                        return results
        return results

    def _solve_pose(self, image_points):
        """Solve the marker pose, returning ``(success, rvec, tvec)``.

        Uses ``self.pnp_flags`` — ``SOLVEPNP_IPPE_SQUARE`` for square cube
        markers, ``SOLVEPNP_IPPE`` for the charger's rectangle (COZMO-65) —
        faster and numerically far more stable than the generic ITERATIVE
        solver (which seeds from a DLT guess and can blow up on near-frontal
        quads). IPPE returns two solutions that project identically; the one
        whose face normal points back toward the camera is the visible-face
        solution. The pose is rejected when it does not reproduce the observed
        corners (RMS reprojection error > 3 px), which filters noise quads that
        slipped through the marker matcher.
        """
        try:
            result = cv2.solvePnPGeneric(
                self.obj_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=self.pnp_flags,
            )
            # opencv-python >= 5 returns (retval, rvecs, tvecs, reprojErr);
            # 4.x returned (retval, rvecs, tvecs).
            retval = result[0]
            rvecs = result[1]
            tvecs = result[2]
            errors = result[3] if len(result) >= 4 else None
        except (cv2.error, TypeError, ValueError):
            # Old/limited OpenCV build: fall back to the iterative solver.
            success, rvec, tvec = cv2.solvePnP(self.obj_points, image_points, self.camera_matrix, self.dist_coeffs)
            return bool(success), rvec, tvec

        if not retval or not rvecs:
            return False, None, None

        candidates = []
        for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
            if errors is not None:
                err = float(np.ravel(errors)[i])
            else:
                proj, _ = cv2.projectPoints(self.obj_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
                err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - image_points, axis=1)))
            candidates.append((err, rvec, tvec))

        candidates.sort(key=lambda c: c[0])
        err, rvec, tvec = candidates[0]
        if not np.isfinite(err) or err > 3.0:
            return self._solve_pose_iterative(image_points)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            # IPPE_SQUARE degenerates on perfectly symmetric input.
            return self._solve_pose_iterative(image_points)

        # Both IPPE solutions project identically, so disambiguate by the face
        # direction: the visible marker's +z normal points back at the camera
        # (normal · tvec < 0); if the lowest-error candidate faces away, take
        # the other one.
        normal = cv2.Rodrigues(rvec)[0][:, 2]
        if np.dot(normal, tvec.flatten()) > 0.0 and len(candidates) > 1:
            _, rvec, tvec = candidates[1]
        return True, rvec, tvec

    def _solve_pose_iterative(self, image_points):
        """Fallback pose for quads IPPE cannot handle.

        ``IPPE_SQUARE`` is the primary solver, but it degenerates on a
        near-perfect square — exactly what the edge-fitted quad produces on a
        frontal marker — reporting a large (or NaN) reprojection error for a
        zero-error quad. The generic solver has no such degeneracy, so it takes
        over when IPPE fails, and its own reprojection error is checked here.
        """
        try:
            success, rvec, tvec = cv2.solvePnP(
                self.obj_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except (cv2.error, TypeError, ValueError):
            return False, None, None
        if not success or rvec is None or tvec is None:
            return False, None, None
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return False, None, None
        projected, _ = cv2.projectPoints(self.obj_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        error = float(np.mean(np.linalg.norm(projected.reshape(4, 2) - image_points, axis=1)))
        if not np.isfinite(error) or error > 3.0:
            return False, None, None
        return True, rvec, tvec

    def _extract_patch(self, img, quad):
        """Warps a quad into a 32x32 standard marker patch.
        Crops a bounding box ROI first, then warps only that small region."""
        src_pts = self._order_points(quad.reshape(4, 2))
        x, y, w, h = cv2.boundingRect(src_pts.reshape(4, 1, 2).astype(np.int32))
        pad = 5
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(img.shape[1], x + w + pad)
        y1 = min(img.shape[0], y + h + pad)
        roi = img[y0:y1, x0:x1]
        if roi.size == 0:
            return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        # Offset src_pts relative to ROI
        offset_pts = src_pts - np.array([[x0, y0]], dtype=np.float32)
        # Scale ROI to a larger size to preserve quality after warp
        scale = 4
        roi_h, roi_w = roi.shape[:2]
        scaled_roi = cv2.resize(roi, (roi_w * scale, roi_h * scale), interpolation=cv2.INTER_LINEAR)
        scaled_pts = offset_pts * scale
        M = cv2.getPerspectiveTransform(scaled_pts.astype(np.float32), self.dst_pts)
        # Raw intensities: the matcher normalises internally (correlation is
        # invariant to that), and the bright/dark verifier needs the levels.
        return cv2.warpPerspective(scaled_roi, M, (PATCH_SIZE, PATCH_SIZE), flags=cv2.INTER_LINEAR)

    def _score_patch(self, patch) -> MarkerMatch:
        """Score a patch against the template bank.

        Returns the best match together with the best score belonging to a
        *different* object (``runner_up``) — the two together say whether the
        frame actually distinguishes an object or merely produced a patch that
        sits between several.
        """
        if self._marker_matrix.shape[0] == 0:
            return MarkerMatch(-1, 0, -1.0, -1.0, 0.0)
        vector = self._normalized_patch(patch)
        if vector is None:
            return MarkerMatch(-1, 0, -1.0, -1.0, 0.0)
        scores = self._marker_matrix @ vector
        best = int(np.argmax(scores))
        other_objects = scores[self._marker_groups != self._marker_groups[best]]
        runner_up = float(np.max(other_objects)) if other_objects.size else -1.0
        return MarkerMatch(
            marker_id=int(self._marker_ids[best]),
            rotation=int(self._marker_rotations[best]),
            score=float(scores[best]),
            runner_up=runner_up,
            alignment=float(self._marker_alignments[best]),
        )

    def _match_marker(self, patch):
        """Compares the patch against known marker bitmaps, checking rotations.

        Scores every template in one matrix-vector product: ``TM_CCOEFF_NORMED``
        on equal-sized images is the zero-mean normalised correlation, so this
        is the same score ``cv2.matchTemplate`` would return.
        Returns: (marker_id, score, rotation_index) where rotation_index is 0-3
        """
        match = self._score_patch(patch)
        return match.marker_id, match.score, match.rotation

    def _order_points(self, pts):
        """Order points in clockwise order starting from the top-left."""
        rect = np.zeros((4, 2), dtype=np.float32)

        # top-left point has smallest sum (x+y), bottom-right has largest
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        # top-right and bottom-left
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        return rect

    def _get_cube_orientation(self, marker_id):
        """
        Determine cube orientation from marker ID
        :param marker_id: Index of detected marker (0-17)
        :return: (cube_index, face_type, rotation_degrees)
        """
        cube_index = marker_id // 6  # world index 0-2 (public cube IDs 1-3)
        face_idx = marker_id % 6  # 0-5 for the 6 faces

        face_type = self.face_type_lookup[face_idx]
        rotation = self.rotation_lookup[face_idx]

        return cube_index, face_type, rotation
