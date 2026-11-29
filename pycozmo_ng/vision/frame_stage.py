"""Frame stage — the per-frame vision sequence behind one small interface.

Owns everything that happens to a camera frame, end to end:

    convert → detect → identify → annotate → publish → dispatch events →
    feed world map

``Brain`` (the composition root) only constructs and wires the stage; the
stable dependencies (frame state, world map, web sink) arrive via the
constructor, and the per-session vision components created by
``Brain.setup_vision`` arrive through :meth:`configure`.

The sequence is the stage's implementation detail: :meth:`on_camera_image`
coordinates single-responsibility step collaborators — :class:`FrameTracker`
(frame lifecycle), :class:`CubeMotionGate` (turn gating), :class:`FramePublisher`
(annotated-frame publish), :class:`WorldMapFeeder` (measurement ingest) —
behind the small interface (``configure()`` + ``on_camera_image()``).
"""

import time

import cv2
import numpy as np
from PIL import Image

from pycozmo_ng import event
from pycozmo_ng.display.expressions import Happiness
from pycozmo_ng.logger import logger_cubes
from pycozmo_ng.navigation.world_map import WorldMap
from pycozmo_ng.util import robot
from pycozmo_ng.vision.annotation import AnnotationEngine
from pycozmo_ng.vision.cube_detector.detection_pipeline import DetectionPipeline
from pycozmo_ng.vision.cube_motion_gate import CubeMotionGate
from pycozmo_ng.vision.events import DetectionEventDispatcher
from pycozmo_ng.vision.face_identity import FaceIdentity
from pycozmo_ng.vision.frame_publisher import FramePublisher
from pycozmo_ng.vision.frame_sink import FrameSink
from pycozmo_ng.vision.frame_state import FrameState
from pycozmo_ng.vision.frame_tracker import FrameTracker
from pycozmo_ng.vision.occupancy_map.floor_pipeline import FloorPipeline
from pycozmo_ng.vision.rolling_shutter import RollingShutterCorrector
from pycozmo_ng.vision.world_map_feeder import WorldMapFeeder


class FrameStage:
    """Deep module: one camera frame in, world map and browser updated.

    The interface is ``configure()`` (once per vision setup) and
    :meth:`on_camera_image` (once per frame). Detection, annotation,
    event dispatch, face expression, floor projection, occupancy push,
    and world-map feeding are all implementation details behind it.
    """

    def __init__(
        self,
        frame_state: FrameState,
        world_map: WorldMap,
        sink: FrameSink,
    ):
        self.fs = frame_state
        self.world_map = world_map
        self.sink = sink
        # Set by the composition root when the client connects
        self.cli = None

        # Per-session vision components — None until configure()
        self.detection_pipeline: DetectionPipeline | None = None
        self.annotation_engine: AnnotationEngine | None = None
        self.event_dispatcher: DetectionEventDispatcher | None = None
        self.floor_pipeline: FloorPipeline | None = None
        # Rolling-shutter corrector (fed by imageGyro packets) — None until
        # configure() injects it; None = correction disabled.
        self.rolling_shutter: RollingShutterCorrector | None = None
        # Face presence identity; replaced by the composition root's
        # instance on configure() (fresh ID numbering per vision session).
        self.face_identity = FaceIdentity()

        # Step collaborators — the per-frame sequence's implementation, wired
        # to the stable seams above.
        self.frame_tracker = FrameTracker(frame_state, sink)
        self.frame_publisher = FramePublisher(frame_state, sink)
        self.cube_motion_gate = CubeMotionGate()
        self.world_map_feeder = WorldMapFeeder(self.detection_pipeline, world_map, sink)

        # Frame gating — configure() overrides
        self.process_every_n_frames = 1
        self.undistort = False
        self.face_detect_every_n_frames = 1
        self._vision_frame_counter = 0
        self._face_frame_counter = 0

    def configure(
        self,
        *,
        detection_pipeline: DetectionPipeline,
        annotation_engine: AnnotationEngine,
        event_dispatcher: DetectionEventDispatcher,
        face_identity: FaceIdentity,
        floor_pipeline: FloorPipeline | None = None,
        rolling_shutter: RollingShutterCorrector | None = None,
        process_every_n_frames: int = 1,
        undistort: bool = False,
        face_detect_every_n_frames: int = 1,
        cube_body_rate_gate_radps: float = 0.5236,
        cube_head_rate_gate_radps: float = 0.1745,
    ) -> None:
        """Inject the per-session vision components (from Brain.setup_vision).

        Resets the frame gates so a re-setup starts counting from scratch.
        """
        self.detection_pipeline = detection_pipeline
        self.annotation_engine = annotation_engine
        self.event_dispatcher = event_dispatcher
        self.face_identity = face_identity
        self.floor_pipeline = floor_pipeline
        self.rolling_shutter = rolling_shutter
        self.process_every_n_frames = process_every_n_frames
        self.undistort = undistort
        self.face_detect_every_n_frames = face_detect_every_n_frames
        self.cube_motion_gate = CubeMotionGate(
            body_rate_gate_radps=cube_body_rate_gate_radps,
            head_rate_gate_radps=cube_head_rate_gate_radps,
        )
        self.world_map_feeder = WorldMapFeeder(self.detection_pipeline, self.world_map, self.sink)
        self._vision_frame_counter = 0
        self._face_frame_counter = 0

    # ------------------------------------------------------------------
    # Per-frame sequence
    # ------------------------------------------------------------------

    def on_camera_image(self, cli, image) -> None:
        """Handle EvtNewRawCameraImage — run the full vision sequence."""
        self.frame_tracker.stamp(image)
        self.frame_tracker.update_fps()

        # Head-rate observation runs before the frame gate: the motion gate
        # reads it on the frames that actually get processed.
        head_angle = getattr(cli, "head_angle", None)
        head_angle_rad = float(head_angle.radians) if head_angle is not None else 0.0
        self.cube_motion_gate.observe_head(head_angle_rad, time.monotonic())

        # Frame skipping for performance
        self._vision_frame_counter += 1
        if self._vision_frame_counter % self.process_every_n_frames != 0:
            return
        if self.detection_pipeline is None or self.annotation_engine is None:
            return

        try:
            # Single PIL→numpy→BGR conversion (reused by all downstream)
            img_array = np.array(image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

            # Rolling-shutter correction (engine RollingShutterCorrector):
            # each 2-row band was exposed at a different time during the
            # ~65 ms sensor read-out; in-frame IMU samples give the angular
            # rate over that window, integrated per band and warped
            # horizontally so detectors see a re-aligned image.
            if self.rolling_shutter is not None:
                img_bgr = self.rolling_shutter.correct(img_bgr, cli.last_image_timestamp, cli.last_image_id)

            # Undistort the image using camera calibration (if enabled)
            if self.undistort:
                calib = self.detection_pipeline.camera_calibration
                img_bgr = cv2.undistort(
                    img_bgr,
                    calib.camera_matrix,
                    calib.distortion_coefficients,
                )

            # Convert to PIL for annotation (only one conversion needed)
            undistorted_image = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

            # Ground distance rings are NOT drawn here. They are an LLM-facing
            # distance cue, so they are drawn on demand on a copy of the
            # annotated frame when an MCP client asks for it
            # (Toolset.get_frame(annotated=True)) — not on every processed
            # frame, which is pure cost when nothing is reading the annotated
            # image (COZMO-75).

            # Detect cubes — pass BGR numpy directly (avoids re-conversion)
            cube_detections = self.detection_pipeline.detect_cubes(img_bgr, head_angle_rad)

            # While the robot turns, motion blur turns blurred blobs into cube
            # template matches. Trust only cubes the world map already knows;
            # a phantom must not enter just because the camera is sweeping.
            # Body yaw rate comes from the gyro (COZMO-90); the wheel-speed
            # estimate is the fallback when no gyro sample is available.
            gyro = getattr(cli, "gyro", None)
            if gyro is not None:
                body_yaw_rate_radps = abs(float(gyro.z))
            else:
                left = getattr(cli, "left_wheel_speed", None)
                right = getattr(cli, "right_wheel_speed", None)
                body_yaw_rate_radps = (
                    abs(float(right.mmps) - float(left.mmps)) / robot.TRACK_WIDTH.mm
                    if left is not None and right is not None
                    else 0.0
                )
            if self.cube_motion_gate.is_blurred(body_yaw_rate_radps):
                known = set(self.world_map.get_cubes()) if self.world_map is not None else set()
                cube_detections = [d for d in cube_detections if d.cube_index in known]
                self.detection_pipeline.restrict_cubes(known)

            # Detect the charger marker — separate path, never a cube ID
            charger_detections = self.detection_pipeline.detect_charger(img_bgr, head_angle_rad)

            # Detect ArUco markers — separate path, marker ID is the identity
            aruco_detections = self.detection_pipeline.detect_aruco(img_bgr, head_angle_rad)

            # Detect faces (every Nth processed frame)
            self._face_frame_counter += 1
            face_due = self._face_frame_counter % self.face_detect_every_n_frames == 0
            if face_due:
                face_detections = self.detection_pipeline.detect_faces(img_bgr, head_angle_rad)
            else:
                face_detections = []

            # Assign face identity BEFORE annotation reads it. A skipped
            # frame (face_due False) is "not measured", not "face gone".
            face_frame = self.face_identity.update(face_detections, measured=face_due)

            # Annotate image (single copy inside)
            robot_center = self.detection_pipeline.robot_center_calibration
            annotated_image = self.annotation_engine.detect_and_annotate(
                undistorted_image,
                cube_detections,
                face_detections,
                robot_center.last_result if robot_center is not None else None,
                charger_detections,
                aruco_detections,
            )

            # Store frame + detections, stamp them, push to the MJPEG sink
            self.frame_publisher.publish(annotated_image, cube_detections)

            # Dispatch cube/face/charger/aruco events
            if self.event_dispatcher is not None:
                self.event_dispatcher.dispatch_cube_events(cli, cube_detections)
                self.event_dispatcher.dispatch_charger_events(cli, charger_detections)
                self.event_dispatcher.dispatch_aruco_events(cli, aruco_detections)
                self.event_dispatcher.dispatch_face_events(cli, face_detections, face_frame)

            # Set face expression based on detection
            self._update_face_expression(cli, face_detections, face_due)

            # Feed measurements into the world map, then wake the browser
            self.world_map_feeder.feed(
                cli,
                face_detections,
                face_frame,
                charger_detections,
                aruco_detections,
                body_roll_rad=self.fs.body_roll_rad,
                body_pitch_rad=self.fs.body_pitch_rad,
            )

            # Floor projection + occupancy (optional)
            self._process_floor(cli, img_bgr, head_angle_rad)

        except (OSError, ValueError, RuntimeError) as e:
            logger_cubes.error(f"Error processing camera image: {e}", exc_info=True)

    # ------------------------------------------------------------------
    # Implementation details
    # ------------------------------------------------------------------

    def _update_face_expression(self, cli, face_detections, face_due: bool) -> None:
        """Mirror face detection onto the procedural face (Happiness)."""
        anim_ctrl = getattr(cli, "anim_controller", None)
        if anim_ctrl is None:
            return
        if face_detections:
            anim_ctrl.set_face_expression(Happiness())
        elif face_due:
            # Only clear when we actually ran detection and found nothing
            anim_ctrl.clear_face_expression()

    def _process_floor(self, cli, img_bgr, head_angle_rad: float) -> None:
        """Project the floor, dispatch the event, publish image + occupancy."""
        if self.floor_pipeline is None:
            return

        robot_pose = cli.pose if hasattr(cli, "pose") else None
        floor_img, occ_grid, occ_map_image = self.floor_pipeline.process(img_bgr, head_angle_rad, robot_pose)
        if floor_img is None:
            return

        cli.dispatch(event.EvtFloorProjectedImage, cli, floor_img, occ_grid)
        self.sink.push_floor_frame(floor_img)

        # Publish the occupancy map image for the browser overlay
        occ = self.floor_pipeline.occupancy_map
        if occ_map_image is not None and self.floor_pipeline.occupancy_enabled and occ is not None:
            self.sink.push_occupancy_frame(occ_map_image, occ.origin[0], occ.origin[1])

        # Sync floor grid dimensions to browser on first frame
        fp = self.floor_pipeline.floor_projector
        if fp is not None:
            size, center = fp.floor_size, fp.floor_center
            self.sink.set_floor_grid((float(size[0]), float(size[1])), (float(center[0]), float(center[1])))
