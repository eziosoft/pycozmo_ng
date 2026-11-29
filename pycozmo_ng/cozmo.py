"""
Cozmo — public API for controlling the Cozmo robot.

This is the main entry point for library users. It provides a clean,
high-level interface to all robot capabilities while hiding internal
implementation details.

Usage:
    from pycozmo_ng import Cozmo

    cozmo = Cozmo()
    with cozmo.connect():
        cozmo.vision.start()
        cozmo.navigator.drive_to(x=100, y=0)
        cozmo.run()
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image
    from typing_extensions import Self

    from pycozmo_ng.vision.annotation import AnnotationEngine
    from pycozmo_ng.vision.calibration.camera_calibration import CameraCalibration
    from pycozmo_ng.vision.cube_detector.detection_pipeline import CubeDetection
    from pycozmo_ng.vision.occupancy_map import OccupancyMap

import pycozmo_ng
from pycozmo_ng.brain import Brain
from pycozmo_ng.cubes.carry_state import CarryState
from pycozmo_ng.cubes.identity import to_cube_id, to_world_index
from pycozmo_ng.logger import logger, setup_basic_logging
from pycozmo_ng.navigation.world_map import CubeState, WorldMap
from pycozmo_ng.protocol import protocol_encoder
from pycozmo_ng.vision.cube_detector.detection_pipeline import DetectionPipeline
from pycozmo_ng.vision.distance_rings import DistanceRings
from pycozmo_ng.vision.vision_setup import VisionSetup
from pycozmo_ng.web.viewer_server import WebViewerServer


class VisionAPI:
    """High-level vision interface: start/stop, frame access, detections."""

    def __init__(self, brain: Brain):
        self._brain = brain

    def start(self, resolution=None, **kwargs) -> None:
        """Set up the vision pipeline and enable the camera.

        Convenience for the common case — equivalent to calling
        :meth:`Cozmo.setup_vision` followed by :meth:`Cozmo.enable_camera`.

        Args:
            resolution: ImageResolution enum (default: QVGA).
            **kwargs: :class:`VisionSetup` fields — see
                :meth:`Cozmo.setup_vision`.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        brain = self._brain
        if brain.cli is None:
            raise RuntimeError("Not connected - call Cozmo.connect() first")
        brain.setup_vision(VisionSetup(**kwargs))
        brain.camera.enable(resolution)

    def stop(self) -> None:
        """Stop the camera stream (no-op when not connected)."""
        brain = self._brain
        if brain.cli is None:
            return
        brain.camera.disable()

    @property
    def annotation(self) -> AnnotationEngine | None:
        """Access the annotation engine for configuring display options."""
        return self._brain.annotation_engine

    @property
    def distance_rings(self) -> DistanceRings | None:
        """The ground distance-ring overlay, or ``None`` when disabled."""
        return self._brain.distance_rings

    @property
    def latest_frame(self) -> Image.Image | None:
        """Get the latest raw camera frame."""
        return self._brain.frame_state.latest_raw_frame

    @property
    def active(self) -> bool:
        """Whether the camera stream is enabled (frames should be arriving)."""
        return self._brain.camera.active

    @property
    def frame_age_s(self) -> float | None:
        """Seconds since the last decoded frame, or ``None`` before the first.

        The freshness check for every frame-derived read: a populated
        frame with a growing age means the camera stopped producing.
        """
        frame_state = self._brain.frame_state
        if frame_state.latest_raw_frame is None:
            return None
        return max(0.0, time.time() - frame_state.last_frame_time)

    @property
    def latest_annotated_frame(self) -> Image.Image | None:
        """Get the latest annotated camera frame."""
        return self._brain.frame_state.latest_annotated_frame

    @property
    def latest_detections(self) -> list[CubeDetection]:
        """Get the latest cube detections."""
        with self._brain.frame_state.detections_lock:
            return list(self._brain.frame_state.latest_detections)

    @property
    def detection_pipeline(self) -> DetectionPipeline | None:
        """Access the underlying detection pipeline for advanced use."""
        return self._brain.detection_pipeline

    @property
    def occupancy_map(self) -> OccupancyMap | None:
        """World-frame occupancy grid (free/occupied/unknown), or ``None`` when disabled.

        Built by the vision floor pipeline (``setup_vision(enable_occupancy_map=True)``)
        and read-only from here — the same grid ``AStarPlanner`` plans on.
        """
        floor_pipeline = self._brain.floor_pipeline
        if floor_pipeline is None:
            return None
        return floor_pipeline.occupancy_map

    @property
    def camera_calibration(self) -> CameraCalibration | None:
        """Get the camera calibration (available after setup_vision)."""
        return self._brain.camera_calibration

    @property
    def camera_settings(self) -> dict:
        """Camera settings currently in force (gain, exposure_ms, ...)."""
        return self._brain.camera.settings

    def apply_settings(self, settings: dict) -> dict:
        """Apply a partial camera-settings update and return the applied state.

        Omitted keys keep their current values; unknown keys are
        dropped. Equivalent to the browser's ``camera_settings`` action.

        Args:
            settings: Any subset of the camera settings vocabulary.

        Returns:
            The settings in force after the update.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        if self._brain.cli is None:
            raise RuntimeError("Not connected - call Cozmo.connect() first")
        return self._brain.camera.apply_settings(settings)


class CubesAPI:
    """High-level cube interface (cube IDs are 1-3).

    All cubes are connected simultaneously, one prop slot each
    (``SetPropSlot``, command 0x05; slots 0-4, cubes take ``cube_id - 1``).
    :meth:`start_lights` opens all connections and runs a
    background keepalive thread that reconnects dropped cubes;
    :meth:`start_indicator` shows state on the LEDs; :meth:`set_lights`
    changes the LED color on demand.
    """

    def __init__(self, brain: Brain):
        self._brain = brain

    @property
    def connected(self) -> list[int]:
        """Cube IDs (1-3) currently connected over BLE."""
        return list(self._brain.cubes.connected_cubes.keys())

    def discover(self) -> None:
        """Discover available cubes and build the factory_id mapping."""
        self._require_connection()
        self._brain.cubes.setup_cube_mapping(self._brain.cli)

    def connect(self) -> None:
        """Connect to all discovered cubes simultaneously (persistent)."""
        self._require_connection()
        self._brain.cubes.connect_all_cubes(self._brain.cli)

    def start_lights(self, light=None) -> None:
        """Start the cube keepalive thread to connect and light all cubes.

        Connects all discovered cubes simultaneously, sets their LEDs,
        and runs a background thread that reconnects dropped cubes and
        refreshes ``CubeId`` + ``CubeLights`` on every tick.

        Args:
            light: Default :class:`~pycozmo_ng.lights.LightState` for cube
                LEDs. Defaults to green.
        """
        self._require_connection()
        self._brain.cubes.start_keepalive(self._brain.cli, light)

    def stop_lights(self) -> None:
        """Stop the indicator and keepalive threads, and disconnect all cubes.

        The cubes are darkened before their slots are released, so a cube put
        away is not left glowing.
        """
        self._brain.cube_indicator.stop()
        self._brain.cubes.stop_keepalive()
        if self._brain.cli is not None:
            self._brain.cubes.disconnect_all_cubes(self._brain.cli)

    def set_lights(self, light) -> None:
        """Set LED state on all connected cubes.

        Args:
            light: A :class:`~pycozmo_ng.lights.LightState` applied to
                all four corners of every connected cube.
        """
        self._require_connection()
        self._brain.cubes.set_cube_lights(self._brain.cli, light)

    def start_indicator(self) -> None:
        """Show cube state on the LEDs, and keep idle cubes dark.

        Starts a background thread that owns the cube LEDs:

        - two green blinks when a cube connects,
        - dim blue while the robot can see the cube,
        - red while the robot is going to pick it up (grab or stack),
        - off otherwise, so a cube that is just sitting there costs no battery.

        The keepalive's periodic LED refresh is paused while the indicator
        runs; only changes are sent.
        """
        self._require_connection()
        self._brain.cube_indicator.start(self._brain.cli)

    def stop_indicator(self) -> None:
        """Stop the indicator and hand the LEDs back to the keepalive."""
        self._brain.cube_indicator.stop()

    def _require_connection(self) -> None:
        if self._brain.cli is None:
            raise RuntimeError("Not connected - call Cozmo.connect() first")


class CarryAPI:
    """Whether the robot is carrying a cube on its lift — checked on demand.

    The answer comes from the post-grab visibility heuristic (see
    ``pycozmo_ng.cubes.carry_state``): after a grab nothing is judged until
    the fork has finished rising (lift in position), then with the forks
    up, a grabbed cube that is still in camera view is on the floor (grab
    missed), while one that left the frame is riding the forks. Seeing
    the cube resolves the answer to not carrying until the next grab
    (driving away afterwards cannot flip it back). Forks settled down
    reads as not carrying.

    Example:
        cozmo.navigator.approach_cube(1)
        ...
        if cozmo.carry.is_carrying:
            print(f"holding cube {cozmo.carry.cube_id}")
    """

    def __init__(self, brain: Brain):
        self._brain = brain

    @property
    def state(self) -> CarryState:
        """``CarryState.CARRYING`` / ``NOT_CARRYING`` / ``UNKNOWN``."""
        return self._brain.carry.state

    @property
    def is_carrying(self) -> bool | None:
        """``True`` / ``False``, or ``None`` when it cannot be determined."""
        return self._brain.carry.is_carrying

    @property
    def cube_id(self) -> int | None:
        """Cube ID (1-3) whose grab is being observed, or ``None``."""
        return self._brain.carry.cube_id

    @property
    def on_forks(self) -> bool:
        """Is a cube believed to be on the raised forks right now?

        ``True`` while carrying (or right after a grab, before the fork
        finished rising) — the predicate for stacking a cube on another.
        """
        return self._brain.carry.on_forks

    def clear(self) -> None:
        """Forget the observation (cube placed / forks lowered)."""
        self._brain.carry.clear()


class NavigatorAPI:
    """High-level navigation interface (world positions in mm, cube IDs 1-3)."""

    def __init__(self, brain: Brain):
        self._brain = brain
        self._navigator = brain.navigator

    def drive_to(self, x: float, y: float, **kwargs) -> bool:
        """Drive to a world position (mm)."""
        return self._navigator.drive_to_point(x, y, **kwargs)

    def approach_cube(self, cube_id: int) -> bool:
        """Approach and align with the cube with the given ID (1-3).

        Returns True if a cube visit was actually started, False when
        refused: the cube is not in the world map, there is no robot
        connection, or another cube visit (approach/stack) is in flight.
        While a cube is on the raised forks, approaching a *different*
        cube stacks the held cube on it.
        """
        return self._navigator.approach_cube(cube_id)

    def stack_cube(self, cube_id: int) -> bool:
        """Carry the held cube to the given cube ID (1-3) and stack it.

        Requires a cube on the raised forks (see ``cozmo.carry``).
        Returns True if the stack was started, False when refused (no
        cube on the forks, the target is the held cube or unknown, or
        another cube visit is in flight).
        """
        return self._navigator.stack_cube(cube_id)

    def dock(self) -> None:
        """Drive back to dock/origin (in the background)."""
        self._navigator.dock()

    def dock_on_aruco(self, marker_id: int = 0) -> bool:
        """Drive to an ArUco marker and reverse into it until charging.

        The robot levels its head and drives to the point in front of the
        charger — 20 cm out along the charger's own facing axis, facing it
        (id=0 by default — the charger marker) — driving the approach
        again if the first close look at the marker moves that point.
        Then it reverses at low speed until the charger contacts are
        detected or a timeout fires.  Returns True if the dock attempt was
        started (marker known), False otherwise.
        """
        return self._navigator.dock_on_aruco(marker_id)

    def stop(self) -> None:
        """Stop all movement."""
        self._navigator.stop()

    def navigate_to(self, x: float, y: float) -> None:
        """Navigate to a world position (mm) in the background.

        Uses the A* path when enabled (see :meth:`set_astar_enabled`),
        otherwise the firmware path follower. Supersedes any navigation
        already in flight; observe it through :attr:`active_motions`.
        """
        self._navigator.navigate_to(x, y)

    def move_by(self, distance_mm: float, speed_mmps: float = 60.0) -> bool:
        """Drive straight forward (positive) or reverse (negative) by ``distance_mm``.

        The move is projected from the current pose and keeps the
        starting heading. Returns True when the distance was covered
        (False when not connected, interrupted, or timed out).
        """
        return self._navigator.move_by(distance_mm, speed_mmps=speed_mmps)

    def turn_by(self, angle_deg: float) -> bool:
        """Turn in place by a relative angle (degrees, positive = CCW/left).

        Angles past ±180° take the short way around. Returns True when
        the heading settled within tolerance.
        """
        return self._navigator.turn_by(math.radians(angle_deg))

    def cancel_navigation(self) -> None:
        """Cancel background navigation and stop the motors.

        Leaves other motion (approach, dock) untouched.
        """
        self._navigator.navigate_to(None)

    @property
    def active_motions(self) -> tuple[str, ...]:
        """Names of motion jobs running right now (``navigate``, ``approach``, ...)."""
        return self._brain.motion.active_names

    def set_astar_enabled(self, enabled: bool) -> None:
        """Enable or disable A* obstacle-avoiding pathfinding."""
        self._navigator.set_astar_enabled(enabled)

    def is_astar_enabled(self) -> bool:
        """Return whether A* pathfinding is currently enabled."""
        return self._navigator.astar.enabled


class WorldMapAPI:
    """Read-only access to the world map (world frame, mm).

    Cube-facing members use cube IDs 1-3 like the rest of the public
    API; conversion to the world-map index (0-2) happens here, through
    ``pycozmo_ng.cubes.identity``.
    """

    def __init__(self, brain: Brain):
        self._world_map: WorldMap = brain.world_map

    @property
    def robot_pose(self) -> tuple[np.ndarray, float]:
        """Get current robot pose (position, yaw)."""
        return self._world_map.get_robot_pose()

    @property
    def cubes(self) -> dict[int, CubeState]:
        """Get all known cube poses, keyed by cube ID (1-3)."""
        return {to_cube_id(cube_index): state for cube_index, state in self._world_map.get_cubes().items()}

    @property
    def path(self) -> list[np.ndarray]:
        """Get the robot's path trail (world frame, mm)."""
        return self._world_map.get_path_points()

    def get_cube(self, cube_id: int) -> CubeState | None:
        """Get one cube's world state by cube ID (1-3), or None if unknown.

        Raises:
            ValueError: If ``cube_id`` is outside 1-3.
        """
        return self._world_map.get_cube(to_world_index(cube_id))

    def get_world_state(self) -> dict:
        """Full world snapshot as plain JSON-able data (world frame, mm/rad).

        Keys: ``robot`` (position, yaw, origin_id), ``cubes`` (world-map
        index 0-2 -> pose), ``faces``, ``charger``, ``aruco_markers``,
        ``path_points``, ``astar_path``. Cube-facing members of this
        class use IDs 1-3; this raw snapshot keeps the map's own keys —
        use :meth:`get_cube` for the ID-based view.
        """
        return self._world_map.get_world_state()


class SensorsAPI:
    """Read-only access to robot sensors."""

    def __init__(self, brain: Brain):
        self._brain = brain

    @property
    def battery_voltage(self) -> float:
        cli = self._brain.cli
        return cli.battery_voltage if cli else 0.0

    @property
    def imu(self) -> dict[str, Any]:
        """Get IMU data (accel, gyro)."""
        cli = self._brain.cli
        if cli:
            return {
                "accel": cli.accel,
                "gyro": cli.gyro,
            }
        return {"accel": (0, 0, 0), "gyro": (0, 0, 0)}

    @property
    def gyro_bias(self) -> tuple[float, float, float]:
        """Estimated gyro bias (rad/s, body frame) as ``(x, y, z)``.

        A running mean over stationary ``RobotState`` samples (COZMO-91); zero
        until enough still samples accumulate. Subtract it from
        :attr:`imu`'s gyro for a drift-corrected rate.
        """
        return self._brain.body_attitude.bias_xyz

    @property
    def attitude(self) -> dict[str, float]:
        """Estimated body attitude in degrees (COZMO-93): ``roll``/``pitch``/``yaw``."""
        att = self._brain.body_attitude
        return {"roll": att.roll_deg, "pitch": att.pitch_deg, "yaw": att.yaw_deg}

    @property
    def cliff(self) -> int | None:
        """Get cliff sensor data."""
        cli = self._brain.cli
        return cli.cliff_data if cli else None

    @property
    def wheel_speeds(self):
        """Get wheel speeds (mm/s)."""
        cli = self._brain.cli
        if cli:
            return {
                "left": cli.left_wheel_speed.mmps,
                "right": cli.right_wheel_speed.mmps,
            }
        return {"left": 0, "right": 0}

    @property
    def head_angle(self) -> float:
        """Get head angle in degrees."""
        cli = self._brain.cli
        return cli.head_angle.degrees if cli else 0.0

    @property
    def lift_height(self) -> float:
        """Get lift height in mm."""
        cli = self._brain.cli
        return cli.lift_position.height.mm if cli else 0.0

    @property
    def is_charging(self) -> bool:
        """Whether the robot reports charging right now."""
        cli = self._brain.cli
        if cli is not None:
            # Live status bits: a robot docked before the connection came
            # up emits no charger-change event, so the event-mirrored
            # DockState can miss it for the whole session.
            return bool(cli.robot_charging)
        with self._brain.dock_state.lock:
            return self._brain.dock_state.charging

    @property
    def on_charger(self) -> bool:
        """Whether the robot believes it is on the charger."""
        cli = self._brain.cli
        if cli is not None:
            return bool(cli.robot_on_charger)
        with self._brain.dock_state.lock:
            return self._brain.dock_state.on_charger

    @property
    def picked_up(self) -> bool:
        """Whether the robot is currently picked up."""
        cli = self._brain.cli
        return bool(cli.robot_picked_up) if cli else False

    @property
    def moving(self) -> bool:
        """Whether the wheels are reported as moving."""
        cli = self._brain.cli
        return bool(cli.robot_moving) if cli else False


class WebViewerAPI:
    """High-level web viewer interface."""

    def __init__(self, brain: Brain):
        self._brain = brain
        self._web_viewer: WebViewerServer = brain.web_viewer

    def start(self, port: int = 8765) -> None:
        """Start the web viewer server."""
        self._brain.start_web_viewer(port)

    def stop(self) -> None:
        """Stop the web viewer server."""
        self._brain.stop_web_viewer()

    @property
    def is_running(self) -> bool:
        """Whether the web viewer server is running."""
        return self._web_viewer.is_running


class McpAPI:
    """MCP server interface — let LLM clients drive Cozmo and read its state.

    The server speaks MCP streamable HTTP in-process (like the web
    viewer). It binds all interfaces by default so LLM hosts on the LAN
    can reach it; the endpoint is ``http://<host-ip>:8767/mcp``. Requires
    the optional extra::

        pip install 'pycozmo-ng[mcp]'

    Example:
        cozmo.mcp.start()
        # ... point an MCP client at http://<this-machine-ip>:8767/mcp ...
        cozmo.mcp.stop()
    """

    def __init__(self, cozmo: Cozmo):
        self._cozmo = cozmo
        self._server: Any = None

    def start(self, host: str = "0.0.0.0", port: int = 8767, auth_token: str | None = None) -> None:
        """Start the MCP server (no-op when already running).

        Args:
            host: Bind address (default all interfaces — the tool
                surface can move the robot, so pass ``127.0.0.1`` to
                keep it local to this machine).
            port: TCP port (default 8767).
            auth_token: When set, require ``Authorization: Bearer <token>``
                on every request (401 otherwise). Leave ``None`` for no
                authentication (the default).

        Raises:
            RuntimeError: If the ``mcp`` package is not installed.
        """
        if self._server is not None and self._server.is_running:
            return
        from pycozmo_ng.mcp.server import McPServer

        self._server = McPServer(self._cozmo, host=host, port=port, auth_token=auth_token)
        self._server.start()

    def stop(self) -> None:
        """Stop the MCP server (no-op when not running)."""
        if self._server is not None:
            self._server.stop()
            self._server = None

    @property
    def is_running(self) -> bool:
        """Whether the MCP server is serving."""
        return self._server is not None and self._server.is_running

    @property
    def url(self) -> str | None:
        """Endpoint URL for an MCP client, or None when not running."""
        if self._server is None or not self._server.is_running:
            return None
        return self._server.url


class Cozmo:
    """Main entry point for the PyCozmo-NG library.

    Provides a clean, high-level interface to the Cozmo robot.
    All subsystems are accessible as properties.

    Example:
        cozmo = Cozmo()
        with cozmo.connect():
            cozmo.vision.start()
            print(cozmo.sensors.battery_voltage)
            cozmo.navigator.drive_to(x=100, y=0)
    """

    def __init__(self):
        self._brain = Brain()
        self._connected = False
        self._cli = None

        # Public subsystem APIs (lazy-initialized)
        self._vision: VisionAPI | None = None
        self._cubes: CubesAPI | None = None
        self._carry: CarryAPI | None = None
        self._navigator: NavigatorAPI | None = None
        self._world_map: WorldMapAPI | None = None
        self._sensors: SensorsAPI | None = None
        self._web_viewer: WebViewerAPI | None = None
        self._mcp: McpAPI | None = None

    @property
    def vision(self) -> VisionAPI:
        if self._vision is None:
            self._vision = VisionAPI(self._brain)
        return self._vision

    @property
    def cubes(self) -> CubesAPI:
        if self._cubes is None:
            self._cubes = CubesAPI(self._brain)
        return self._cubes

    @property
    def carry(self) -> CarryAPI:
        if self._carry is None:
            self._carry = CarryAPI(self._brain)
        return self._carry

    @property
    def navigator(self) -> NavigatorAPI:
        if self._navigator is None:
            self._navigator = NavigatorAPI(self._brain)
        return self._navigator

    @property
    def world_map(self) -> WorldMapAPI:
        if self._world_map is None:
            self._world_map = WorldMapAPI(self._brain)
        return self._world_map

    @property
    def sensors(self) -> SensorsAPI:
        if self._sensors is None:
            self._sensors = SensorsAPI(self._brain)
        return self._sensors

    @property
    def web_viewer(self) -> WebViewerAPI:
        if self._web_viewer is None:
            self._web_viewer = WebViewerAPI(self._brain)
        return self._web_viewer

    @property
    def mcp(self) -> McpAPI:
        if self._mcp is None:
            self._mcp = McpAPI(self)
        return self._mcp

    def connect(
        self,
        host: str = "172.31.1.1",
        port: int = 5551,
        **kwargs,
    ) -> Cozmo:
        """Connect to the Cozmo robot.

        Args:
            host: Robot IP address (default: 172.31.1.1 on Cozmo AP)
            port: Robot port (default: 5551)
            **kwargs: Passed to Client constructor.

        Returns:
            Self for chaining.
        """
        if self._connected:
            return self

        setup_basic_logging()
        self._cli = pycozmo_ng.Client(
            robot_addr=(host, port),
            **kwargs,
        )
        self._cli.start()
        self._cli.connect()
        self._cli.wait_for_robot()
        self._brain.cli = self._cli
        self._brain.setup_sensors()
        self._connected = True
        return self

    def disconnect(self):
        """Disconnect from the robot and tear down every subsystem.

        Stops the cube worker (before disconnecting the client — packets after
        a ``Disconnect`` are what the robot dislikes, see ``AGENTS.md``), the
        remote control, the web viewer and the MCP server, then disconnects the
        client. Idempotent, so ``run()`` and ``__exit__`` can both call it.
        """
        if self._connected and self._cli:
            self._teardown_subsystems()
            self._cli.disconnect()
            self._cli.stop()
            self._connected = False

    def _teardown_subsystems(self) -> None:
        """Stop every optional subsystem this instance may have started.

        Idempotent: each step is a no-op when the subsystem was never started
        or is already stopped. The cube worker is stopped *before* the client
        disconnects, so this runs before ``cli.disconnect()``. (COZMO-79)
        """
        brain = self._brain
        brain.cube_indicator.stop()
        brain.cubes.stop_keepalive()
        if self._cli is not None:
            brain.cubes.disconnect_all_cubes(self._cli)
        brain.stop_remote_control()
        brain.stop_web_viewer()
        if self._mcp is not None:
            self._mcp.stop()

    def __enter__(self) -> Self:
        """Context manager entry - connects and returns self."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - disconnects."""
        self.disconnect()

    @property
    def cli(self):
        """Access the underlying pycozmo_ng Client for advanced use."""
        return self._cli

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _require_connection(self) -> None:
        """Raise a clear error when a robot action is attempted while disconnected.

        Mirrors ``CubesAPI._require_connection`` so the whole facade fails the
        same way — a ``RuntimeError`` that says to connect — instead of an
        ``AttributeError`` on ``self._cli`` being ``None``. (COZMO-78)
        """
        if self._cli is None or not self.is_connected:
            raise RuntimeError("Not connected - call Cozmo.connect() first")

    # ------------------------------------------------------------------
    # Camera control (convenience methods)
    # ------------------------------------------------------------------

    def enable_camera(self, resolution=None, **kwargs):
        """Enable the camera with optional resolution.

        Args:
            resolution: ImageResolution enum or name (default: QVGA)
            **kwargs: Camera settings overrides (gain, exposure_ms, ...)

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._brain.camera.enable(resolution, **kwargs)

    def set_head_angle(self, angle_deg: float, **kwargs):
        """Set head angle in degrees.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.set_head_angle(pycozmo_ng.util.Angle(degrees=angle_deg).radians, **kwargs)

    def set_lift_height(self, height_mm: float, **kwargs):
        """Set lift height in mm.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.set_lift_height(height_mm, **kwargs)

    def drive_wheels(self, left_mmps: float, right_mmps: float, **kwargs):
        """Drive wheels at specified speeds (mm/s).

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.drive_wheels(left_mmps, right_mmps, **kwargs)

    def stop_all_motors(self):
        """Stop all motors.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.stop_all_motors()

    def say(self, text: str) -> None:
        """Say text through the Cozmo robot using offline TTS.

        Synthesizes text to a WAV file (cached for repeated calls)
        and plays it through the robot's audio pipeline.

        Args:
            text: The text to speak.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.say(text)

    # ------------------------------------------------------------------
    # Vision setup
    # ------------------------------------------------------------------

    def setup_vision(self, setup: VisionSetup | None = None, **overrides) -> None:
        """Set up the vision pipeline and register all internal event handlers.

        The options are declared exactly once — as the fields of
        :class:`~pycozmo_ng.vision.vision_setup.VisionSetup` — and this entry
        point accepts all of them, either as a pre-built instance or as
        individual keyword overrides. There is no second, shorter parameter
        list to keep in sync: anything the internal setup understands is
        accepted here too, and an unknown option raises ``TypeError``.

        Requires a connection: when the calibration is omitted it is
        retrieved from the robot.

        Args:
            setup: Options to apply (defaults to ``VisionSetup()`` defaults).
            **overrides: Individual ``VisionSetup`` fields to change, e.g.
                ``setup_vision(process_every_n_frames=3,
                enable_occupancy_map=True)``.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._brain.setup_vision(replace(setup or VisionSetup(), **overrides))

    # ------------------------------------------------------------------
    # Annotation options
    # ------------------------------------------------------------------

    def set_vision_annotation_options(
        self,
        show_confidence: bool = True,
        show_cube_id: bool = True,
        box_thickness: int = 2,
    ) -> None:
        """Configure the annotation engine display options."""
        if self._brain.annotation_engine is None:
            return
        self._brain.annotation_engine.show_confidence = show_confidence
        self._brain.annotation_engine.show_cube_id = show_cube_id
        self._brain.annotation_engine.box_thickness = box_thickness

    # ------------------------------------------------------------------
    # Robot center calibration
    # ------------------------------------------------------------------

    def calibrate_robot_center(
        self,
        timeout_s: float = 30.0,
        resolution=None,
    ) -> float | None:
        """Calibrate the robot center by tilting head down and detecting circles.

        Arms a robot-center run, takes one reading per frame that sees the
        ring markers, and freezes their average as the session offset.

        Returns the lateral offset in mm, or None if detection failed.
        """
        dp = self._brain.detection_pipeline
        if dp is None or dp.robot_center_calibration is None:
            raise RuntimeError("Not set up - call Cozmo.setup_vision() before calibrate_robot_center")

        logger.info("Calibrating robot center (head to max-down)...")

        # Frames now feed fresh readings; the previous session value stays in
        # force until this run publishes its average.
        calib = dp.robot_center_calibration
        calib.arm()

        try:
            # Temporarily switch to manual exposure for calibration
            self._brain.camera.apply_settings({"gain": 8.0, "exposure_ms": 300, "auto_exposure_enabled": False})
            time.sleep(2.0)

            self._cli.set_head_angle(pycozmo_ng.robot.MIN_HEAD_ANGLE.radians, accel=30.0, max_speed=30.0)
            time.sleep(3.0)

            deadline = time.monotonic() + timeout_s
            while len(calib.readings) < 10 and time.monotonic() < deadline:
                time.sleep(0.1)
        finally:
            # Return head to normal and restore the standard auto-exposure config
            self._cli.set_head_angle(0.0, accel=30.0, max_speed=30.0)
            time.sleep(1.0)
            self._brain.camera.enable(resolution)
            calib.disarm()

        readings = calib.readings
        if readings:
            avg_offset = sum(readings) / len(readings)
            calib.freeze(avg_offset)
            logger.info(
                "Robot center detected: lateral_offset=%+.2f mm (avg of %d frames)",
                avg_offset,
                len(readings),
            )
            return avg_offset

        logger.warning("Robot center NOT detected (circles not found)")
        return None

    # ------------------------------------------------------------------
    # Remote control
    # ------------------------------------------------------------------

    def enable_remote_control(self) -> None:
        """Wire browser keyboard input to Cozmo's motors."""
        self._brain.install_remote_control(self._cli)

    # ------------------------------------------------------------------
    # Cube discovery and lights
    # ------------------------------------------------------------------

    def discover_cubes(self) -> None:
        """Discover available cubes and build factory_id mapping."""
        self.cubes.discover()

    def start_cube_lights(self, light=None) -> None:
        """Start the cube BLE keepalive (persistent multi-connection).

        Args:
            light: Default :class:`~pycozmo_ng.lights.LightState` for cube
                LEDs. Defaults to green.
        """
        self.cubes.start_lights(light)

    def stop_cube_lights(self) -> None:
        """Stop the cube BLE keepalive and disconnect all cubes."""
        self.cubes.stop_lights()

    def set_cube_lights(self, light) -> None:
        """Set LED state on all connected cubes."""
        self.cubes.set_lights(light)

    def start_cube_indicator(self) -> None:
        """Start the cube indicator — the steady-state cube LEDs.

        Blinks twice when a cube connects, shows dim blue while the robot can
        see a cube, red while the robot goes to pick one up, and keeps idle
        cubes dark to save battery. See :meth:`CubesAPI.start_indicator`.
        """
        self.cubes.start_indicator()

    def stop_cube_indicator(self) -> None:
        """Stop the cube indicator (cubes stay connected, LEDs are handed back)."""
        self.cubes.stop_indicator()

    # ------------------------------------------------------------------
    # Localization
    # ------------------------------------------------------------------

    def set_origin(self) -> None:
        """Set the localization origin to the current robot position.

        Raises:
            RuntimeError: If not connected to the robot.
        """
        self._require_connection()
        self._cli.conn.send(protocol_encoder.SetOrigin())
        logger.info("Origin set to current position")

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Run the headless main loop. Blocks until disconnected or interrupted."""
        self._brain.run(self._cli)
        self._teardown_subsystems()
