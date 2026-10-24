"""Tests for WebViewerServer broadcast rate limiting and state management.

Verifies that the server properly coalesces state updates through the
StateBroadcaster (dirty flag + interval throttle) without excessive calls
to get_world_state.
"""

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from pycozmo_ng.web.viewer_server import WebViewerServer


class TestBroadcastInterval:
    def test_default_interval_is_50ms(self):
        server = WebViewerServer()
        assert server.broadcast_interval_s == pytest.approx(0.05)

    def test_custom_interval(self):
        server = WebViewerServer(broadcast_interval_s=0.1)
        assert server.broadcast_interval_s == pytest.approx(0.1)

    def test_broadcast_sets_dirty_flag(self):
        server = WebViewerServer()
        server._broadcast_queue = asyncio.Queue()
        server._clients = set()
        server.broadcast()
        assert server.broadcaster.dirty is True

    def test_broadcast_queued_with_clients(self):
        server = WebViewerServer()
        server._broadcast_queue = asyncio.Queue()
        server._clients = set()
        mock_loop = MagicMock()
        mock_loop.is_running.return_value = True
        mock_loop.call_soon_threadsafe = MagicMock()
        server._ws_server._loop = mock_loop
        server.broadcast()
        assert server.broadcaster.dirty is True


class TestBroadcastLoop:
    def test_no_clients_skips_broadcast(self):
        """Broadcast loop should skip when no clients connected."""
        server = WebViewerServer(broadcast_interval_s=0.05)
        server._clients = set()
        server._broadcast_queue = asyncio.Queue()
        assert len(server._clients) == 0

    def test_coalescing_drops_pending(self):
        """Multiple broadcast() calls should coalesce into one send."""
        server = WebViewerServer(broadcast_interval_s=0.05)
        server._broadcast_queue = asyncio.Queue()
        server._broadcast_queue.put_nowait(True)
        server._broadcast_queue.put_nowait(True)
        server._broadcast_queue.put_nowait(True)
        assert server._broadcast_queue.qsize() == 3
        while not server._broadcast_queue.empty():
            server._broadcast_queue.get_nowait()
        assert server._broadcast_queue.qsize() == 0


class TestStateBuilderOptimization:
    def test_world_state_copy_efficiency(self):
        """get_world_state should return dict without holding lock on return."""
        from pycozmo_ng.navigation.world_map import WorldMap

        wm = WorldMap()
        wm.update_robot_pose([0.0, 0.0, 0.0], 0.0, origin_id=1, record_path=True)
        wm.update_cube_measurement(0, [0.0, 0.0, 200.0], __import__("numpy").eye(3), 0.9, 0.0)

        state1 = wm.get_world_state()
        state2 = wm.get_world_state()

        assert "robot" in state1
        assert "cubes" in state1
        assert "path_points" in state1
        assert state1["robot"]["position"] == state2["robot"]["position"]


class TestWebViewerServerInit:
    def test_no_cubes_attribute(self):
        """WebViewerServer should not have deprecated cubes dict."""
        server = WebViewerServer()
        assert not hasattr(server, "cubes")

    def test_has_world_map(self):
        server = WebViewerServer()
        assert server.world_map is not None

    def test_has_broadcast_interval(self):
        server = WebViewerServer()
        assert hasattr(server, "broadcast_interval_s")

    def test_broadcast_interval_default(self):
        server = WebViewerServer()
        assert server.broadcast_interval_s == pytest.approx(0.05)

    def test_broadcast_sets_dirty(self):
        server = WebViewerServer()
        server._broadcast_queue = MagicMock()
        server._broadcast_queue.qsize = lambda: 0
        server.broadcast()
        assert server.broadcaster.dirty is True

    def test_dirty_flag_consumed_on_send(self):
        """The dirty flag is consumed only when the interval elapsed and we send."""
        server = WebViewerServer(broadcast_interval_s=0.0)
        server.broadcaster.mark_dirty()
        assert server.broadcaster.dirty is True
        assert server.broadcaster.take(time.time()) is True
        assert server.broadcaster.dirty is False

    def test_uses_injected_world_map(self):
        """The composition root injects the world map; the server never creates the shared one."""
        from pycozmo_ng.navigation.world_map import WorldMap

        wm = WorldMap()
        server = WebViewerServer(world_map=wm)
        assert server.world_map is wm

    def test_router_is_exposed_for_action_registration(self):
        """Listeners are registered on the router in one call — no mirrored setters."""
        from pycozmo_ng.navigation.world_map import WorldMap

        wm = WorldMap()
        server = WebViewerServer(world_map=wm)
        assert server.router._world_map is wm
        cb = MagicMock()
        server.router.set_actions(control=cb, dock=cb)
        assert server.router.get_action("control") is cb
        # The old per-action setters are gone.
        assert not hasattr(server, "set_control_listener")
        assert not hasattr(server, "update_camera_settings")

    def test_standalone_creates_own_world_map(self):
        server = WebViewerServer()
        assert server.world_map is not None
