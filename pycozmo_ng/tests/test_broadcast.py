"""Tests for StateBroadcaster (web/broadcast.py).

Covers the dirty-flag + interval-throttle send decision in isolation:
clean state never sends, dirty state sends once the interval elapsed, and
the flag is consumed only when a send actually happens.
"""

import time

import pytest

from pycozmo_ng.web.broadcast import StateBroadcaster


class TestStateBroadcaster:
    def test_default_interval_is_50ms(self):
        assert StateBroadcaster().interval_s == pytest.approx(0.05)

    def test_custom_interval(self):
        assert StateBroadcaster(interval_s=0.1).interval_s == pytest.approx(0.1)

    def test_mark_dirty_sets_flag(self):
        broadcaster = StateBroadcaster()
        broadcaster.mark_dirty()
        assert broadcaster.dirty is True

    def test_take_false_when_clean(self):
        assert StateBroadcaster().take(time.time()) is False

    def test_take_false_when_throttled(self):
        broadcaster = StateBroadcaster(interval_s=10.0)
        broadcaster.mark_dirty()
        broadcaster._last_broadcast_time = time.time()  # just sent -> within interval
        # Within the send interval -> skip, keep the dirty flag.
        assert broadcaster.take(time.time()) is False
        assert broadcaster.dirty is True

    def test_take_true_when_dirty_and_interval_elapsed(self):
        broadcaster = StateBroadcaster(interval_s=0.05)
        broadcaster.mark_dirty()
        broadcaster._last_broadcast_time = time.time() - 1.0
        assert broadcaster.take(time.time()) is True

    def test_take_consumes_dirty_on_send(self):
        broadcaster = StateBroadcaster(interval_s=10.0)
        broadcaster.mark_dirty()
        broadcaster._last_broadcast_time = time.time() - 20.0
        assert broadcaster.take(time.time()) is True
        assert broadcaster.dirty is False
