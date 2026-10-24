"""Coalescing state broadcast policy for the viewer WebSocket.

The state message is only worth sending when the world changed *and* the
send interval elapsed. The dirty flag and the throttle used to live inline
in ``WebViewerServer._broadcast_loop`` (with a second, parallel copy of
the decision in the tests) — how the "skip when clean" check drifted from
the "skip when throttled" one. This module owns the whole decision:

* :meth:`mark_dirty` flags that the next state build may have changed;
* :meth:`take` answers the one question the broadcast asks — "does the
  browser need a state message now?" — and marks it sent in the same call,
  so the changed/send/mark-sent decision exists exactly once.
"""

from __future__ import annotations

__all__ = ["BROADCAST_INTERVAL_S", "StateBroadcaster"]

#: Default minimum seconds between two state broadcasts.
BROADCAST_INTERVAL_S: float = 0.05


class StateBroadcaster:
    """Dirty-flag + interval-throttle policy for the state broadcast."""

    def __init__(self, interval_s: float = BROADCAST_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self.dirty = False
        self._last_broadcast_time = 0.0

    def mark_dirty(self) -> None:
        """Flag that the next state build may have changed."""
        self.dirty = True

    def take(self, now: float) -> bool:
        """Answer whether a state message is due now, and mark it sent.

        True means the caller should send; False means skip — clean state
        or throttled within ``interval_s``. When a send happens, the dirty
        flag is consumed and the throttle window restarts.
        """
        if not self.dirty:
            return False
        if now - self._last_broadcast_time < self.interval_s:
            return False
        self.dirty = False
        self._last_broadcast_time = now
        return True
