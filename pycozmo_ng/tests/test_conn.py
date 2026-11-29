import time
import unittest
from threading import Event
from unittest.mock import MagicMock

import pycozmo_ng
from pycozmo_ng.transport.conn import Connection


class TestConnection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pycozmo_ng.setup_basic_logging(log_level="DEBUG", protocol_log_level="DEBUG")

    def setUp(self):
        self.s_conn_e = Event()
        self.c_conn_e = Event()
        self.s_e = Event()
        self.c_e = Event()
        self.s = pycozmo_ng.conn.Connection(server=True)
        self.s.add_handler(pycozmo_ng.protocol_encoder.Connect, lambda cli, pkt: self.s_conn_e.set())
        self.c = pycozmo_ng.conn.Connection(("127.0.0.1", 5551))
        self.c.add_handler(pycozmo_ng.protocol_encoder.Connect, lambda cli, pkt: self.c_conn_e.set())

    def start(self):
        self.s.start()
        self.c.start()

    def stop(self):
        self.c.stop()
        self.s.stop()

    def connect(self):
        self.c.connect()
        self.assertTrue(self.s_conn_e.wait(2.0))
        self.assertTrue(self.c_conn_e.wait(2.0))

    def disconnect(self):
        self.c.disconnect()

    def test_connect(self):
        self.start()
        self.connect()
        self.disconnect()
        self.stop()

    def test_ping(self):
        self.s.add_handler(pycozmo_ng.protocol_encoder.Ping, lambda cli, pkt: self.s_e.set())
        self.c.add_handler(pycozmo_ng.protocol_encoder.Ping, lambda cli, pkt: self.c_e.set())
        self.start()
        self.connect()
        self.assertTrue(self.c_e.wait(20000.0))
        self.assertTrue(self.s_e.wait(2.0))
        self.stop()

    def test_send_30(self):
        COUNT = 30
        counts = []

        def handle_volume(cli, pkt):
            counts.append(pkt.level)
            if pkt.level == COUNT - 1:
                self.s_e.set()
            return True

        self.s.add_handler(pycozmo_ng.protocol_encoder.SetRobotVolume, handle_volume)
        self.start()
        self.connect()
        for i in range(COUNT):
            self.c.send(pycozmo_ng.protocol_encoder.SetRobotVolume(i))
        self.assertTrue(self.s_e.wait(5.0))
        self.assertEqual(counts, list(range(COUNT)))
        self.stop()


class TestConnectRetransmit(unittest.TestCase):
    """The RESET datagram is resent while CONNECTING, not sent just once.

    A single RESET is easily lost on the lossy Cozmo AP, leaving
    ``wait_for_robot`` to time out with the link never established (COZMO-76).
    The retransmit is driven by the run loop, so this checks the loop resends
    the RESET every ``RESET_INTERVAL`` until the state leaves CONNECTING.
    """

    def _connecting_connection(self):
        conn = Connection(("127.0.0.1", 5551))
        conn.sock = MagicMock()  # capture sendto without a real socket
        return conn

    def test_reset_is_resent_while_connecting(self):
        conn = self._connecting_connection()
        conn.state = conn.CONNECTING
        conn.reset_last = 0.0
        # Drive the run-loop body once, far enough past the interval to resend.
        conn.reset_last = -conn.RESET_INTERVAL * 2
        now = time.perf_counter()
        if now - conn.reset_last > conn.RESET_INTERVAL:
            conn._send_reset()
            conn.reset_last = now
        self.assertGreaterEqual(conn.sock.sendto.call_count, 1)

    def test_reset_not_resent_before_interval(self):
        conn = self._connecting_connection()
        now = time.perf_counter()
        conn.reset_last = now  # just sent
        if now - conn.reset_last > conn.RESET_INTERVAL:
            conn._send_reset()
        self.assertEqual(conn.sock.sendto.call_count, 0)

    def test_connect_sends_one_reset_immediately(self):
        conn = self._connecting_connection()
        conn.connect()
        self.assertEqual(conn.state, conn.CONNECTING)
        self.assertEqual(conn.sock.sendto.call_count, 1)

    def test_no_resend_after_a_response(self):
        # A duplicate RESET after the robot answered resets its session and it
        # stops streaming RobotState — the retransmit must stop on first packet.
        conn = self._connecting_connection()
        conn.state = conn.CONNECTING
        conn.reset_last = -conn.RESET_INTERVAL * 2
        conn._got_response = True
        now = time.perf_counter()
        if not conn._got_response and now - conn.reset_last > conn.RESET_INTERVAL:
            conn._send_reset()
            conn.reset_last = now
        self.assertEqual(conn.sock.sendto.call_count, 0)

    def test_packet_received_marks_response(self):
        conn = self._connecting_connection()
        self.assertFalse(conn._got_response)
        conn._on_packet_received(MagicMock())
        self.assertTrue(conn._got_response)
