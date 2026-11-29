"""Wire layouts for the high-rate IMU messages (COZMO-92).

Recovered from ``libcozmoEngine.so`` ``Unpack``/``Pack`` (tracker COZMO-DOC-27).
These pin the payload lengths so a regeneration of ``protocol_encoder.py`` (or a
wrong ``FArrayArgument`` length) cannot silently drift.
"""

import pytest

from pycozmo_ng.protocol.protocol_encoder import (
    PACKETS_BY_ID,
    ImuDataChunk,
    ImuRawDataChunk,
    ImuRequest,
    ImuTemperature,
)


class TestImuDataChunk:
    def test_is_command_0xbf(self) -> None:
        assert (
            ImuDataChunk(
                accel_x=(0,) * 8,
                accel_y=(0,) * 8,
                accel_z=(0,) * 8,
                gyro_x=(0,) * 8,
                gyro_y=(0,) * 8,
                gyro_z=(0,) * 8,
                unknown0=0,
                unknown1=0,
                unknown2=0,
            ).id
            == 0xBF
        )
        assert PACKETS_BY_ID[0xBF] is ImuDataChunk

    def test_is_195_bytes(self) -> None:
        pkt = ImuDataChunk(
            accel_x=(0,) * 8,
            accel_y=(0,) * 8,
            accel_z=(0,) * 8,
            gyro_x=(0,) * 8,
            gyro_y=(0,) * 8,
            gyro_z=(0,) * 8,
            unknown0=0,
            unknown1=0,
            unknown2=0,
        )
        assert len(pkt.to_bytes()) == 195  # 6*8*4 + 3

    def test_round_trips_channel_major(self) -> None:
        pkt = ImuDataChunk(
            accel_x=tuple(range(8)),
            accel_y=tuple(range(8)),
            accel_z=tuple(range(8)),
            gyro_x=tuple(range(8)),
            gyro_y=tuple(range(8)),
            gyro_z=tuple(range(8)),
            unknown0=1,
            unknown1=2,
            unknown2=3,
        )
        decoded = ImuDataChunk.from_bytes(pkt.to_bytes())
        assert tuple(decoded.accel_x) == tuple(range(8))
        assert tuple(decoded.gyro_z) == tuple(range(8))
        assert (decoded.unknown0, decoded.unknown1, decoded.unknown2) == (1, 2, 3)

    def test_requires_eight_element_arrays(self) -> None:
        with pytest.raises(ValueError):
            ImuDataChunk(
                accel_x=(0, 1, 2),
                accel_y=(0,) * 8,
                accel_z=(0,) * 8,
                gyro_x=(0,) * 8,
                gyro_y=(0,) * 8,
                gyro_z=(0,) * 8,
                unknown0=0,
                unknown1=0,
                unknown2=0,
            )


class TestImuRawDataChunk:
    def test_id_and_length(self) -> None:
        pkt = ImuRawDataChunk(accel_raw=(0, 0, 0), gyro_raw=(0, 0, 0), unknown0=0, unknown1=0)
        assert pkt.id == 0xC7
        assert PACKETS_BY_ID[0xC7] is ImuRawDataChunk
        assert len(pkt.to_bytes()) == 14  # 2*3*2 + 2

    def test_round_trips(self) -> None:
        pkt = ImuRawDataChunk(accel_raw=(1, 2, 3), gyro_raw=(4, 5, 6), unknown0=7, unknown1=8)
        decoded = ImuRawDataChunk.from_bytes(pkt.to_bytes())
        assert tuple(decoded.accel_raw) == (1, 2, 3)
        assert tuple(decoded.gyro_raw) == (4, 5, 6)


class TestImuTemperature:
    def test_id_and_length(self) -> None:
        pkt = ImuTemperature(temperature=21.5)
        assert pkt.id == 0xDC
        assert PACKETS_BY_ID[0xDC] is ImuTemperature
        assert len(pkt.to_bytes()) == 4
        assert ImuTemperature.from_bytes(pkt.to_bytes()).temperature == pytest.approx(21.5)


class TestImuRequest:
    def test_id_and_length(self) -> None:
        pkt = ImuRequest(duration=1.0)
        assert pkt.id == 0x4A
        assert PACKETS_BY_ID[0x4A] is ImuRequest
        assert len(pkt.to_bytes()) == 4


class TestImuStreamBuffer:
    def test_fans_out_eight_samples(self) -> None:
        from pycozmo_ng.sensors.imu_stream import ImuStream

        stream = ImuStream()
        pkt = ImuDataChunk(
            accel_x=tuple(range(8)),
            accel_y=tuple(range(8)),
            accel_z=tuple(range(8)),
            gyro_x=tuple(range(8)),
            gyro_y=tuple(range(8)),
            gyro_z=tuple(range(8)),
            unknown0=0,
            unknown1=0,
            unknown2=0,
        )
        stream.on_imu_data(None, pkt)
        assert len(stream.samples) == 8
        newest = stream.latest()
        assert newest is not None
        assert newest.accel.x_y_z == (7.0, 7.0, 7.0)
        assert newest.gyro.x_y_z == (7.0, 7.0, 7.0)

    def test_empty_stream_has_no_latest(self) -> None:
        from pycozmo_ng.sensors.imu_stream import ImuStream

        assert ImuStream().latest() is None
