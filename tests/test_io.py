import asyncio
import io
from typing import Annotated

import pytest

from binal import BinaryModel, Prefixed, UInt8, UInt16
from binal.errors import DecodeError


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_encode_decode_bytes_and_memoryview():
    packet = Packet(version=1, payload=b"Hello")
    data = packet.encode()
    assert Packet.decode(data) == packet
    assert Packet.decode(bytearray(data)) == packet
    assert Packet.decode(memoryview(data)) == packet


def test_file_io(tmp_path):
    packet = Packet(version=1, payload=b"Hello")
    path = tmp_path / "packet.bin"
    packet.write_file(path)
    assert Packet.read_file(path) == packet


def test_stream_io():
    packet = Packet(version=1, payload=b"Hello")
    buf = io.BytesIO()
    packet.write(buf)
    buf.seek(0)
    assert Packet.read(buf) == packet


def test_iter_read():
    buf = io.BytesIO()
    for i in range(3):
        Packet(version=i, payload=b"Hi").write(buf)
    buf.seek(0)
    packets = list(Packet.iter_read(buf))
    assert [p.version for p in packets] == [0, 1, 2]


def test_trailing_data_rejected():
    packet = Packet(version=1, payload=b"Hi")
    with pytest.raises(DecodeError):
        Packet.decode(packet.encode() + b"\x00")


def test_truncated_data_rejected():
    with pytest.raises(DecodeError):
        Packet.decode(b"\x01\x00")


class AsyncReader:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    async def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)


class AsyncWriter:
    def __init__(self):
        self._buf = io.BytesIO()

    def write(self, data: bytes) -> None:
        self._buf.write(data)

    async def drain(self) -> None:
        return None

    def getvalue(self) -> bytes:
        return self._buf.getvalue()


def test_read_one_record_from_multi_record_stream():
    # read() decodes one record and leaves the stream positioned
    # exactly after it (M9/A-1).
    p1 = Packet(version=1, payload=b"Hello")
    p2 = Packet(version=2, payload=b"World!")
    buf = io.BytesIO(p1.encode() + p2.encode())
    assert Packet.read(buf) == p1
    assert Packet.read(buf) == p2
    assert buf.read() == b""


class SlowStream:
    """A stream that yields at most one byte per read() call."""

    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(1 if n is None or n < 0 else min(n, 1))


def test_read_from_chunked_stream():
    p1 = Packet(version=1, payload=b"Hello")
    p2 = Packet(version=2, payload=b"World!")
    stream = SlowStream(p1.encode() + p2.encode())
    assert Packet.read(stream) == p1
    assert Packet.read(stream) == p2


def test_iter_read_large_stream():
    buf = io.BytesIO(
        b"".join(
            Packet(version=i % 256, payload=b"x" * 10).encode() for i in range(500)
        )
    )
    packets = list(Packet.iter_read(buf))
    assert len(packets) == 500
    assert packets[499].version == 499 % 256


def test_read_empty_stream_raises():
    with pytest.raises(DecodeError):
        Packet.read(io.BytesIO(b""))


def test_read_truncated_stream_raises():
    with pytest.raises(DecodeError):
        Packet.read(io.BytesIO(b"\x01\x00"))


class EmptyModel(BinaryModel):
    pass


def test_iter_read_zero_progress_raises():
    # A zero-size record with more data after it cannot advance the
    # stream; both iterators must raise rather than loop forever
    # (A-5/M18 parity).
    buf = io.BytesIO(b"\x01\x02\x03")
    with pytest.raises(DecodeError):
        list(EmptyModel.iter_read(buf))


def test_async_io():
    async def _run():
        packet = Packet(version=1, payload=b"Hi")
        writer = AsyncWriter()
        await packet.write_async(writer)
        reader = AsyncReader(writer.getvalue())
        assert await Packet.read_async(reader) == packet

    asyncio.run(_run())


def test_async_iter_read_multiple_records():
    async def _run():
        p1 = Packet(version=1, payload=b"Hello")
        p2 = Packet(version=2, payload=b"World!")
        reader = AsyncReader(p1.encode() + p2.encode())
        got = [p async for p in Packet.iter_read_async(reader)]
        assert got == [p1, p2]

    asyncio.run(_run())


def test_async_iter_read_zero_progress_raises():
    async def _run():
        reader = AsyncReader(b"\x01\x02\x03")
        with pytest.raises(DecodeError):
            [p async for p in EmptyModel.iter_read_async(reader)]

    asyncio.run(_run())
