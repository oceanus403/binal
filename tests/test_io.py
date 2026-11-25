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


def test_async_io():
    async def _run():
        packet = Packet(version=1, payload=b"Hi")
        writer = AsyncWriter()
        await packet.write_async(writer)
        reader = AsyncReader(writer.getvalue())
        assert await Packet.read_async(reader) == packet

    asyncio.run(_run())
