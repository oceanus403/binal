from dataclasses import field
from typing import Annotated

from binal import BinaryModel, Bool8, LengthOf, Sized, UInt16, UInt32, When


def test_conditional_present():
    class Packet(BinaryModel, byte_order="big"):
        has_timestamp: Bool8
        timestamp: Annotated[UInt32 | None, When("has_timestamp", equals=True)] = None

    assert Packet(has_timestamp=True, timestamp=123).encode() == b"\x01\x00\x00\x00\x7b"
    assert Packet.decode(b"\x01\x00\x00\x00\x7b").timestamp == 123


def test_conditional_absent():
    class Packet(BinaryModel, byte_order="big"):
        has_timestamp: Bool8
        timestamp: Annotated[UInt32 | None, When("has_timestamp", equals=True)] = None

    assert Packet(has_timestamp=False).encode() == b"\x00"
    assert Packet.decode(b"\x00").timestamp is None


def test_dependent_length():
    class Packet(BinaryModel, byte_order="big"):
        length: Annotated[UInt16, LengthOf("payload")] = field(init=False)
        payload: Annotated[bytes, Sized("length")]

    packet = Packet(payload=b"Hello")
    assert packet.length == 5
    assert packet.encode() == b"\x00\x05Hello"
    assert Packet.decode(b"\x00\x05Hello") == packet
