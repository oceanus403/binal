from typing import Annotated

from binal import (
    BinaryModel,
    Float32,
    Prefixed,
    UInt8,
    UInt16,
    UInt32,
)


def test_packet_example():
    class Packet(BinaryModel, byte_order="big"):
        version: UInt8
        payload: Annotated[bytes, Prefixed(UInt16)]

    packet = Packet(version=1, payload=b"Hello")
    assert packet.encode() == b"\x01\x00\x05Hello"
    assert Packet.decode(packet.encode()) == packet


def test_point_fixed_size():
    class Point(BinaryModel, byte_order="big"):
        id: UInt32
        x: Float32
        y: Float32
        z: Float32

    point = Point(id=1, x=1.0, y=2.0, z=3.0)
    assert Point.fixed_size() == 16
    assert point.encoded_size() == 16
    assert Point.decode(point.encode()) == point


def test_nested_models():
    class Header(BinaryModel, byte_order="big"):
        version: UInt16
        timestamp: UInt32

    class Vector3(BinaryModel, byte_order="big"):
        x: Float32
        y: Float32
        z: Float32

    class Message(BinaryModel, byte_order="big"):
        header: Header
        position: Vector3
        velocity: Vector3

    msg = Message(
        header=Header(version=1, timestamp=123),
        position=Vector3(x=1.0, y=2.0, z=3.0),
        velocity=Vector3(x=0.0, y=0.0, z=0.0),
    )
    assert Message.decode(msg.encode()) == msg
    assert Message.fixed_size() == 30


def test_model_equality_and_repr():
    class Packet(BinaryModel, byte_order="big"):
        version: UInt8

    assert Packet(version=1) == Packet(version=1)
    assert Packet(version=1) != Packet(version=2)
    assert repr(Packet(version=1)) == "Packet(version=1)"
