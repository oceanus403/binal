from typing import Annotated

from binal import BinaryModel, Float32, Prefixed, UInt8, UInt16, UInt32


def test_schema_introspection():
    class Packet(BinaryModel, byte_order="big"):
        version: UInt8
        payload: Annotated[bytes, Prefixed(UInt16)]

    schema = Packet.schema()
    assert schema.model_name == "Packet"
    assert schema.field("version").offset == 0
    assert schema.field("version").size == 1
    # A prefixed field starts at a known offset (1) even though its size
    # is dynamic.
    assert schema.field("payload").offset == 1
    assert schema.field("payload").size is None
    assert schema.fixed_size is None


def test_schema_fixed_size():
    class Point(BinaryModel, byte_order="big"):
        id: UInt32
        x: Float32
        y: Float32

    schema = Point.schema()
    assert schema.fixed_size == 12
    assert schema.field("id").offset == 0
    assert schema.field("x").offset == 4
    assert schema.field("y").offset == 8
