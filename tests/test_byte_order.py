"""Unified field-level byte order (P2)."""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC32,
    Array,
    BinaryModel,
    ByteOrder,
    ByteOrderMark,
    Checksum,
    Float32,
    Ref,
    Sized,
    UInt16,
    UInt32,
)
from binal.errors import DecodeError, SchemaError, ValidationError


class Big(BinaryModel, byte_order="big"):
    a: UInt16
    b: Annotated[UInt32, ByteOrder("little")]
    c: Annotated[Float32, ByteOrder("little")]


def test_field_byte_order_overrides_model():
    m = Big(a=0x1234, b=0x12345678, c=1.5)
    enc = m.encode()
    assert enc == bytes.fromhex("1234785634120000c03f")
    assert Big.decode(enc) == m


class Inner(BinaryModel, byte_order="big"):
    x: UInt16


class Outer(BinaryModel, byte_order="little"):
    y: UInt16
    inner: Annotated[Inner, ByteOrder("little")]


def test_byte_order_overrides_nested_model():
    o = Outer(y=0x0102, inner=Inner(x=0x0304))
    enc = o.encode()
    assert enc == bytes.fromhex("02010403")
    assert Outer.decode(enc) == o


def test_byte_order_on_list_elements():
    class L(BinaryModel):
        vals: Annotated[list[Annotated[UInt32, ByteOrder("little")]], Array(2)]

    m = L(vals=[0x11223344, 0xAABBCCDD])
    enc = m.encode()
    assert enc == bytes.fromhex("44332211DDCCBBAA")
    assert L.decode(enc) == m


def test_byte_order_rejected_on_bytes():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[bytes, ByteOrder("little")]


def test_byte_order_rejected_on_varint():
    from binal import ULEB128

    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[ULEB128, ByteOrder("little")]


def test_byte_order_value_must_be_big_or_little():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[UInt16, ByteOrder("middle")]


def test_per_field_byte_order_marker_is_canonical():
    """The ``ByteOrder`` marker is the only public per-field spelling.

    (0.4.0: the ``Integer(byte_order=...)`` spelling lost its
    top-level export with the codec classes; the representation
    objects remain in ``binal.types`` for the compiler, but users
    spell a per-field override with ``ByteOrder``.)
    """

    class M(BinaryModel, byte_order="big"):
        x: Annotated[UInt16, ByteOrder("little")]

    m = M(x=0x1234)
    assert m.encode() == b"\x34\x12"
    assert M.decode(b"\x34\x12") == m


class MarkedNode(BinaryModel):
    value: UInt16
    next: Annotated["MarkedNode | None", Ref(UInt32, null=0)] = None


class Marked(BinaryModel):
    order: Annotated[bytes, Sized(2), ByteOrderMark({b"II": "little", b"MM": "big"})]
    magic: UInt16
    pinned: Annotated[UInt16, ByteOrder("big")]
    node: MarkedNode
    crc: Annotated[UInt32, Checksum(CRC32, ("magic",))] = field(init=False)


@pytest.mark.parametrize(
    ("order", "encoded", "crc"),
    [
        (b"II", "4949 2a00 0102 0300 10000000 d7deb22e 0400 00000000", 0x2EB2DED7),
        (b"MM", "4d4d 002a 0102 0003 00000010 9a62db29 0004 00000000", 0x9A62DB29),
    ],
)
def test_byte_order_mark_sets_the_order_of_later_fields(order, encoded, crc):
    """Nested models and referenced objects follow the mark; a field's
    own ByteOrder still wins, and a derived checksum reads its value in
    the marked order."""
    m = Marked(order=order, magic=42, pinned=0x0102, node=MarkedNode(3, MarkedNode(4)))
    data = m.encode()
    assert data == bytes.fromhex(encoded)
    assert Marked.decode(data) == m
    assert m.crc == crc


def test_byte_order_mark_rejects_a_value_it_does_not_name():
    with pytest.raises(ValidationError):
        Marked(order=b"XX", magic=42, pinned=0, node=MarkedNode(0))
    with pytest.raises(DecodeError, match="check"):
        Marked.decode(b"XX" + bytes(14))


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[UInt16, ByteOrderMark({b"II": "little"})],  # key is not a value
        Annotated[float, Float32, ByteOrderMark({1.0: "little"})],  # not a value type
    ],
)
def test_byte_order_mark_keys_must_be_values_of_the_field(annotation):
    with pytest.raises(SchemaError, match="ByteOrderMark"):
        type("Bad", (BinaryModel,), {"__annotations__": {"x": annotation}})
