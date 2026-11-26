"""Unified field-level byte order (P2)."""

from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    ByteOrder,
    Float32,
    UInt16,
    UInt32,
)
from binal.errors import SchemaError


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

    (0.4.0: the ``IntegerCodec(byte_order=...)`` spelling lost its
    top-level export with the codec classes; the representation
    objects remain in ``binal.types`` for the compiler, but users
    spell a per-field override with ``ByteOrder``.)
    """

    class M(BinaryModel, byte_order="big"):
        x: Annotated[UInt16, ByteOrder("little")]

    m = M(x=0x1234)
    assert m.encode() == b"\x34\x12"
    assert M.decode(b"\x34\x12") == m
