"""Bit-level modeling (§6): nested-order precedence.

Precedence: a field-level ``ByteOrder`` marker on the field that
holds the nested model wins; else the nested model's own class-level
``byte_order``/``bit_order`` win; else the parent's. Rationale:
standalone and nested encodings are identical under equivalent
configuration. This is a breaking change from the old behaviour
(parent wins, nested ignored).
"""

from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    BitModel,
    Bits,
    ByteOrder,
    TaggedUnion,
    UInt8,
    UInt16,
)
from binal.errors import SchemaError


class InnerBits(BitModel, bit_order="lsb"):
    a: Annotated[int, Bits(4)]
    b: Annotated[int, Bits(4)]


class OuterBits(BitModel, bit_order="msb"):
    hdr: InnerBits
    v: UInt8


def test_nested_bit_model_standalone_vs_nested_identity():
    # The audit's repro: nested InnerBits used to encode b"\xab"
    # inside a parent vs b"\xba" standalone, because the parent's
    # bit order was applied to the nested model.
    inner = InnerBits(a=0xA, b=0xB)
    assert inner.encode() == b"\xba"
    outer = OuterBits(hdr=inner, v=1)
    assert outer.encode() == b"\xba\x01"
    assert outer.encode()[:1] == inner.encode()
    assert OuterBits.decode(b"\xba\x01") == outer
    assert OuterBits.decode(outer.encode()).hdr == inner


def test_same_order_nesting_packs_contiguously():
    # Same bit order: no flush, the nested model ends at its bit
    # position and the parent continues packing.
    class Inner(BitModel):
        a: Annotated[int, Bits(4)]

    class Outer(BitModel):
        h: Inner
        b: Annotated[int, Bits(4)]

    assert Outer(h=Inner(a=0xA), b=0xB).encode() == b"\xab"
    assert Outer.decode(b"\xab") == Outer(h=Inner(a=0xA), b=0xB)


def test_different_bit_order_aligns_on_entry_and_exit():
    # x is 4 bits msb, then the lsb nested model, then y is 4 bits
    # msb: the order change aligns to a byte boundary on entry and
    # on exit, so each part gets its own byte. (The lsb byte holds
    # the value in its low bits: 0x02, not 0x20.)
    class Inner(BitModel, bit_order="lsb"):
        a: Annotated[int, Bits(4)]

    class Outer(BitModel, bit_order="msb"):
        x: Annotated[int, Bits(4)]
        inner: Inner
        y: Annotated[int, Bits(4)]

    m = Outer(x=0x1, inner=Inner(a=0x2), y=0x3)
    assert m.encode() == b"\x10\x02\x30"
    assert Outer.decode(b"\x10\x02\x30") == m


class InnerLE(BitModel, storage=UInt16, byte_order="little"):
    a: Annotated[int, Bits(8)]
    b: Annotated[int, Bits(8)]


class InnerBE(BitModel, storage=UInt16, byte_order="big"):
    a: Annotated[int, Bits(8)]
    b: Annotated[int, Bits(8)]


def test_mixed_endian_nested_storage_big_parent_little_nested():
    class Outer(BinaryModel, byte_order="big"):
        tag: UInt16
        inner: InnerLE
        tail: UInt16

    inner = InnerLE(a=0x12, b=0x34)
    assert inner.encode() == b"\x34\x12"
    outer = Outer(tag=0xAABB, inner=inner, tail=0xCCDD)
    assert outer.encode() == b"\xaa\xbb\x34\x12\xcc\xdd"
    assert Outer.decode(b"\xaa\xbb\x34\x12\xcc\xdd") == outer
    assert Outer.decode(outer.encode()).inner == inner


def test_mixed_endian_nested_storage_little_parent_big_nested():
    class Outer(BinaryModel, byte_order="little"):
        tag: UInt16
        inner: InnerBE
        tail: UInt16

    inner = InnerBE(a=0x12, b=0x34)
    assert inner.encode() == b"\x12\x34"
    outer = Outer(tag=0xAABB, inner=inner, tail=0xCCDD)
    assert outer.encode() == b"\xbb\xaa\x12\x34\xdd\xcc"
    assert Outer.decode(b"\xbb\xaa\x12\x34\xdd\xcc") == outer
    assert Outer.decode(outer.encode()).inner == inner


def test_field_level_byte_order_wins_over_nested_class_order():
    class Outer(BinaryModel, byte_order="big"):
        inner: Annotated[InnerBE, ByteOrder("little")]

    inner = InnerBE(a=0x12, b=0x34)
    assert inner.encode() == b"\x12\x34"
    outer = Outer(inner=inner)
    assert outer.encode() == b"\x34\x12"
    assert Outer.decode(b"\x34\x12") == outer

    class OuterPlain(BinaryModel, byte_order="big"):
        inner: InnerBE

    # Without the marker the nested model's own order wins.
    assert OuterPlain(inner=inner).encode() == b"\x12\x34"


def test_nested_byte_order_wins_over_parent_byte_order():
    # A plain nested model (no storage): its own byte order applies
    # to its multi-byte integer fields, not the parent's.
    class Inner(BinaryModel, byte_order="little"):
        x: UInt16

    class Outer(BinaryModel, byte_order="big"):
        tag: UInt16
        inner: Inner

    assert Inner(x=0x1234).encode() == b"\x34\x12"
    assert Outer(tag=0xAABB, inner=Inner(x=0x1234)).encode() == b"\xaa\xbb\x34\x12"
    assert Outer.decode(b"\xaa\xbb\x34\x12") == Outer(tag=0xAABB, inner=Inner(x=0x1234))


def test_union_variant_uses_its_own_orders():
    class VBig(BinaryModel, byte_order="big"):
        x: UInt16

    class VLittle(BinaryModel, byte_order="little"):
        x: UInt16

    class Msg(BinaryModel, byte_order="big"):
        kind: UInt8
        body: Annotated[
            VBig | VLittle,
            TaggedUnion(discriminator="kind", variants={1: VBig, 2: VLittle}),
        ]

    big = Msg(kind=1, body=VBig(x=0x1234))
    assert big.encode() == b"\x01\x12\x34"
    assert Msg.decode(b"\x01\x12\x34") == big
    little = Msg(kind=2, body=VLittle(x=0x1234))
    assert little.encode() == b"\x02\x34\x12"
    assert Msg.decode(b"\x02\x34\x12") == little


def test_byte_order_marker_rejected_on_union_field():
    class VBig(BinaryModel, byte_order="big"):
        x: UInt16

    with pytest.raises(SchemaError):

        class Msg(BinaryModel, byte_order="big"):
            kind: UInt8
            body: Annotated[
                VBig,
                TaggedUnion(discriminator="kind", variants={1: VBig}),
                ByteOrder("little"),
            ]
