"""Bit-level modeling (§6): bit-accurate layout introspection (D5, D6).

``schema()`` (static) and ``layout()`` (from a real encoding pass)
must agree: ``bit_offset``/``bit_size`` per field, the *logical*
bit count (not the flushed count), and ``fixed_size()`` must equal
``len(encode())`` wherever the size is static.
"""

from typing import Annotated

from binal import (
    Align,
    BinaryModel,
    BitModel,
    Bits,
    Integer,
    UInt8,
    UInt16,
)


def _assert_schema_layout_agree(cls, instance):
    """schema() offsets/sizes must match layout() for this instance."""
    schema = cls.schema()
    lay = instance.layout()
    assert schema.fixed_size == len(instance.encode()) == lay.total_bytes
    assert lay.total_bits <= lay.total_bits_padded == lay.total_bytes * 8
    for info, field in zip(schema.fields, lay.fields):
        assert info.name == field.name
        assert info.offset == field.byte_offset, info.name
        assert info.bit_offset == field.bit_offset, info.name
        assert info.bit_size == field.bit_size, info.name


class NineBits(BitModel):
    a: Annotated[int, Bits(2)]
    b: Annotated[int, Bits(7)]


def test_d5_total_bits_is_logical_not_flushed():
    # D5: layout() reported total_bits as the flushed count (16 for
    # a 9-bit model). It must be the logical bit count, with the
    # padded count separate.
    m = NineBits(a=1, b=2)
    lay = m.layout()
    assert lay.total_bits == 9
    assert lay.total_bits_padded == 16
    assert lay.total_bytes == 2
    assert len(m.encode()) == 2
    assert NineBits.schema().fixed_size == 2
    assert NineBits.schema().fields[0].bit_offset == 0
    assert NineBits.schema().fields[0].bit_size == 2
    assert NineBits.schema().fields[1].bit_offset == 2
    assert NineBits.schema().fields[1].bit_size == 7


def test_d6_bits_align_byte_field():
    # D6 targeted case (a): a bit field, an Align, then byte fields.
    # schema() and layout() must report the same offsets, and the
    # fixed size must equal the encoded length.
    class M(BitModel):
        a: Annotated[int, Bits(4)]
        b: Annotated[UInt8, Align(2)]
        c: UInt8

    m = M(a=5, b=9, c=3)
    assert m.encode() == bytes.fromhex("50000903")
    _assert_schema_layout_agree(M, m)
    schema = M.schema()
    assert schema.fields[0].offset == 0 and schema.fields[0].bit_offset == 0
    assert schema.fields[1].offset == 2 and schema.fields[1].bit_offset == 16
    assert schema.fields[2].offset == 3 and schema.fields[2].bit_offset == 24


def test_d6_nested_bit_model():
    # D6 targeted case (b): a nested no-storage bit model. The old
    # schema() treated it as byte-aligned (offset 1, fixed size 3);
    # layout() said offset 0, size 2. They must agree now.
    class Inner(BitModel):
        a: Annotated[int, Bits(4)]
        b: Annotated[int, Bits(4)]

    class Outer(BitModel):
        inner: Inner
        c: UInt8

    m = Outer(inner=Inner(a=0xA, b=0xB), c=3)
    assert m.encode() == bytes.fromhex("ab03")
    _assert_schema_layout_agree(Outer, m)
    schema = Outer.schema()
    assert schema.fields[0].offset == 0 and schema.fields[0].bit_offset == 0
    assert schema.fields[0].bit_size == 8
    assert schema.fields[1].offset == 1 and schema.fields[1].bit_offset == 8


def test_d6_non_byte_multiple_int_after_bits():
    # D6 targeted case (c): an Integer(12) after a Bits(4) packs
    # contiguously (no byte alignment between them).
    class M(BitModel):
        a: Annotated[int, Bits(4)]
        b: Annotated[int, Integer(12)]
        c: UInt8

    m = M(a=5, b=0xABC, c=3)
    assert m.encode() == bytes.fromhex("5abc03")
    _assert_schema_layout_agree(M, m)
    schema = M.schema()
    assert schema.fields[0].bit_offset == 0 and schema.fields[0].bit_size == 4
    assert schema.fields[1].bit_offset == 4 and schema.fields[1].bit_size == 12
    assert schema.fields[2].bit_offset == 16 and schema.fields[2].bit_size == 8


def test_schema_bit_offsets_for_storage_model():
    class Pack(BitModel, storage=UInt16):
        a: Annotated[int, Bits(2)]
        b: Annotated[int, Bits(7)]
        c: Annotated[int, Bits(4)]
        d: Annotated[int, Bits(3)]

    m = Pack(a=2, b=80, c=9, d=7)
    _assert_schema_layout_agree(Pack, m)
    schema = Pack.schema()
    assert [f.bit_offset for f in schema.fields] == [0, 2, 9, 13]
    assert [f.bit_size for f in schema.fields] == [2, 7, 4, 3]


def test_layout_bit_span_includes_trailing_alignment():
    # A nested model with a different bit order aligns on entry and
    # exit; its bit span is its wire footprint -- content plus the
    # trailing alignment it performs -- while the entry alignment
    # belongs to the gap before it. So the inner field spans bits
    # 8..16 (4 content bits + 4 exit-padding bits), and the total
    # is still the logical 20 bits.
    class Inner(BitModel, bit_order="lsb"):
        a: Annotated[int, Bits(4)]

    class Outer(BitModel, bit_order="msb"):
        x: Annotated[int, Bits(4)]
        inner: Inner
        y: Annotated[int, Bits(4)]

    m = Outer(x=0x1, inner=Inner(a=0x2), y=0x3)
    assert m.encode() == bytes.fromhex("100230")
    lay = m.layout()
    assert lay.total_bits == 20
    assert lay.total_bits_padded == 24
    assert lay.total_bytes == 3
    assert lay.fields[0].bit_offset == 0 and lay.fields[0].bit_size == 4
    assert lay.fields[1].bit_offset == 8 and lay.fields[1].bit_size == 8
    assert lay.fields[2].bit_offset == 16 and lay.fields[2].bit_size == 4
    _assert_schema_layout_agree(Outer, m)


def test_fixed_size_agrees_with_encoded_length():
    # A table of shapes: wherever the size is static, fixed_size()
    # must equal len(encode()).
    class A(BitModel):
        a: Annotated[int, Bits(3)]
        b: Annotated[int, Bits(5)]
        c: UInt8

    class B(BitModel):
        a: Annotated[int, Bits(1)]
        b: Annotated[int, Integer(15)]
        c: Annotated[int, Bits(8)]

    class C(BinaryModel):
        a: UInt8
        b: Annotated[int, Bits(4)]
        c: UInt16

    for cls, inst in [
        (A, A(a=1, b=2, c=3)),
        (B, B(a=1, b=100, c=7)),
        (C, C(a=1, b=5, c=0x1234)),
    ]:
        assert cls.fixed_size() == len(inst.encode())
        _assert_schema_layout_agree(cls, inst)


def test_list_of_different_order_models_advances_per_element():
    # Each element of a fixed-count list of no-storage bit models
    # with a different bit order aligns on entry and exit, so each
    # element consumes a whole number of bytes.
    class Elem(BitModel, bit_order="lsb"):
        a: Annotated[int, Bits(12)]

    class M(BitModel):
        from binal import Array

        elems: Annotated[list[Elem], Array(count=2)]
        tail: UInt8

    m = M(elems=[Elem(a=0xABC), Elem(a=0x123)], tail=0xFF)
    assert M.fixed_size() == 5
    assert len(m.encode()) == 5
    _assert_schema_layout_agree(M, m)
