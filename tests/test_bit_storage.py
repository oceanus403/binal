"""Bit-level modeling (§6): parameterised ``BitModel(storage=...)``.

A ``BitModel`` with storage *is* its storage: the sum of its fields'
bit widths must equal the storage width, or class definition fails
with ``SchemaError``. Multi-byte storage layout: the fields pack into
one integer of the storage width (first field most significant for
``bit_order="msb"``, least significant for ``"lsb"``) and that integer
is serialized with the storage byte order.
"""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    Align,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Const,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    When,
)
from binal.errors import DecodeError, SchemaError, ValidationError
from binal.types import IntegerCodec


class Pack16(BitModel, storage=UInt16, byte_order="little", bit_order="msb"):
    a: Annotated[int, Bits(2)]
    b: Annotated[int, Bits(7)]
    c: Annotated[int, Bits(4)]
    d: Annotated[int, Bits(3)]


# a=2, b=80, c=9, d=7.
# msb-packed integer: 2<<14 | 80<<7 | 9<<3 | 7 = 0xA84F.
# lsb-packed integer: 2 | 80<<2 | 9<<9 | 7<<13 = 0xF342.
VALUES = {"a": 2, "b": 80, "c": 9, "d": 7}


def test_storage_msb_little_endian_exact_bytes():
    assert Pack16(**VALUES).encode() == b"\x4f\xa8"
    assert Pack16.decode(b"\x4f\xa8") == Pack16(**VALUES)


def test_storage_msb_big_endian_exact_bytes():
    class Pack(BitModel, storage=UInt16, byte_order="big", bit_order="msb"):
        a: Annotated[int, Bits(2)]
        b: Annotated[int, Bits(7)]
        c: Annotated[int, Bits(4)]
        d: Annotated[int, Bits(3)]

    assert Pack(**VALUES).encode() == b"\xa8\x4f"
    assert Pack.decode(b"\xa8\x4f") == Pack(**VALUES)


def test_storage_lsb_little_endian_exact_bytes():
    class Pack(BitModel, storage=UInt16, byte_order="little", bit_order="lsb"):
        a: Annotated[int, Bits(2)]
        b: Annotated[int, Bits(7)]
        c: Annotated[int, Bits(4)]
        d: Annotated[int, Bits(3)]

    assert Pack(**VALUES).encode() == b"\x42\xf3"
    assert Pack.decode(b"\x42\xf3") == Pack(**VALUES)


def test_storage_lsb_big_endian_exact_bytes():
    class Pack(BitModel, storage=UInt16, byte_order="big", bit_order="lsb"):
        a: Annotated[int, Bits(2)]
        b: Annotated[int, Bits(7)]
        c: Annotated[int, Bits(4)]
        d: Annotated[int, Bits(3)]

    assert Pack(**VALUES).encode() == b"\xf3\x42"
    assert Pack.decode(b"\xf3\x42") == Pack(**VALUES)


def test_storage_width_mismatch_is_schema_error():
    with pytest.raises(SchemaError):

        class TooWide(BitModel, storage=UInt16):
            a: Annotated[int, Bits(20)]

    with pytest.raises(SchemaError):

        class TooNarrow(BitModel, storage=UInt16):
            a: Annotated[int, Bits(12)]

    with pytest.raises(SchemaError):

        class WrongStorage(BitModel, storage=UInt32):
            a: Annotated[int, Bits(16)]


def test_storage_must_be_whole_bytes():
    with pytest.raises(SchemaError):

        class Odd(BitModel, storage=IntegerCodec(bits=12)):
            a: Annotated[int, Bits(12)]


def test_storage_must_be_an_integer_type():
    with pytest.raises(SchemaError):

        class Bad(BitModel, storage="UInt16"):  # type: ignore[call-arg]
            a: Annotated[int, Bits(16)]


def test_storage_rejects_conditional_fields_and_align():
    with pytest.raises(SchemaError):

        class Cond(BitModel, storage=UInt16):
            flag: Annotated[bool, Bits(1)]
            a: Annotated[int, Bits(7), When("flag", equals=True)]
            b: Annotated[int, Bits(8)]

    with pytest.raises(SchemaError):

        class Aligned(BitModel, storage=UInt16):
            a: Annotated[int, Bits(8), Align(2)]
            b: Annotated[int, Bits(8)]


def test_no_storage_keeps_open_ended_packing():
    # A BitModel without storage keeps today's behaviour: fields pack
    # contiguously and the encoding pads to whole bytes. A 20-bit
    # model encodes to 3 bytes with no error.
    class Wide(BitModel):
        a: Annotated[int, Bits(20)]

    assert Wide(a=1).encode() == b"\x00\x00\x10"
    assert Wide.decode(b"\x00\x00\x10") == Wide(a=1)


def test_storage_uint64():
    class Wide64(BitModel, storage=UInt64, byte_order="little"):
        hi: Annotated[int, Bits(32)]
        lo: Annotated[int, Bits(32)]

    assert Wide64(hi=0x01020304, lo=0x05060708).encode() == bytes.fromhex(
        "0807060504030201"
    )
    assert Wide64.decode(bytes.fromhex("0807060504030201")) == Wide64(
        hi=0x01020304, lo=0x05060708
    )
    assert Wide64.fixed_size() == 8


def test_storage_fixed_size_and_layout():
    assert Pack16.fixed_size() == 2
    lay = Pack16(**VALUES).layout()
    assert lay.total_bytes == 2
    assert lay.total_bits == 16
    assert lay.fields[0].bit_offset == 0 and lay.fields[0].bit_size == 2
    assert lay.fields[1].bit_offset == 2 and lay.fields[1].bit_size == 7
    assert lay.fields[2].bit_offset == 9 and lay.fields[2].bit_size == 4
    assert lay.fields[3].bit_offset == 13 and lay.fields[3].bit_size == 3


def test_bit_array_with_explicit_padding_bit():
    # 3 x Bits(5) = 15 bits + 1 explicitly named padding bit = 16.
    # The padding bit is a Const(0) field: zero on encode, verified
    # zero on decode. 15 bits without the padding field is a
    # SchemaError (widths must be equal).
    class Padded16(BitModel, storage=UInt16):
        vals: Annotated[list[Annotated[int, Bits(5)]], Array(count=3)]
        pad: Annotated[int, Bits(1), Const(0)] = field(init=False)

    m = Padded16(vals=[1, 2, 3])
    # 00001 00010 00011 0 = 0x08 0x86.
    assert m.encode() == bytes.fromhex("0886")
    assert Padded16.decode(bytes.fromhex("0886")) == m
    assert Padded16.decode(bytes.fromhex("0886")).vals == [1, 2, 3]
    # A non-zero padding bit fails decode (the Const check).
    with pytest.raises(DecodeError):
        Padded16.decode(bytes.fromhex("0887"))

    with pytest.raises(SchemaError):

        class Unpadded(BitModel, storage=UInt16):
            vals: Annotated[list[Annotated[int, Bits(5)]], Array(count=3)]


def test_storage_bit_array_crosses_byte_boundaries():
    # 3 x Bits(5) packs contiguously across the byte boundary, with
    # no per-element alignment: 00001 00010 00011 0 = 0x08 0x40.
    class Padded16(BitModel, storage=UInt16):
        vals: Annotated[list[Annotated[int, Bits(5)]], Array(count=3)]
        pad: Annotated[int, Bits(1), Const(0)] = field(init=False)

    assert Padded16(vals=[1, 2, 3]).encode() == bytes.fromhex("0886")
    assert Padded16(vals=[31, 31, 31]).encode() == bytes.fromhex("fffe")


def test_storage_nested_same_order_identity():
    # A storage BitModel nested in a parent with the same orders
    # encodes identically standalone and nested.
    class Outer(BinaryModel, byte_order="little"):
        tag: UInt8
        step: Pack16
        tail: UInt8

    step = Pack16(**VALUES)
    outer = Outer(tag=0xAA, step=step, tail=0xBB)
    assert outer.encode() == b"\xaa\x4f\xa8\xbb"
    assert Outer.decode(b"\xaa\x4f\xa8\xbb") == outer
    assert Outer.decode(outer.encode()).step == step


def test_storage_bool_fields():
    class Flags16(BitModel, storage=UInt16):
        a: Annotated[bool, Bits(1)]
        b: Annotated[bool, Bits(1)]
        rest: Annotated[int, Bits(14)]

    assert Flags16(a=True, b=False, rest=0).encode() == b"\x80\x00"
    assert Flags16.decode(b"\x80\x00") == Flags16(a=True, b=False, rest=0)


def test_storage_out_of_range_rejected():
    with pytest.raises(ValidationError):
        Pack16(a=4, b=0, c=0, d=0).encode()
    with pytest.raises(ValidationError):
        Pack16(a=0, b=128, c=0, d=0).encode()


def test_storage_byte_order_from_codec():
    # An explicit storage byte order (on the storage codec) wins for
    # that storage, even when the model default differs.
    storage = Annotated[int, IntegerCodec(bits=16, byte_order="little")]

    class Pack(BitModel, storage=storage, byte_order="big"):
        a: Annotated[int, Bits(8)]
        b: Annotated[int, Bits(8)]

    assert Pack(a=0x12, b=0x34).encode() == b"\x34\x12"
    assert Pack.decode(b"\x34\x12") == Pack(a=0x12, b=0x34)
