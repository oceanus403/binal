"""Bit-level modeling (§6): enum and flag bit fields (D1).

An enum is a *value* type, ``Bits``/``IntegerCodec`` is the
*representation*: ``Annotated[TraceOp, Bits(2)]`` compiles to a
2-bit field carrying the enum -- never silently widened to an 8-bit
``UInt8`` field -- converting via the enum on decode and via
``int(value.value)`` on encode, with the ``EnumField`` ``on_unknown``
semantics.
"""

import enum
from typing import Annotated

import pytest

from binal import (
    Array,
    BitModel,
    Bits,
    EnumField,
    UInt8,
    UInt16,
    UInt64,
)
from binal.errors import DecodeError, SchemaError, ValidationError


class F(enum.IntEnum):
    A = 0
    B = 1
    C = 2
    D = 3


class BM(BitModel):
    f: Annotated[F, Bits(4)]


def test_d1_enum_bit_field_uses_bit_width():
    # The audit's D1 repro: Bits(4) used to be ignored (an 8-bit
    # UInt8 field), so encode wrote a whole byte and decode of
    # b"\x10" yielded F(16).
    assert BM(f=F.B).encode() == b"\x10"
    assert BM.decode(b"\x10") == BM(f=F.B)
    assert BM.decode(b"\x10").f is F.B
    assert BM(f=F.C).encode() == b"\x20"
    assert BM.decode(b"\x20").f is F.C


class TraceOp(enum.IntEnum):
    SET = 0
    ELIMINATE = 1
    GUESS = 2
    BACKTRACK = 3


class RecordFlags(enum.IntFlag):
    HAS_SOLUTION = 1
    HAS_TRACE = 2


class TraceStep(BitModel, storage=UInt16, byte_order="little"):
    op: Annotated[TraceOp, Bits(2)]
    cell: Annotated[int, Bits(7)]
    digit: Annotated[int, Bits(4)]
    tech: Annotated[int, Bits(3)]


class IndexEntry(BitModel, storage=UInt64, byte_order="little"):
    offset: Annotated[int, Bits(48)]
    flags: Annotated[RecordFlags, Bits(16)]


# op=GUESS(2), cell=80, digit=9, tech=7.
# msb-packed: 2<<14 | 80<<7 | 9<<3 | 7 = 0xA84F.
# lsb-packed: 2 | 80<<2 | 9<<9 | 7<<13 = 0xF342.
TRACE_VALUES = {"op": TraceOp.GUESS, "cell": 80, "digit": 9, "tech": 7}


def test_tracestep_exact_bytes_little_msb():
    assert TraceStep(**TRACE_VALUES).encode() == b"\x4f\xa8"
    assert TraceStep.decode(b"\x4f\xa8") == TraceStep(**TRACE_VALUES)


def test_tracestep_exact_bytes_big_msb():
    class Step(BitModel, storage=UInt16, byte_order="big"):
        op: Annotated[TraceOp, Bits(2)]
        cell: Annotated[int, Bits(7)]
        digit: Annotated[int, Bits(4)]
        tech: Annotated[int, Bits(3)]

    assert Step(**TRACE_VALUES).encode() == b"\xa8\x4f"
    assert Step.decode(b"\xa8\x4f") == Step(**TRACE_VALUES)


def test_tracestep_exact_bytes_little_lsb():
    class Step(BitModel, storage=UInt16, byte_order="little", bit_order="lsb"):
        op: Annotated[TraceOp, Bits(2)]
        cell: Annotated[int, Bits(7)]
        digit: Annotated[int, Bits(4)]
        tech: Annotated[int, Bits(3)]

    assert Step(**TRACE_VALUES).encode() == b"\x42\xf3"
    assert Step.decode(b"\x42\xf3") == Step(**TRACE_VALUES)


def test_tracestep_exact_bytes_big_lsb():
    class Step(BitModel, storage=UInt16, byte_order="big", bit_order="lsb"):
        op: Annotated[TraceOp, Bits(2)]
        cell: Annotated[int, Bits(7)]
        digit: Annotated[int, Bits(4)]
        tech: Annotated[int, Bits(3)]

    assert Step(**TRACE_VALUES).encode() == b"\xf3\x42"
    assert Step.decode(b"\xf3\x42") == Step(**TRACE_VALUES)


def test_index_entry_exact_bytes():
    # offset 0x123456789ABC, flags HAS_SOLUTION|HAS_TRACE (3):
    # packed value 0x123456789ABC0003, little-endian storage.
    entry = IndexEntry(
        offset=0x123456789ABC,
        flags=RecordFlags.HAS_SOLUTION | RecordFlags.HAS_TRACE,
    )
    assert entry.encode() == bytes.fromhex("0300bc9a78563412")
    assert IndexEntry.decode(bytes.fromhex("0300bc9a78563412")) == entry
    assert IndexEntry.decode(entry.encode()).flags is (
        RecordFlags.HAS_SOLUTION | RecordFlags.HAS_TRACE
    )


def test_intflag_combined_flags_round_trip():
    combined = RecordFlags.HAS_SOLUTION | RecordFlags.HAS_TRACE
    assert IndexEntry(offset=0, flags=combined).encode() == bytes.fromhex(
        "0300000000000000"
    )
    assert IndexEntry.decode(bytes.fromhex("0300000000000000")).flags == combined
    # A single flag: HAS_TRACE alone is 2, in the low 16 bits.
    assert IndexEntry(offset=0, flags=RecordFlags.HAS_TRACE).encode() == bytes.fromhex(
        "0200000000000000"
    )


def test_enum_bit_field_out_of_range_raises():
    class TwoVal(enum.IntEnum):
        X = 0
        Y = 1

    class M(BitModel):
        op: Annotated[TwoVal, Bits(2)]

    # 2 is in range for 2 bits but not a member of TwoVal.
    with pytest.raises(DecodeError):
        M.decode(b"\x80")
    # A raw int in range is accepted (it is what on_unknown="keep"
    # produces), and round-trips.
    assert M(op=2).encode() == b"\x80"  # type: ignore[arg-type]
    # A raw int outside the bit range is rejected.
    with pytest.raises(ValidationError):
        M(op=4).encode()  # type: ignore[arg-type]

    class BigVal(enum.IntEnum):
        BIG = 5

    class M2(BitModel):
        op: Annotated[BigVal, Bits(2)]

    # A member value that does not fit the width is rejected at
    # encode time.
    with pytest.raises(ValidationError):
        M2(op=BigVal.BIG).encode()


def test_enum_bit_field_on_unknown_keep():
    class TwoVal(enum.IntEnum):
        X = 0
        Y = 1

    class M(BitModel):
        op: Annotated[TwoVal, Bits(2, on_unknown="keep")]

    decoded = M.decode(b"\x80")
    assert decoded.op == 2
    assert type(decoded.op) is int
    # A kept raw int round-trips through encode.
    assert M(op=decoded.op).encode() == b"\x80"


def test_enum_bit_array():
    class Ops(BitModel):
        ops: Annotated[list[Annotated[TraceOp, Bits(2)]], Array(count=4)]

    m = Ops(ops=[TraceOp.SET, TraceOp.GUESS, TraceOp.BACKTRACK, TraceOp.ELIMINATE])
    # 00 10 11 01 = 0x2D.
    assert m.encode() == b"\x2d"
    assert Ops.decode(b"\x2d") == m
    assert Ops.decode(b"\x2d").ops == [
        TraceOp.SET,
        TraceOp.GUESS,
        TraceOp.BACKTRACK,
        TraceOp.ELIMINATE,
    ]


def test_bits_and_enum_field_conflict():
    with pytest.raises(SchemaError):

        class Bad(BitModel):
            f: Annotated[F, Bits(4), EnumField(UInt8)]


def test_bits_on_unknown_requires_enum():
    with pytest.raises(SchemaError):

        class Bad(BitModel):
            f: Annotated[int, Bits(4, on_unknown="keep")]

    with pytest.raises(ValueError):
        Bits(4, on_unknown="drop")


def test_enum_underlying_from_integer_codec():
    # An IntegerCodec on an enum field is now its underlying type
    # (previously it was ignored and UInt8 was used silently).
    class Color(enum.IntEnum):
        RED = 1
        BLUE = 300

    class M(BitModel):
        c: Annotated[Color, UInt16]

    assert M(c=Color.BLUE).encode() == b"\x01\x2c"
    assert M.decode(b"\x01\x2c") == M(c=Color.BLUE)
    # UInt8 would have truncated 300 to 44.
    assert M(c=Color.BLUE).encode() != b"\x2c"


def test_enum_field_still_defaults_to_uint8():
    class Color(enum.IntEnum):
        RED = 1

    class M(BitModel):
        c: Annotated[Color, EnumField(UInt8)]

    assert M(c=Color.RED).encode() == b"\x01"
    assert M.decode(b"\x01") == M(c=Color.RED)
