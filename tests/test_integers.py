from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Integer,
    UInt8,
    UInt16,
    UInt24,
    UInt32,
    UInt64,
)
from binal.errors import ValidationError


@pytest.mark.parametrize(
    ("typ", "value", "expected"),
    [
        (UInt8, 0, b"\x00"),
        (UInt8, 255, b"\xff"),
        (Int8, -1, b"\xff"),
        (Int8, -128, b"\x80"),
        (UInt16, 0x1234, b"\x12\x34"),
        (Int16, -2, b"\xff\xfe"),
        (UInt32, 1, b"\x00\x00\x00\x01"),
        (Int32, -1, b"\xff\xff\xff\xff"),
        (UInt64, 1, b"\x00\x00\x00\x00\x00\x00\x00\x01"),
    ],
)
def test_integer_big_endian(typ, value, expected):
    class M(BinaryModel, byte_order="big"):
        v: typ  # type: ignore[valid-type]

    assert M(v=value).encode() == expected
    assert M.decode(expected).v == value


def test_integer_little_endian():
    class M(BinaryModel, byte_order="little"):
        v: UInt16

    assert M(v=0x1234).encode() == b"\x34\x12"
    assert M.decode(b"\x34\x12").v == 0x1234


def test_custom_width_24bit():
    class M(BinaryModel, byte_order="big"):
        v: UInt24

    assert M(v=0x123456).encode() == b"\x12\x34\x56"
    assert M.decode(b"\x12\x34\x56").v == 0x123456


def test_custom_integer_type():
    class M(BinaryModel, byte_order="big"):
        v: Annotated[int, Integer(24, signed=False)]

    assert M(v=1).encode() == b"\x00\x00\x01"


def test_integer_out_of_range():
    class M(BinaryModel, byte_order="big"):
        v: UInt8

    with pytest.raises(ValidationError):
        M(v=256)
    with pytest.raises(ValidationError):
        M(v=-1)


def test_float_round_trip():
    class M(BinaryModel, byte_order="big"):
        a: Float32
        b: Float64

    m = M(a=1.5, b=2.5)
    assert M.decode(m.encode()) == m


def test_little_endian_float():
    class M(BinaryModel, byte_order="little"):
        a: Float32

    assert M.decode(M(a=1.0).encode()).a == 1.0
