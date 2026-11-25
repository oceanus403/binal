"""Constant fields generalized beyond Magic (P2)."""

import enum
from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    Bool8,
    Const,
    EnumField,
    Fixed,
    Float32,
    Magic,
    UInt8,
    UInt16,
)
from binal.errors import DecodeError, SchemaError


class Color(enum.IntEnum):
    RED = 1
    GREEN = 2


class Hdr(BinaryModel):
    version: Annotated[UInt8, Const(1)]
    kind: Annotated[UInt16, Const(0x1234)]
    ratio: Annotated[Float32, Const(1.5)]
    flag: Annotated[Bool8, Const(True)]
    tag: Annotated[bytes, Const(b"AB")]
    name: Annotated[str, Const("hi")]
    color: Annotated[Color, Const(Color.RED)]


def test_const_round_trips_all_types():
    h = Hdr()
    assert h.version == 1
    assert h.kind == 0x1234
    assert h.ratio == 1.5
    assert h.flag is True
    assert h.tag == b"AB"
    assert h.name == "hi"
    assert h.color == Color.RED
    assert Hdr.decode(h.encode()) == h


def test_const_is_derived_not_a_constructor_arg():
    with pytest.raises(TypeError):
        Hdr(version=2)  # type: ignore[call-arg]


def test_const_mismatch_rejected():
    enc = bytearray(Hdr().encode())
    enc[0] = 2
    with pytest.raises(DecodeError):
        Hdr.decode(bytes(enc))


def test_const_out_of_range_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[UInt8, Const(300)]


def test_const_wrong_type_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[UInt8, Const("a")]

    with pytest.raises(SchemaError):

        class Bad2(BinaryModel):
            x: Annotated[Color, Const(1)]


def test_const_conflicts_with_magic():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[bytes, Magic(b"AB"), Const(b"AB")]


def test_const_bytes_length_inferred():
    class M(BinaryModel):
        tag: Annotated[bytes, Const(b"ABCD")]

    assert M.fixed_size() == 4
    assert M().encode() == b"ABCD"


def test_const_with_explicit_fixed():
    class M(BinaryModel):
        tag: Annotated[bytes, Const(b"AB"), Fixed(4)]

    assert M().encode() == b"AB\x00\x00"
    assert M.decode(b"AB\x00\x00").tag == b"AB"
