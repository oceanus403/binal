"""P3: bit arrays and runtime layout introspection."""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    BitModel,
    Bits,
    CountOf,
    Prefixed,
    UInt8,
    UInt16,
)


class BitArr(BitModel):
    vals: Annotated[list[Annotated[int, Bits(3)]], Array(4)]


def test_bit_array_fixed_crosses_byte_boundary():
    m = BitArr(vals=[1, 2, 3, 4])
    enc = m.encode()
    assert enc == bytes.fromhex("29c0")
    assert BitArr.decode(enc).vals == [1, 2, 3, 4]


class BitArrSigned(BinaryModel):
    count: Annotated[UInt8, CountOf("vals")] = field(init=False)
    vals: Annotated[list[Annotated[int, Bits(3, signed=True)]], Array("count")]


def test_bit_array_signed_dynamic():
    m = BitArrSigned(vals=[-1, -2, 3, -4, 2])
    enc = m.encode()
    assert BitArrSigned.decode(enc).vals == [-1, -2, 3, -4, 2]


def test_bit_array_out_of_range_rejected():
    from binal.errors import ValidationError

    with pytest.raises(ValidationError):
        BitArr(vals=[8, 0, 0, 0])


class Inner(BinaryModel):
    x: UInt8
    y: UInt16


class Pkt(BinaryModel):
    version: UInt8
    inner: Inner
    payload: Annotated[bytes, Prefixed(UInt8)]


def test_layout_byte_offsets_and_nested():
    p = Pkt(version=1, inner=Inner(x=2, y=0x0304), payload=b"hi")
    lay = p.layout()
    assert lay.total_bytes == 7
    assert lay.total_bits == 56
    assert lay.fields[0].byte_offset == 0 and lay.fields[0].byte_size == 1
    assert lay.fields[1].byte_offset == 1 and lay.fields[1].byte_size == 3
    assert lay.fields[1].children[0].path == "inner.x"
    assert lay.fields[1].children[0].byte_offset == 1
    assert lay.fields[1].children[1].path == "inner.y"
    assert lay.fields[1].children[1].byte_offset == 2
    assert lay.fields[2].byte_offset == 4 and lay.fields[2].byte_size == 3


class BM(BitModel):
    a: Annotated[int, Bits(3)]
    b: Annotated[int, Bits(5)]
    c: UInt8


def test_layout_bit_offsets():
    bm = BM(a=5, b=17, c=9)
    lay = bm.layout()
    assert lay.fields[0].bit_offset == 0 and lay.fields[0].bit_size == 3
    assert lay.fields[0].byte_offset == 0 and lay.fields[0].byte_size == 1
    assert lay.fields[1].bit_offset == 3 and lay.fields[1].bit_size == 5
    assert lay.fields[1].byte_offset == 0 and lay.fields[1].byte_size == 1
    assert lay.fields[2].bit_offset == 8 and lay.fields[2].byte_offset == 1


def test_layout_dynamic_size_reflects_instance():
    p1 = Pkt(version=1, inner=Inner(x=0, y=0), payload=b"")
    p2 = Pkt(version=1, inner=Inner(x=0, y=0), payload=b"hello")
    assert p1.layout().fields[2].byte_size == 1
    assert p2.layout().fields[2].byte_size == 6
    assert p1.layout().total_bytes == 5
    assert p2.layout().total_bytes == 10
