"""P5: Hypothesis property tests for round-trip invariants."""

from __future__ import annotations

from typing import Annotated

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from binal import (
    SLEB128,
    ULEB128,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int24,
    Int32,
    Int64,
    Padded,
    Prefixed,
    UInt8,
    UInt16,
    UInt24,
    UInt32,
    UInt64,
    ZigZag32,
    ZigZag64,
)


class _Ints(BinaryModel):
    u8: UInt8
    u16: UInt16
    u24: UInt24
    u32: UInt32
    u64: UInt64
    i8: Int8
    i16: Int16
    i24: Int24
    i32: Int32
    i64: Int64


class _Varints(BinaryModel):
    u: ULEB128
    s: SLEB128
    z32: ZigZag32
    z64: ZigZag64


class _Floats(BinaryModel):
    f16: Float16
    f32: Float32
    f64: Float64


class _Bits(BitModel):
    a: Annotated[int, Bits(3)]
    b: Annotated[int, Bits(5)]
    c: Annotated[int, Bits(8, signed=True)]


class _Bytes(BinaryModel):
    data: Annotated[bytes, Prefixed(UInt16)]
    text: Annotated[str, Padded(4)]
    raw: Annotated[bytes, Padded(3)]


class _List(BinaryModel):
    items: Annotated[list[UInt16], Array(4)]


@settings(max_examples=60)
@given(
    u8=st.integers(0, 255),
    u16=st.integers(0, 65535),
    u24=st.integers(0, 16_777_215),
    u32=st.integers(0, 4_294_967_295),
    u64=st.integers(0, 2**64 - 1),
    i8=st.integers(-128, 127),
    i16=st.integers(-32768, 32767),
    i24=st.integers(-8_388_608, 8_388_607),
    i32=st.integers(-(2**31), 2**31 - 1),
    i64=st.integers(-(2**63), 2**63 - 1),
)
def test_ints_round_trip(u8, u16, u24, u32, u64, i8, i16, i24, i32, i64):
    m = _Ints(
        u8=u8,
        u16=u16,
        u24=u24,
        u32=u32,
        u64=u64,
        i8=i8,
        i16=i16,
        i24=i24,
        i32=i32,
        i64=i64,
    )
    assert _Ints.decode(m.encode()) == m


@settings(max_examples=60)
@given(
    u=st.integers(0, 2**100),
    s=st.integers(-(2**100), 2**100),
    z32=st.integers(-(2**31), 2**31 - 1),
    z64=st.integers(-(2**63), 2**63 - 1),
)
def test_varints_round_trip(u, s, z32, z64):
    m = _Varints(u=u, s=s, z32=z32, z64=z64)
    assert _Varints.decode(m.encode()) == m


@settings(max_examples=40)
@given(
    f16=st.floats(min_value=-60000, max_value=60000, allow_nan=False),
    f32=st.floats(min_value=-1e30, max_value=1e30, allow_nan=False),
    f64=st.floats(allow_nan=False),
)
def test_floats_round_trip(f16, f32, f64):
    m = _Floats(f16=f16, f32=f32, f64=f64)
    out = _Floats.decode(m.encode())
    # Float16/32 lose precision; compare within their rounding.
    assert abs(out.f16 - f16) <= max(abs(f16) * 1e-3, 1e-3)
    assert abs(out.f32 - f32) <= max(abs(f32) * 1e-6, 1e-6)
    assert out.f64 == f64


@settings(max_examples=60)
@given(
    a=st.integers(0, 7),
    b=st.integers(0, 31),
    c=st.integers(-128, 127),
)
def test_bits_round_trip(a, b, c):
    m = _Bits(a=a, b=b, c=c)
    assert _Bits.decode(m.encode()) == m


@settings(max_examples=40)
@given(
    data=st.binary(max_size=200),
    text=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126), max_size=4
    ),
    # Padded(3) bytes decode strips trailing NUL padding, so only values
    # without trailing zeros round-trip; that is the documented tradeoff.
    raw=st.binary(min_size=3, max_size=3).filter(lambda b: not b.endswith(b"\x00")),
)
def test_bytes_round_trip(data, text, raw):
    m = _Bytes(data=data, text=text.ljust(4), raw=raw)
    out = _Bytes.decode(m.encode())
    assert out.data == data
    assert out.raw == raw
    # Padded(4) str pads with NULs, which decode strips.
    assert out.text == text.ljust(4).rstrip("\x00")


@settings(max_examples=40)
@given(items=st.lists(st.integers(0, 65535), min_size=4, max_size=4))
def test_list_round_trip(items):
    m = _List(items=items)
    assert _List.decode(m.encode()) == m


@settings(max_examples=40)
@given(payload=st.binary(max_size=500))
def test_prefixed_bytes_never_allocates_huge(payload):
    """A prefixed length that exceeds the data is a DecodeError, not a huge alloc."""
    from binal import DecodeError

    class _P(BinaryModel):
        data: Annotated[bytes, Prefixed(UInt16)]

    # Corrupt the prefix to a huge value; the decoder must reject it.
    bad = (len(payload) + 10_000).to_bytes(2, "big") + payload
    with pytest.raises(DecodeError):
        _P.decode(bad)
