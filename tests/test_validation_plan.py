"""The compiled field checks agree with the diagnostic checks.

Validation runs a check compiled once per field and falls back to the
diagnostic functions only when it fails, so the two must accept
exactly the same values: a check that is too lenient would let an
invalid value through, one that is too strict would only cost time.
"""

from __future__ import annotations

import io
import math
import uuid
from enum import Flag, IntEnum
from typing import Annotated, Any, Literal

import pytest

from binal import (
    SLEB128,
    ULEB128,
    UUID,
    Array,
    BFloat16,
    BinaryModel,
    Bits,
    Bool1,
    Bool8,
    EnumField,
    Float8E4M3,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Integer,
    MaxLength,
    Prefixed,
    Range,
    UInt8,
    UInt16,
    ZigZag32,
)
from binal._internal.spec import specs_of
from binal._internal.validate import (
    _check_constraints_on_btype,
    _check_field_constraints,
    _check_type,
    _field_check,
)
from binal.errors import DecodeError, ValidationError


class Color(IntEnum):
    RED = 1
    GREEN = 2


class Perm(Flag):
    R = 4
    W = 2


class Point(BinaryModel, byte_order="big"):
    x: Int16


class Fields(BinaryModel, byte_order="big"):
    u8: UInt8
    i8: Int8
    ranged: Annotated[UInt8, Range(1, 10)]
    f16: Float16
    f32: Float32
    f64: Float64
    bf16: BFloat16
    e4m3: Float8E4M3
    b8: Bool8
    b1: Bool1
    bits: Annotated[int, Bits(3)]
    sbits: Annotated[int, Bits(3, signed=True)]
    perm: Annotated[Perm, Bits(3)]
    color: Annotated[Color, UInt8]
    keep: Annotated[Color | int, EnumField(UInt8, on_unknown="keep")]
    uleb: ULEB128
    sleb: SLEB128
    zz: ZigZag32
    raw: Annotated[bytes, Prefixed(UInt8)]
    text: Annotated[str, Prefixed(UInt8), MaxLength(3)]
    ints: Annotated[list[UInt8], Array(count=2)]
    ranged_items: Annotated[list[Annotated[UInt8, Range(0, 5)]], Array(count=2)]
    points: Annotated[list[Point], Array(count=1)]
    point: Point
    ident: UUID


VALUES: list[Any] = [
    0,
    1,
    -1,
    3,
    4,
    -4,
    7,
    8,
    10,
    11,
    127,
    128,
    255,
    256,
    -129,
    2**31,
    -(2**31) - 1,
    10**400,
    True,
    False,
    0.5,
    -0.0,
    448.0,
    449.0,
    1e300,
    math.inf,
    -math.inf,
    math.nan,
    "",
    "ab",
    "abcd",
    b"",
    b"ab",
    bytearray(b"x"),
    None,
    [],
    [1, 2],
    [1, 6],
    [1, 256],
    [1, True],
    (1, 2),
    [Point(x=1)],
    [Point(x=1), 2],
    Point(x=1),
    Color.RED,
    Perm.R | Perm.W,
    uuid.UUID(int=1),
    object(),
]


def _diagnostic_accepts(spec: Any, value: Any) -> bool:
    try:
        _check_type(spec.btype, value, spec.name, None)
        _check_field_constraints(spec.constraints, value, spec.name, None)
        _check_constraints_on_btype(spec.btype, value, spec.name, None)
    except ValidationError:
        return False
    return True


def _compiled_accepts(spec: Any, value: Any) -> bool:
    check = _field_check(spec)
    if check is None:
        return True
    try:
        return bool(check(value))
    except Exception:  # noqa: BLE001 - a raising check rejects, as in validation
        return False


@pytest.mark.parametrize("spec", specs_of(Fields), ids=lambda s: s.name)
def test_compiled_check_matches_diagnostics(spec: Any) -> None:
    for value in VALUES:
        assert _compiled_accepts(spec, value) == _diagnostic_accepts(spec, value), (
            spec.name,
            value,
        )


def test_decoded_values_pass_skipped_checks() -> None:
    """Decode skips the type check where the decoder guarantees it; the
    decoded values must still pass the full check."""
    instance = Fields(
        u8=255,
        i8=-128,
        ranged=10,
        f16=0.5,
        f32=-1.0,
        f64=1e300,
        bf16=2.0,
        e4m3=448.0,
        b8=True,
        b1=False,
        bits=7,
        sbits=-4,
        perm=Perm.R | Perm.W,
        color=Color.GREEN,
        keep=200,
        uleb=2**70,
        sleb=-(2**70),
        zz=-(2**31),
        raw=b"\x00\xff",
        text="abc",
        ints=[0, 255],
        ranged_items=[0, 5],
        points=[Point(x=-1)],
        point=Point(x=7),
        ident=uuid.UUID(int=3),
    )
    decoded = Fields.decode(instance.encode())
    assert decoded == instance
    for spec in specs_of(Fields):
        assert _compiled_accepts(spec, getattr(decoded, spec.name)), spec.name


@pytest.mark.parametrize("bits", [8, 16, 24, 32, 64, 128])
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("order", ["big", "little"])
def test_integer_lists_match_element_encoding(
    bits: int, signed: bool, order: Literal["big", "little"]
) -> None:
    item = Annotated[int, Integer(bits, signed=signed)]
    annotation = Annotated[list[item], Array(count_prefix=UInt8)]
    row_cls: Any = type(
        "Row",
        (BinaryModel,),
        {"__annotations__": {"values": annotation}},
        byte_order=order,
    )

    lo = -(1 << (bits - 1)) if signed else 0
    hi = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    values = [lo, hi, 0, 1, hi // 3]
    data = row_cls(values=values).encode()
    assert data == bytes([len(values)]) + b"".join(
        v.to_bytes(bits // 8, order, signed=signed) for v in values
    )
    assert row_cls.decode(data).values == values


def test_short_integer_list_errors_are_unchanged() -> None:
    class Row(BinaryModel, byte_order="big"):
        values: Annotated[list[UInt16], Array(count_prefix=UInt8)]

    data = b"\x03\x00\x01\x00\x02\x00"
    with pytest.raises(DecodeError) as excinfo:
        Row.decode(data)
    # The input holds two of the three elements it claims.
    assert excinfo.value.reason == "Unexpected end of input"
    assert excinfo.value.path == "Row.values[2]"
    # A stream's total length is unknown, so elements are read one at
    # a time and the error names the element that ran out.
    with pytest.raises(DecodeError) as excinfo:
        list(Row.iter_read(io.BytesIO(data)))
    assert (excinfo.value.path, excinfo.value.offset) == ("Row.values[2]", 5)


def test_integer_list_items_are_still_validated() -> None:
    class Row(BinaryModel, byte_order="big"):
        values: Annotated[list[UInt8], Array(count_prefix=UInt8)]

    row = Row(values=[1, 2])
    for bad in ([1, 256], [1, True], [1, None]):
        row.values = bad
        with pytest.raises(ValidationError) as excinfo:
            row.encode()
        assert excinfo.value.path == "Row.values[1]"
