"""Binary primitive types.

Each type is an ``Annotated`` alias pairing a Python value type with its
binary representation, so static typing and runtime encoding agree::

    UInt8 = Annotated[int, Integer(8)]

A custom width uses the same spelling directly::

    sample: Annotated[int, Integer(20, signed=True)]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from .errors import SchemaError

type ByteOrderName = Literal["big", "little"]
type BitOrderName = Literal["msb", "lsb"]
type VarIntKind = Literal["uleb128", "sleb128", "vlq"]
type FloatFormat = Literal[
    "e4m3", "e5m2", "binary16", "bfloat16", "binary32", "binary64", "x87", "binary128"
]


@dataclass(frozen=True, slots=True)
class Integer:
    """Integer representation: width in bits, signedness, byte order.

    Use it as ``Annotated`` metadata on an ``int``:
    ``Annotated[int, Integer(24, signed=True)]``. Widths that are not
    a whole number of bytes are bit-packed. ``byte_order`` overrides
    the model's byte order for this field.
    """

    bits: int
    signed: bool = False
    byte_order: ByteOrderName | None = None

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits < 1:
            raise SchemaError(f"Integer bits must be a positive int, got {self.bits!r}")
        if self.byte_order not in (None, "big", "little"):
            raise SchemaError(
                f"Integer byte_order must be 'big' or 'little', got {self.byte_order!r}"
            )


@dataclass(frozen=True, slots=True)
class Float:
    """Binary floating-point representation of a ``float``.

    ``format`` is one of ``"binary16"``, ``"binary32"``, ``"binary64"``
    (IEEE 754), ``"bfloat16"``, ``"e4m3"`` / ``"e5m2"`` (OCP 8-bit;
    E4M3 has no infinity), ``"x87"`` (80-bit extended precision, with
    an explicit integer bit), or ``"binary128"``. Encoding rounds to
    the nearest representable value; a finite value beyond the
    format's range is an error. The x87 and binary128 formats are wider
    than a Python ``float``: every ``float`` encodes exactly, and
    decoding rounds to the nearest ``float``. ``byte_order`` overrides
    the model's byte order for this field.
    """

    format: FloatFormat
    byte_order: ByteOrderName | None = None

    def __post_init__(self) -> None:
        if self.format not in (
            "e4m3",
            "e5m2",
            "binary16",
            "bfloat16",
            "binary32",
            "binary64",
            "x87",
            "binary128",
        ):
            raise SchemaError(f"Float format {self.format!r} is not supported")
        if self.byte_order not in (None, "big", "little"):
            raise SchemaError(
                f"Float byte_order must be 'big' or 'little', got {self.byte_order!r}"
            )


@dataclass(frozen=True, slots=True)
class BoolCodec:
    """A boolean as one byte: 0 or 1."""


@dataclass(frozen=True, slots=True)
class VarInt:
    """Variable-length integer: 7 value bits per byte, high bit = "more".

    ``kind`` is ``"uleb128"`` (least significant group first),
    ``"sleb128"`` (signed, two's complement), or ``"vlq"`` (most
    significant group first, as in MIDI). ``zigzag=True`` maps signed
    values to unsigned ones before encoding (0, -1, 1, -2 -> 0, 1, 2, 3).
    ``bits`` bounds a zigzag value to that two's complement width
    (``bits=32`` accepts the int32 range, encoding to at most 5 bytes);
    without it a value is arbitrary precision, bounded only by
    ``Limits.max_varint_bytes``.
    """

    kind: VarIntKind = "uleb128"
    zigzag: bool = False
    bits: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("uleb128", "sleb128", "vlq"):
            raise SchemaError(
                f"VarInt kind must be 'uleb128', 'sleb128', or 'vlq', got {self.kind!r}"
            )
        if self.bits is not None and (type(self.bits) is not int or self.bits < 1):
            raise SchemaError(f"VarInt bits must be a positive int, got {self.bits!r}")
        if self.bits is not None and not self.zigzag:
            raise SchemaError("VarInt bits only bounds zigzag values")
        if self.zigzag and self.kind == "sleb128":
            raise SchemaError(
                "VarInt zigzag values are unsigned; use 'uleb128' or 'vlq'"
            )


UInt8 = Annotated[int, Integer(8)]
Int8 = Annotated[int, Integer(8, signed=True)]
UInt16 = Annotated[int, Integer(16)]
Int16 = Annotated[int, Integer(16, signed=True)]
UInt24 = Annotated[int, Integer(24)]
Int24 = Annotated[int, Integer(24, signed=True)]
UInt32 = Annotated[int, Integer(32)]
Int32 = Annotated[int, Integer(32, signed=True)]
UInt48 = Annotated[int, Integer(48)]
Int48 = Annotated[int, Integer(48, signed=True)]
UInt64 = Annotated[int, Integer(64)]
Int64 = Annotated[int, Integer(64, signed=True)]
UInt128 = Annotated[int, Integer(128)]
Int128 = Annotated[int, Integer(128, signed=True)]

Float8E4M3 = Annotated[float, Float("e4m3")]
Float8E5M2 = Annotated[float, Float("e5m2")]
Float16 = Annotated[float, Float("binary16")]
BFloat16 = Annotated[float, Float("bfloat16")]
Float32 = Annotated[float, Float("binary32")]
Float64 = Annotated[float, Float("binary64")]
Float80 = Annotated[float, Float("x87")]
Float128 = Annotated[float, Float("binary128")]

Bool8 = Annotated[bool, BoolCodec()]

ULEB128 = Annotated[int, VarInt("uleb128")]
SLEB128 = Annotated[int, VarInt("sleb128")]
ZigZag32 = Annotated[int, VarInt("uleb128", zigzag=True, bits=32)]
ZigZag64 = Annotated[int, VarInt("uleb128", zigzag=True, bits=64)]
ZigZag = Annotated[int, VarInt("uleb128", zigzag=True)]
VLQ = Annotated[int, VarInt("vlq")]

__all__ = [
    "SLEB128",
    "ULEB128",
    "VLQ",
    "BFloat16",
    "BitOrderName",
    "Bool8",
    "ByteOrderName",
    "Float",
    "Float8E4M3",
    "Float8E5M2",
    "Float16",
    "Float32",
    "Float64",
    "Float80",
    "Float128",
    "FloatFormat",
    "Int8",
    "Int16",
    "Int24",
    "Int32",
    "Int48",
    "Int64",
    "Int128",
    "Integer",
    "UInt8",
    "UInt16",
    "UInt24",
    "UInt32",
    "UInt48",
    "UInt64",
    "UInt128",
    "VarInt",
    "VarIntKind",
    "ZigZag",
    "ZigZag32",
    "ZigZag64",
]
