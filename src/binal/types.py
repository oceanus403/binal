"""Binary primitive types.

Each type is an ``Annotated`` alias pairing a Python value type with its
binary representation, so static typing and runtime encoding agree::

    UInt8 = Annotated[int, IntegerCodec(bits=8, signed=False)]
"""

from __future__ import annotations

from typing import Annotated, Any


class IntegerCodec:
    """Binary representation of an integer: width in bits and signedness."""

    def __init__(
        self,
        bits: int,
        signed: bool = False,
        byte_order: str | None = None,
    ) -> None:
        self.bits = bits
        self.signed = signed
        self.byte_order = byte_order

    def __repr__(self) -> str:
        return f"IntegerCodec(bits={self.bits}, signed={self.signed})"


class FloatCodec:
    """Binary representation of a floating-point value."""

    def __init__(self, bits: int) -> None:
        self.bits = bits

    def __repr__(self) -> str:
        return f"FloatCodec(bits={self.bits})"


class BoolCodec:
    """Binary representation of a boolean (one byte, 0/1)."""

    def __repr__(self) -> str:
        return "BoolCodec()"


class VarIntCodec:
    """Variable-length integer encoding."""

    def __init__(self, kind: str = "uleb128", zigzag: bool = False) -> None:
        self.kind = kind
        self.zigzag = zigzag

    def __repr__(self) -> str:
        return f"VarIntCodec(kind={self.kind!r}, zigzag={self.zigzag})"


def Integer(bits: int, signed: bool = False) -> Any:
    """Custom-width integer type, e.g. ``Integer(24, signed=False)``."""
    return Annotated[int, IntegerCodec(bits=bits, signed=signed)]


def Signed(bits: int) -> Any:
    return Annotated[int, IntegerCodec(bits=bits, signed=True)]


def Unsigned(bits: int) -> Any:
    return Annotated[int, IntegerCodec(bits=bits, signed=False)]


UInt8 = Annotated[int, IntegerCodec(bits=8, signed=False)]
Int8 = Annotated[int, IntegerCodec(bits=8, signed=True)]
UInt16 = Annotated[int, IntegerCodec(bits=16, signed=False)]
Int16 = Annotated[int, IntegerCodec(bits=16, signed=True)]
UInt24 = Annotated[int, IntegerCodec(bits=24, signed=False)]
Int24 = Annotated[int, IntegerCodec(bits=24, signed=True)]
UInt32 = Annotated[int, IntegerCodec(bits=32, signed=False)]
Int32 = Annotated[int, IntegerCodec(bits=32, signed=True)]
UInt64 = Annotated[int, IntegerCodec(bits=64, signed=False)]
Int64 = Annotated[int, IntegerCodec(bits=64, signed=True)]

Float16 = Annotated[float, FloatCodec(bits=16)]
Float32 = Annotated[float, FloatCodec(bits=32)]
Float64 = Annotated[float, FloatCodec(bits=64)]

Bool8 = Annotated[bool, BoolCodec()]

# Variable-length integers.
ULEB128 = Annotated[int, VarIntCodec(kind="uleb128")]
SLEB128 = Annotated[int, VarIntCodec(kind="sleb128")]
VarUInt = Annotated[int, VarIntCodec(kind="uleb128")]
VarInt = Annotated[int, VarIntCodec(kind="sleb128")]
ZigZag32 = Annotated[int, VarIntCodec(kind="uleb128", zigzag=True)]
ZigZag64 = Annotated[int, VarIntCodec(kind="uleb128", zigzag=True)]

__all__ = [
    "SLEB128",
    "ULEB128",
    "Bool8",
    "BoolCodec",
    "Float16",
    "Float32",
    "Float64",
    "FloatCodec",
    "Int8",
    "Int16",
    "Int24",
    "Int32",
    "Int64",
    "Integer",
    "IntegerCodec",
    "Signed",
    "UInt8",
    "UInt16",
    "UInt24",
    "UInt32",
    "UInt64",
    "Unsigned",
    "VarInt",
    "VarIntCodec",
    "VarUInt",
    "ZigZag32",
    "ZigZag64",
]
