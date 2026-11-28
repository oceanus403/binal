"""Golden-byte snapshots: the wire-format compatibility contract.

Every model below is encoded and its bytes compared against a literal
captured from the pre-refactor implementation (0.3.0 + typing phase).
A one-bit change in ``Bits`` packing or a one-byte change in ``Sized``/
``Padded`` padding is a silent breaking change for existing users'
files, so this test must pass unchanged throughout the
unified-representation refactor. If it fails, the refactor changed
the wire format: stop and fix the refactor, not the expectations.

Models that used ``Fixed`` before it was split keep the *exact same
golden bytes*:

- ``GBytes.fixed`` / ``GStrs.fixed``: ``Fixed(4)`` -> ``Padded(4)``.
  The values (``b"\\x01\\x02"``, ``"ab"``) are shorter than the field
  and rely on NUL padding + stripping on decode -- the ``Padded``
  rule, not ``Sized``.
- ``GNested.fixed``: ``Fixed(3)`` -> ``Sized(3)``. A nested-model
  frame must be fully consumed either way; ``Sized`` states that.
- ``HexCodec`` storage: ``Fixed(4)`` -> ``Padded(4)``, preserving
  the old decode (trailing NULs stripped) for a codec whose storage
  was ``Fixed`` before.

No other model's bytes changed: ``EXPECTED`` below is untouched.

To re-capture (only when the wire format intentionally changes, in a
later phase, with a changelog entry)::

    uv run python /tmp/capture_golden.py

and paste the printed hex into ``EXPECTED`` below.
"""

import enum
from dataclasses import field
from datetime import UTC, datetime
from typing import Annotated

from binal import (
    CRC32,
    SLEB128,
    ULEB128,
    Align,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Bool8,
    Checksum,
    Codec,
    Const,
    CountOf,
    EnumField,
    EvalScope,
    Float16,
    Float32,
    Float64,
    Greedy,
    Int16,
    Int64,
    Integer,
    LengthOf,
    NullTerminated,
    Offset,
    Padded,
    Padding,
    Prefixed,
    Sized,
    TaggedUnion,
    Terminated,
    UInt8,
    UInt16,
    UInt24,
    UInt32,
    UInt64,
    When,
    ZigZag32,
)


class GInts(BinaryModel, byte_order="big"):
    a: UInt8
    b: Int16
    c: UInt24
    d: Int64
    e: Annotated[int, Integer(12)]


class GFloats(BinaryModel, byte_order="big"):
    a: Float16
    b: Float32
    c: Float64


class GBoolVarint(BinaryModel, byte_order="big"):
    flag: Bool8
    u: ULEB128
    s: SLEB128
    z: ZigZag32


class GBits(BitModel):
    a: Annotated[int, Bits(2)]
    b: Annotated[int, Bits(7, signed=True)]
    c: Annotated[bool, Bits(1)]
    d: Annotated[int, Bits(6)]


class GBytes(BinaryModel, byte_order="big"):
    n: UInt8
    fixed: Annotated[bytes, Padded(4)]
    prefixed: Annotated[bytes, Prefixed(UInt8)]
    sized: Annotated[bytes, Sized("n")]
    greedy: bytes


class GStrs(BinaryModel, byte_order="big"):
    n: UInt8
    fixed: Annotated[str, Padded(4)]
    prefixed: Annotated[str, Prefixed(UInt16)]
    nullterm: Annotated[str, NullTerminated()]
    sized: Annotated[str, Sized("n")]


class GLists(BinaryModel, byte_order="big"):
    n: UInt8
    fixed: Annotated[list[UInt8], Array(count=3)]
    prefixed: Annotated[list[Float32], Array(count_prefix=UInt8)]
    ref: Annotated[list[UInt8], Array(count="n")]
    term: Annotated[list[UInt8], Terminated(0)]
    greedy: Annotated[list[UInt8], Greedy()]


class GInner(BinaryModel, byte_order="big"):
    x: UInt16
    y: UInt8


class GNested(BinaryModel, byte_order="big"):
    plain: GInner
    prefixed: Annotated[GInner, Prefixed(UInt8)]
    sized_n: UInt8
    sized: Annotated[GInner, Sized("sized_n")]
    fixed: Annotated[GInner, Sized(3)]


class Color(enum.IntEnum):
    RED = 1
    GREEN = 2


class Flag(enum.IntFlag):
    A = 1
    B = 2


class GEnums(BinaryModel, byte_order="big"):
    color: Color
    flag: Annotated[Flag, EnumField(UInt16)]
    raw: Annotated[Color | int, EnumField(UInt8, on_unknown="keep")]


class ShapeA(BinaryModel):
    x: UInt8


class ShapeB(BinaryModel):
    x: UInt16


class GUnion(BinaryModel, byte_order="big"):
    kind: UInt8
    shape: Annotated[
        ShapeA | ShapeB,
        TaggedUnion(discriminator="kind", variants={1: ShapeA, 2: ShapeB}),
    ]


class TimestampCodec(Codec[datetime, int]):
    storage = UInt64

    def encode(self, value: datetime, scope: EvalScope, /) -> int:
        return int(value.timestamp())

    def decode(self, value: int, scope: EvalScope, /) -> datetime:
        return datetime.fromtimestamp(value, tz=UTC)


class UpperCodec(Codec[str, str]):
    storage = Annotated[str, Prefixed(UInt8)]

    def encode(self, value: str, scope: EvalScope, /) -> str:
        return value.upper()

    def decode(self, value: str, scope: EvalScope, /) -> str:
        return value.lower()


class HexCodec(Codec[str, bytes]):
    storage = Annotated[bytes, Padded(4)]

    def encode(self, value: str, scope: EvalScope, /) -> bytes:
        return bytes.fromhex(value)

    def decode(self, value: bytes, scope: EvalScope, /) -> str:
        return value.hex()


class GDerived(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"DATA")] = field(init=False)
    version: UInt8
    has_extra: Bool8
    length: Annotated[UInt16, LengthOf("payload")] = field(init=False)
    count: Annotated[UInt8, CountOf("items")] = field(init=False)
    off: Annotated[UInt16, Offset("payload")] = field(init=False)
    payload: Annotated[bytes, Align(2), Prefixed(UInt16)]
    items: Annotated[list[UInt8], Array(count_prefix=UInt8)]
    extra: Annotated[
        Annotated[bytes, Prefixed(UInt8)] | None, When("has_extra", equals=True)
    ] = None
    pad: Annotated[bytes, Padding(2)] = field(init=False)
    crc: Annotated[UInt32, Checksum(CRC32, fields=("payload",))] = field(init=False)


class GLittle(BinaryModel, byte_order="little"):
    a: UInt16
    b: UInt32
    c: Float32


class GModelCodec(Codec[GInner, GInner]):
    storage = GInner

    def encode(self, value: GInner, scope: EvalScope, /) -> GInner:
        return value

    def decode(self, value: GInner, scope: EvalScope, /) -> GInner:
        return value


# A codec whose storage is a nested model.
class GCodecsReal(BinaryModel, byte_order="big"):
    id: UInt32
    timestamp: Annotated[datetime, TimestampCodec()]
    upper: Annotated[str, UpperCodec()]
    hexed: Annotated[str, HexCodec()]
    nested: Annotated[GInner, GModelCodec()]


INSTANCES: dict[str, BinaryModel] = {
    "ints": GInts(a=1, b=-2, c=0xABCDEF, d=-1, e=0xABC),
    "floats": GFloats(a=1.5, b=-2.5, c=3.25),
    "bool_varint": GBoolVarint(flag=True, u=300, s=-42, z=-10),
    "bits": GBits(a=2, b=-5, c=True, d=0x2A),
    "bytes": GBytes(
        n=3, fixed=b"\x01\x02", prefixed=b"AB", sized=b"xyz", greedy=b"\x09\x08"
    ),
    "strs": GStrs(n=2, fixed="ab", prefixed="hi", nullterm="yo", sized="ok"),
    "lists": GLists(
        n=2, fixed=[1, 2, 3], prefixed=[1.0, 2.0], ref=[9, 8], term=[5, 6], greedy=[7]
    ),
    "nested": GNested(
        plain=GInner(x=1, y=2),
        prefixed=GInner(x=3, y=4),
        sized_n=3,
        sized=GInner(x=5, y=6),
        fixed=GInner(x=7, y=8),
    ),
    "enums": GEnums(color=Color.RED, flag=Flag.A | Flag.B, raw=9),
    "union": GUnion(kind=2, shape=ShapeB(x=0x1234)),
    "codecs": GCodecsReal(
        id=7,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        upper="ab",
        hexed="01020304",
        nested=GInner(x=9, y=10),
    ),
    "derived": GDerived(
        version=1, has_extra=True, payload=b"Hello", items=[4, 5, 6], extra=b"XY"
    ),
    "little": GLittle(a=0x1234, b=0x89ABCDEF, c=1.5),
}

# Captured from the pre-refactor implementation; see module docstring.
EXPECTED: dict[str, str] = {
    "ints": "01fffeabcdefffffffffffffffffabc0",
    "floats": "3e00c0200000400a000000000000",
    "bool_varint": "01ac025613",
    "bits": "bdea",
    "bytes": "030102000002414278797a0908",
    "strs": "026162000000026869796f006f6b",
    "lists": "02010203023f80000040000000090805060007",
    "nested": "0001020300030403000506000708",
    "enums": "01000309",
    "union": "021234",
    "codecs": "00000007000000006955b9000241420102030400090a",
    "derived": "444154410101000503000c00000548656c6c6f030405060258590000fc523052",
    "little": "3412efcdab890000c03f",
}


def test_golden_bytes():
    assert set(EXPECTED) == set(INSTANCES), "golden table out of sync with corpus"
    for name, instance in INSTANCES.items():
        data = instance.encode()
        assert data == bytes.fromhex(EXPECTED[name]), name
        assert type(instance).decode(data) == instance, name
