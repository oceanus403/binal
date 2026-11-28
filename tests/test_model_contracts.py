"""Model-definition and runtime contracts.

Each test pins one rule that keeps the runtime behaviour identical to
what the annotations promise: constructor shape, conditional and
derived fields, framing round trips, inheritance, context, and
single-record async reads.
"""

from __future__ import annotations

import asyncio
import enum
from collections.abc import Hashable
from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC16,
    BinaryModel,
    Codec,
    EvalScope,
    LengthOf,
    NullTerminated,
    Padded,
    Pattern,
    Prefixed,
    SchemaError,
    Sized,
    TaggedUnion,
    UInt8,
    UInt16,
    ValidationError,
    When,
)

# --- Constructor shape ----------------------------------------------------------


def test_models_are_not_hashable() -> None:
    class M(BinaryModel):
        a: UInt8

    assert not isinstance(M(a=1), Hashable)
    with pytest.raises(TypeError):
        hash(M(a=1))


def test_required_field_after_defaulted_field_is_schema_error() -> None:
    with pytest.raises(SchemaError, match="cannot follow"):

        class M(BinaryModel):
            a: UInt8 = 1
            b: UInt8


def test_derived_field_must_leave_the_constructor() -> None:
    with pytest.raises(SchemaError, match="init=False"):

        class M(BinaryModel):
            n: Annotated[UInt8, LengthOf("data")]
            data: Annotated[bytes, Sized("n")]


def test_when_field_must_allow_none() -> None:
    with pytest.raises(SchemaError, match="allow None"):

        class M(BinaryModel):
            flag: UInt8
            x: Annotated[UInt8, When("flag", equals=1)]


def test_none_for_a_required_field_is_rejected_at_construction() -> None:
    class M(BinaryModel):
        a: UInt8

    with pytest.raises(ValidationError):
        M(a=None)  # type: ignore[arg-type]


def test_duplicate_and_surplus_arguments() -> None:
    class M(BinaryModel):
        a: UInt8

    with pytest.raises(TypeError, match="multiple values"):
        M(1, a=2)  # type: ignore[misc]
    with pytest.raises(TypeError):
        M(1, 2)  # type: ignore[call-arg]


# --- Enums ------------------------------------------------------------------------


class Color(enum.IntEnum):
    RED = 1


def test_strict_enum_rejects_raw_int() -> None:
    class M(BinaryModel):
        c: Annotated[Color, UInt8]

    with pytest.raises(ValidationError):
        M(c=1)  # type: ignore[arg-type]


def test_enum_or_int_requires_keep() -> None:
    with pytest.raises(SchemaError, match="keep"):

        class M(BinaryModel):
            c: Annotated[Color | int, UInt8]


# --- Inheritance -------------------------------------------------------------------


def test_inherited_fields_come_first_and_config_is_inherited() -> None:
    class Base(BinaryModel, byte_order="little"):
        a: UInt16

    class Child(Base):
        b: UInt16

    child = Child(a=1, b=2)
    assert child.encode() == b"\x01\x00\x02\x00"
    assert [f.name for f in Child.schema().fields] == ["a", "b"]


# --- Framing round trips -------------------------------------------------------------


def test_null_terminated_utf16_uses_two_byte_terminator() -> None:
    class M(BinaryModel):
        s: Annotated[str, NullTerminated("utf-16-le")]
        tail: UInt8

    m = M(s="A", tail=7)
    assert m.encode() == b"A\x00\x00\x00\x07"
    assert M.decode(m.encode()) == m


def test_null_terminated_rejects_embedded_nul() -> None:
    class M(BinaryModel):
        s: Annotated[str, NullTerminated()]

    with pytest.raises(ValidationError):
        M(s="a\0b").encode()


@pytest.mark.parametrize("encoding", ["no-such-codec", "utf-7"])
def test_unusable_text_encodings_are_schema_errors(encoding: str) -> None:
    with pytest.raises(SchemaError):
        NullTerminated(encoding)


def test_padded_rejects_values_that_would_lose_bytes() -> None:
    class M(BinaryModel):
        raw: Annotated[bytes, Padded(4)]

    with pytest.raises(ValidationError):
        M(raw=b"a\x00").encode()
    assert M.decode(M(raw=b"\x00a").encode()).raw == b"\x00a"


def test_padded_utf16_string_round_trips() -> None:
    class M(BinaryModel):
        s: Annotated[str, Padded(8, encoding="utf-16-le")]

    m = M(s="AB")
    assert M.decode(m.encode()) == m


# --- Unions and constraints -------------------------------------------------------------


class Leaf(BinaryModel):
    v: UInt8


class Node(BinaryModel):
    v: UInt16


def test_tagged_union_variants_must_match_the_union() -> None:
    with pytest.raises(SchemaError, match="no variant"):

        class M(BinaryModel):
            kind: UInt8
            body: Annotated[Leaf | Node, TaggedUnion("kind", {1: Leaf})]


def test_pattern_matches_the_whole_string() -> None:
    class M(BinaryModel):
        s: Annotated[str, Prefixed(UInt8), Pattern("[a-z]+")]

    assert M(s="abc").s == "abc"
    with pytest.raises(ValidationError):
        M(s="abc1")


# --- Codecs ---------------------------------------------------------------------------


class Double(Codec[int, int]):
    storage = UInt8

    def encode(self, value: int, scope: EvalScope, /) -> int:
        return value * 2

    def decode(self, value: int, scope: EvalScope, /) -> int:
        return value // 2


def test_codec_must_be_an_instance() -> None:
    with pytest.raises(SchemaError, match="instance"):

        class M(BinaryModel):
            x: Annotated[int, Double]


def test_codec_round_trip() -> None:
    class M(BinaryModel):
        x: Annotated[int, Double()]

    assert M(x=4).encode() == b"\x08"
    assert M.decode(b"\x08") == M(x=4)


# --- Checksums --------------------------------------------------------------------------


def test_crc16_ccitt_false_check_value() -> None:
    assert CRC16(b"123456789") == 0x29B1


# --- Derived fields ---------------------------------------------------------------------


def test_derived_field_is_none_when_its_condition_is_false() -> None:
    class M(BinaryModel):
        flag: UInt8
        n: Annotated[UInt8, LengthOf("data"), When("flag", equals=1)] = field(
            init=False
        )
        data: Annotated[bytes | None, Sized("n"), When("flag", equals=1)] = None

    assert M(flag=0).n is None
    assert M(flag=1, data=b"ab").n == 2


# --- Async ---------------------------------------------------------------------------------


class _Chunks:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.requests: list[int] = []

    async def read(self, n: int = -1, /) -> bytes:
        self.requests.append(n)
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk


def test_read_async_leaves_the_next_record_in_the_stream() -> None:
    class M(BinaryModel):
        data: Annotated[bytes, Prefixed(UInt8)]

    stream = _Chunks(b"\x02ab\x01c")

    async def main() -> tuple[M, M]:
        return await M.read_async(stream), await M.read_async(stream)

    first, second = asyncio.run(main())
    assert first.data == b"ab"
    assert second.data == b"c"
    assert stream.data == b""
