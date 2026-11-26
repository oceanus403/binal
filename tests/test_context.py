"""External context (§4): values that come from outside the wire.

A ``Context()`` field takes a constructor argument, occupies zero
bytes on the wire, and is not derived. Its value is supplied to the
entry point -- ``decode(data, flags=index.flags)`` or
``decode(data, context={"flags": ...})`` -- and is passed down the
nesting tree.
"""

from __future__ import annotations

import asyncio
import io
from enum import IntFlag
from typing import Annotated, Any

import pytest

from binal import (
    CRC32,
    Array,
    BinaryModel,
    Checksum,
    Codec,
    Const,
    Context,
    LengthOf,
    Offset,
    SchemaError,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    ValidationError,
    When,
)


class RecordFlags(IntFlag):
    HAS_PAYLOAD = 1
    COMPRESSED = 2


class Record(BinaryModel):
    flags: Annotated[RecordFlags, Context()]
    kind: UInt8
    payload: Annotated[
        bytes | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_PAYLOAD),
        Sized(4),
    ]


# --- The task's §4 illustration, verbatim in shape --------------------------


def test_context_record_illustration() -> None:
    """Flags from an index entry; payload present/absent by flag."""
    # An index entry says this record has a payload.
    index_flags = RecordFlags.HAS_PAYLOAD
    record = Record(flags=index_flags, kind=1, payload=b"data")
    assert record.encode() == b"\x01data"
    assert Record.decode(b"\x01data", flags=index_flags) == record
    # The same flags via the mapping spelling.
    assert Record.decode(b"\x01data", context={"flags": index_flags}) == record
    # An index entry says this record has no payload.
    bare = Record.decode(b"\x01", flags=RecordFlags(0))
    assert bare.payload is None
    assert bare.encode() == b"\x01"
    # Round-trip both ways.
    assert Record.decode(record.encode(), flags=index_flags) == record
    assert Record.decode(bare.encode(), flags=RecordFlags(0)) == bare


def test_context_kwargs_win_over_mapping() -> None:
    record = Record.decode(
        b"\x01data",
        context={"flags": RecordFlags(0)},
        flags=RecordFlags.HAS_PAYLOAD,
    )
    assert record.payload == b"data"


def test_context_extra_keys_are_ignored() -> None:
    # Extra keys pass down for nested models; a typo'd name is not
    # an error (documented behaviour).
    record = Record.decode(
        b"\x01data", flags=RecordFlags.HAS_PAYLOAD, flagz=RecordFlags(0)
    )
    assert record.payload == b"data"


# --- Missing / wrong-type context --------------------------------------------


def test_context_missing_required_before_any_io() -> None:
    # Even empty input reports the missing context, not truncation:
    # the check happens before any byte is read.
    with pytest.raises(ValidationError) as excinfo:
        Record.decode(b"")
    assert "flags" in str(excinfo.value)
    with pytest.raises(ValidationError):
        Record.decode(b"\x01data")


def test_context_wrong_type() -> None:
    with pytest.raises(ValidationError) as excinfo:
        Record.decode(b"\x01data", flags="nope")
    assert "flags" in str(excinfo.value)
    with pytest.raises(ValidationError):
        Record.decode(b"\x01data", flags=1)  # an int is not a RecordFlags
    # A wrong-type value at construction is caught by validation too.
    with pytest.raises(ValidationError):
        Record(flags="nope", kind=1, payload=None)  # type: ignore[arg-type]


def test_context_optional_and_defaults() -> None:
    class WithOptional(BinaryModel):
        mode: Annotated[int | None, Context()]
        value: UInt8

    assert WithOptional.decode(b"\x05").mode is None
    assert WithOptional.decode(b"\x05", mode=3).mode == 3

    class WithMarkerDefault(BinaryModel):
        mode: Annotated[int, Context(default=7)]
        value: UInt8

    assert WithMarkerDefault.decode(b"\x05").mode == 7
    assert WithMarkerDefault.decode(b"\x05", mode=9).mode == 9

    class WithClassDefault(BinaryModel):
        mode: Annotated[int, Context()] = 7
        value: UInt8

    assert WithClassDefault.decode(b"\x05").mode == 7

    class WithNoneDefault(BinaryModel):
        mode: Annotated[int, Context(default=None)]
        value: UInt8

    assert WithNoneDefault.decode(b"\x05").mode is None


def test_context_conflicting_defaults() -> None:
    with pytest.raises(SchemaError):

        class Conflicting(BinaryModel):
            mode: Annotated[int, Context(default=1)] = 2
            value: UInt8


def test_context_declaration_errors() -> None:
    with pytest.raises(SchemaError):

        class WithSized(BinaryModel):
            mode: Annotated[int, Context(), Sized(4)]
            value: UInt8

    with pytest.raises(SchemaError):

        class WithWhen(BinaryModel):
            mode: Annotated[int, Context(), When(lambda v: True)]
            value: UInt8

    with pytest.raises(SchemaError):

        class WithConst(BinaryModel):
            mode: Annotated[int, Context(), Const(1)]
            value: UInt8

    with pytest.raises(SchemaError):

        class ChecksumCoversContext(BinaryModel):
            mode: Annotated[int, Context()]
            value: UInt8
            check: Annotated[
                UInt32, Checksum(fields=["mode", "value"], algorithm=CRC32)
            ]


def test_offset_target_cannot_be_context() -> None:
    with pytest.raises(SchemaError):

        class OffsetToContext(BinaryModel):
            mode: Annotated[int, Context()]
            off: Annotated[UInt32, Offset("mode")]
            value: UInt8


# --- Propagation -------------------------------------------------------------


class Inner(BinaryModel):
    flags: Annotated[RecordFlags, Context()]
    value: Annotated[
        bytes | None, When(lambda v: v["flags"] & RecordFlags.HAS_PAYLOAD), Sized(2)
    ]


class Outer(BinaryModel):
    header: UInt8
    inner: Inner
    tail: UInt8


def test_context_visible_to_nested_model() -> None:
    outer = Outer.decode(b"\x01ab\x09", flags=RecordFlags.HAS_PAYLOAD)
    assert outer.inner.flags == RecordFlags.HAS_PAYLOAD
    assert outer.inner.value == b"ab"
    assert outer.tail == 9
    assert outer.encode(flags=RecordFlags.HAS_PAYLOAD) == b"\x01ab\x09"
    # Without the flag the nested payload is absent.
    bare = Outer.decode(b"\x01\x09", flags=RecordFlags(0))
    assert bare.inner.value is None
    assert bare.encode(flags=RecordFlags(0)) == b"\x01\x09"


class _InnerIntFlag(BinaryModel):
    flags: Annotated[int, Context()]
    value: Annotated[bytes | None, When(lambda v: v["flags"] & 1), Sized(2)]


def test_context_explicit_beats_inherited() -> None:
    """A nested model's context field: an explicitly supplied value
    beats a value inherited from the enclosing model's values."""

    class Parent(BinaryModel):
        flags: UInt8  # a wire field with the same name
        inner: _InnerIntFlag

    # The parent's wire value is 0 (no payload), but the context
    # explicitly says the nested record has one.
    parent = Parent.decode(b"\x00ab", flags=1)
    assert parent.flags == 0
    assert parent.inner.value == b"ab"
    # Without an explicit context, the nested field inherits the
    # parent's wire value -- here 0, so no payload.
    parent2 = Parent.decode(b"\x00")
    assert parent2.inner.value is None
    assert parent2.inner.flags == 0


def test_context_not_leaking_between_decodes() -> None:
    with_flags = Record.decode(b"\x01data", flags=RecordFlags.HAS_PAYLOAD)
    assert with_flags.payload == b"data"
    # The next call does not inherit the previous call's context.
    with pytest.raises(ValidationError):
        Record.decode(b"\x01data")
    other = Record.decode(b"\x01", flags=RecordFlags(0))
    assert other.payload is None
    # Deterministic re-decode with the same context.
    assert Record.decode(b"\x01data", flags=RecordFlags.HAS_PAYLOAD) == with_flags


def test_context_not_leaking_between_parser_records() -> None:
    parser = Record.incremental_parser(flags=RecordFlags.HAS_PAYLOAD)
    records = parser.feed(b"\x01data\x01data")
    assert [r.payload for r in records] == [b"data", b"data"]
    # A parser built without context fails on the first record, and
    # does not pick up context from another parser.
    bare_parser = Record.incremental_parser()
    with pytest.raises(ValidationError):
        bare_parser.feed(b"\x01data")
    other_parser = Record.incremental_parser(flags=RecordFlags(0))
    assert [r.payload for r in other_parser.feed(b"\x01\x01")] == [None, None]


def test_context_via_stream_and_file(tmp_path: Any) -> None:
    stream = io.BytesIO(b"\x01data\x01")
    first = Record.read(stream, flags=RecordFlags.HAS_PAYLOAD)
    assert first.payload == b"data"
    second = Record.read(stream, flags=RecordFlags(0))
    assert second.payload is None

    stream2 = io.BytesIO(b"\x01data\x01data")
    records = list(Record.iter_read(stream2, flags=RecordFlags.HAS_PAYLOAD))
    assert [r.payload for r in records] == [b"data", b"data"]

    path = tmp_path / "record.bin"
    Record(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data").write_file(path)
    assert Record.read_file(path, flags=RecordFlags.HAS_PAYLOAD).payload == b"data"

    out = io.BytesIO()
    Record(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data").write(
        out, flags=RecordFlags.HAS_PAYLOAD
    )
    assert out.getvalue() == b"\x01data"


def test_context_async() -> None:
    class _Reader:
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def read(self, n: int = -1) -> bytes:
            chunk, self._data = self._data[:n], self._data[n:]
            return chunk

    async def main() -> None:
        first = await Record.read_async(
            _Reader(b"\x01data"), flags=RecordFlags.HAS_PAYLOAD
        )
        assert first.payload == b"data"
        records = [
            record
            async for record in Record.iter_read_async(
                _Reader(b"\x01data\x01data"), flags=RecordFlags.HAS_PAYLOAD
            )
        ]
        assert [r.payload for r in records] == [b"data", b"data"]

    asyncio.run(main())


def test_context_decode_partial() -> None:
    record, consumed = Record.decode_partial(
        b"\xff\x01data", offset=1, flags=RecordFlags.HAS_PAYLOAD
    )
    assert consumed == 5
    assert record.payload == b"data"


# --- Zero bytes on the wire ---------------------------------------------------


def test_context_excluded_from_wire_and_layout() -> None:
    class Packet(BinaryModel):
        flags: Annotated[RecordFlags, Context()]
        a: UInt8
        b: UInt16

    packet = Packet(flags=RecordFlags.HAS_PAYLOAD, a=1, b=2)
    assert packet.encode() == b"\x01\x00\x02"
    assert len(packet.encode()) == 3
    assert Packet.fixed_size() == 3
    schema = Packet.schema()
    by_name = {f.name: f for f in schema.fields}
    assert by_name["flags"].offset == 0
    assert by_name["flags"].size == 0
    # Later fields' offsets are unaffected by the context field.
    assert by_name["a"].offset == 0
    assert by_name["b"].offset == 1
    layout = packet.layout()
    assert [f.name for f in layout.fields] == ["a", "b"]


# --- §4 x §5: computed values reading context ----------------------------------


def test_context_visible_to_computed_expression() -> None:
    class Packet(BinaryModel):
        n: Annotated[int, Context()]
        data: Annotated[bytes, Sized(lambda values: values["n"])]
        items: Annotated[list[UInt8], Array(count=lambda values: values["n"])]

    packet = Packet(n=2, data=b"ab", items=[1, 2])
    assert packet.encode(n=2) == b"ab\x01\x02"
    assert Packet.decode(b"ab\x01\x02", n=2) == packet


def test_context_visible_to_length_of() -> None:
    class Packet(BinaryModel):
        n: Annotated[int, Context()]
        length: Annotated[UInt8, LengthOf("data")]
        data: Annotated[bytes, Sized(lambda values: values["n"])]

    packet = Packet(n=3, data=b"abc")
    assert packet.encode(n=3) == b"\x03abc"
    assert Packet.decode(b"\x03abc", n=3) == packet


# --- Context visible to a codec -------------------------------------------------


class _OffsetCodec(Codec[int, int]):
    storage = UInt16

    def encode(self, value: int, context: dict[str, Any] | None = None) -> int:
        return value - (context or {}).get("base", 0)

    def decode(self, value: int, context: dict[str, Any] | None = None) -> int:
        return value + (context or {}).get("base", 0)


class _DoubleCodec(Codec[int, int]):
    storage = UInt16

    def encode(self, value: int) -> int:
        return value * 2

    def decode(self, value: int) -> int:
        return value // 2


def test_context_visible_to_codec() -> None:
    class Reading(BinaryModel):
        base: Annotated[int, Context()]
        value: Annotated[int, _OffsetCodec()]

    reading = Reading(base=100, value=150)
    wire = reading.encode(context={"base": 100})
    assert wire == (50).to_bytes(2, "big")
    assert Reading.decode(wire, base=100) == reading


def test_old_style_codec_without_context_still_works() -> None:
    """A codec written before the context parameter keeps working."""

    class Reading(BinaryModel):
        value: Annotated[int, _DoubleCodec()]

    assert Reading(value=21).encode() == (42).to_bytes(2, "big")
    assert Reading.decode((42).to_bytes(2, "big")) == Reading(value=21)


# --- Context ordering -----------------------------------------------------------


def test_context_field_must_be_declared_before_use() -> None:
    with pytest.raises(SchemaError):

        class Late(BinaryModel):
            payload: Annotated[
                bytes | None,
                When("flags", equals=RecordFlags.HAS_PAYLOAD),
                Sized(4),
            ]
            flags: Annotated[RecordFlags, Context()]


def test_context_field_available_from_the_start() -> None:
    """An unhinted callable reading a context field declared after
    the field that uses it works: context fields are resolved before
    the field loop, so they are available from the start."""

    class Late(BinaryModel):
        payload: Annotated[
            bytes | None,
            When(lambda values: values["flags"] & RecordFlags.HAS_PAYLOAD),
            Sized(4),
        ]
        flags: Annotated[RecordFlags, Context()]

    assert Late.decode(b"data", flags=RecordFlags.HAS_PAYLOAD).payload == b"data"
    assert Late.decode(b"", flags=RecordFlags(0)).payload is None


def test_context_field_in_init_signature() -> None:
    # A context field is an init field: it is a constructor argument
    # (the static signature comes from dataclass_transform; at
    # runtime the dispatcher raises for a missing required field),
    # and it shows in repr and equality.
    record = Record(flags=RecordFlags(0), kind=1, payload=None)
    assert record.flags == RecordFlags(0)
    assert "flags=" in repr(record)
    assert record == Record(flags=RecordFlags(0), kind=1, payload=None)
    assert record != Record(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data")
    with pytest.raises(TypeError) as excinfo:
        Record(kind=1, payload=None)  # type: ignore[call-arg]
    assert "flags" in str(excinfo.value)
