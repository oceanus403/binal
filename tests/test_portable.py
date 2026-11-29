"""Portable schema export: a model's format for any language.

The exported schema is checked against the model itself: run on its
own, with no Python classes or host, it must decode the model's bytes
to the model's values and encode them back to the same bytes.
"""

from __future__ import annotations

import enum
import json
import uuid
from dataclasses import field
from typing import Annotated, Any

import pytest

import binal
from binal import (
    UUID,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Bool1,
    Const,
    CountOf,
    Custom,
    Float32,
    Int16,
    LengthOf,
    NotPortableError,
    Prefixed,
    Range,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    When,
    _native,
    export_schema,
    host_parts,
)


class Kind(enum.IntEnum):
    DATA = 1
    PING = 2


class Point(BinaryModel, byte_order="big"):
    x: Int16
    y: Int16


class Flags(BitModel):
    ready: Bool1
    error: Bool1
    level: Annotated[int, Bits(6)]


class Message(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"MSG")] = field(init=False)
    kind: Annotated[Kind, UInt8]
    flags: Flags
    count: Annotated[UInt8, CountOf("points")] = field(init=False)
    points: Annotated[list[Point], Array("count")]
    size: Annotated[UInt16, LengthOf("payload")] = field(init=False)
    payload: Annotated[bytes, Sized("size")]
    name: Annotated[str, Prefixed(UInt8)]
    level: Annotated[UInt8, Range(0, 10)]
    ratio: Float32
    extra: Annotated[UInt32 | None, When("kind", equals=Kind.DATA)] = None


def plain(value: Any) -> Any:
    """A model value as the schema alone decodes it: structs are dicts,
    enum members their names."""
    if isinstance(value, BinaryModel):
        names = [f.name for f in type(value).schema().fields]
        return {
            name: plain(getattr(value, name))
            for name in names
            if getattr(value, name) is not None
        }
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def without_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [without_none(v) for v in value]
    return value


def message(**changes: Any) -> Message:
    values: dict[str, Any] = {
        "kind": Kind.DATA,
        "flags": Flags(ready=True, error=False, level=3),
        "points": [],
        "payload": b"",
        "name": "",
        "level": 0,
        "ratio": 0.5,
        "extra": 0,
    }
    values.update(changes)
    return Message(**values)


MESSAGES = [
    message(
        points=[Point(x=1, y=-2), Point(x=3, y=4)], payload=b"abc", name="hi", extra=7
    ),
    message(kind=Kind.PING, level=10, extra=None),
    message(name="ünïcode", payload=bytes(range(40))),
]


@pytest.mark.parametrize("message", MESSAGES)
def test_the_exported_schema_means_what_the_model_means(message: Message) -> None:
    schema = export_schema(Message)
    assert schema.stored == ()
    alone = _native.Format.from_json(schema.to_json())
    assert alone.host_parts() == []
    data = message.encode()
    decoded = alone.decode(schema.root, data)
    assert without_none(decoded) == plain(message)
    assert alone.encode(schema.root, decoded) == data


def test_exported_checks_are_enforced_by_the_schema_alone() -> None:
    schema = export_schema(Message)
    alone = _native.Format.from_json(schema.to_json())
    data = bytearray(message(level=3, extra=1).encode())
    data[-9] = 11  # level, out of Range(0, 10)
    with pytest.raises(binal.DecodeError, match="Check failed"):
        alone.decode(schema.root, bytes(data))


def test_the_schema_prints_as_binal_text_that_compiles() -> None:
    schema = export_schema(Message)
    source = schema.to_source()
    assert "where" in source and "host(" not in source
    assert _native.Format(source).to_json() == schema.to_json()
    assert json.loads(schema.to_json(indent=2)) == json.loads(schema.to_json())


class Tagged(BinaryModel, byte_order="little"):
    ident: UUID
    count: UInt8


def test_a_conversion_keeps_its_storage_type_and_is_listed() -> None:
    schema = export_schema(Tagged)
    assert [(p.path, p.kind) for p in schema.stored] == [("Tagged.ident", "conversion")]
    alone = _native.Format.from_json(schema.to_json())
    value = Tagged(ident=uuid.UUID(int=5), count=2)
    decoded = alone.decode(schema.root, value.encode())
    assert decoded == {"ident": uuid.UUID(int=5).bytes_le, "count": 2}


def test_conversions_can_be_refused() -> None:
    with pytest.raises(NotPortableError) as info:
        export_schema(Tagged, conversions="refuse")
    assert [p.kind for p in info.value.parts] == ["conversion"]
    with pytest.raises(ValueError, match="conversions"):
        export_schema(Tagged, conversions="drop")  # type: ignore[arg-type]


class Dynamic(BinaryModel, byte_order="big"):
    n: UInt8
    body: Annotated[bytes, Sized(lambda s: s["n"] * 2)]
    tail: Annotated[UInt8 | None, When(lambda s: s["n"] > 1)] = None
    odd: Annotated[UInt8, Custom(lambda v: v % 2 == 1, "odd")] = 1


def test_every_part_without_a_portable_form_is_listed_at_once() -> None:
    parts = host_parts(Dynamic)
    assert [(p.path, p.kind) for p in parts] == [
        ("Dynamic.body", "function"),
        ("Dynamic.tail", "function"),
        ("Dynamic.odd", "check"),
    ]
    with pytest.raises(NotPortableError) as info:
        export_schema(Dynamic)
    assert info.value.parts == parts
    message = str(info.value)
    assert "Dynamic.body" in message and "Dynamic.odd" in message


def test_a_portable_model_has_no_host_parts() -> None:
    assert host_parts(Message) == ()
    assert host_parts(Point) == ()
