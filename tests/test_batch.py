"""Decoding and encoding sequences of records in one call."""

from dataclasses import field
from typing import Annotated, Any

import pytest

from binal import (
    Array,
    BinaryModel,
    CountOf,
    Custom,
    DecodeError,
    Format,
    Int16,
    UInt8,
    ValidationError,
)


class Point(BinaryModel, byte_order="big"):
    x: Int16
    y: Int16


class Polygon(BinaryModel, byte_order="big"):
    count: Annotated[UInt8, CountOf("points")] = field(init=False)
    points: Annotated[list[Point], Array("count")]


class Odd(BinaryModel):
    value: Annotated[UInt8, Custom(lambda v: v % 2 == 1, "odd")]


def test_records_round_trip_as_a_sequence():
    shapes = [Polygon([Point(1, 2)]), Polygon([]), Polygon([Point(3, 4), Point(5, 6)])]
    data = Polygon.encode_many(shapes)
    assert data == b"".join(s.encode() for s in shapes)
    assert Polygon.decode_many(data) == shapes
    assert Polygon.decode_many(b"") == []


def test_a_decode_failure_names_the_record_and_its_offset_in_the_input():
    data = Point.encode_many([Point(1, 2), Point(3, 4)]) + b"\x00\x05\x00"
    with pytest.raises(DecodeError) as info:
        Point.decode_many(data)
    assert info.value.path == "Point[2].y"
    assert info.value.offset == 10


def test_each_decoded_record_is_validated():
    with pytest.raises(ValidationError) as info:
        Odd.decode_many(b"\x01\x03\x04")
    assert info.value.path == "Odd[2].value"
    assert info.value.offset == 2


def test_each_encoded_record_is_validated():
    even = Odd(1)
    even.value = 2
    with pytest.raises(ValidationError) as info:
        Odd.encode_many([Odd(1), even])
    assert info.value.path == "Odd[1].value"


def test_encode_many_takes_only_instances_of_its_model():
    records: list[Any] = [Point(1, 2), Odd(1)]
    with pytest.raises(TypeError, match="record 1 is Odd"):
        Point.encode_many(records)


def test_formats_decode_and_encode_sequences_of_values():
    fmt = Format("struct S { a: u8, b: u16le }")
    values = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    data = fmt.encode_many("S", values)
    assert data == b"\x01\x02\x00\x03\x04\x00"
    assert fmt.decode_many("S", data) == values
    with pytest.raises(DecodeError) as info:
        fmt.decode_many("S", data[:-1])
    assert (info.value.path, info.value.offset) == ("[1].b", 4)


def test_a_sequence_of_records_of_no_bytes_is_an_error_not_a_loop():
    fmt = Format("struct Empty { }")
    assert fmt.decode_many("Empty", b"") == []
    with pytest.raises(DecodeError, match="no bytes"):
        fmt.decode_many("Empty", b"\x00")
