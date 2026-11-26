"""Validation consistency: one ``validate_model`` on all three paths.

Construction, encoding, and decoding must agree: a value that is
invalid on one path is invalid on all three. Encoding revalidates
(models are mutable), so mutating a valid instance and then
encoding it raises ``ValidationError`` instead of writing invalid
bytes.
"""

import io
import zlib
from datetime import UTC, datetime
from typing import Annotated

import pytest

from binal import (
    CRC32,
    Array,
    BinaryModel,
    Checksum,
    Codec,
    Exact,
    LengthOf,
    Prefixed,
    Range,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
)
from binal._internal.buffer import Writer
from binal._internal.encoder import encode_into
from binal.errors import DecodeError, SchemaError, ValidationError


class Interval(BinaryModel):
    """start <= end, enforced by the model-level hook."""

    start: UInt16
    end: UInt16

    def __binal_validate__(self) -> None:
        if self.start > self.end:
            raise ValidationError("start<=end", path="Interval")


def test_interval_mutation_encode_raises():
    interval = Interval(start=10, end=20)
    assert interval.encode() == b"\x00\x0a\x00\x14"
    interval.end = 5
    with pytest.raises(ValidationError):
        interval.encode()


def test_interval_construction_still_validates():
    with pytest.raises(ValidationError):
        Interval(start=20, end=10)


class Inner(BinaryModel):
    x: Annotated[UInt8, Range(0, 10)]


class Outer(BinaryModel):
    inner: Inner
    y: UInt8


def test_nested_mutation_encode_raises():
    outer = Outer(inner=Inner(x=5), y=0)
    assert outer.encode() == b"\x05\x00"
    outer.inner.x = 99
    with pytest.raises(ValidationError):
        outer.encode()


def test_nested_mutation_construction_defers_to_encode():
    # Construction trusts a nested model that was validated by its
    # own construction (the _binal_validated marker); a nested model
    # mutated afterwards is caught at encode time, which is the
    # enforcement point for mutable models.
    inner = Inner(x=5)
    inner.x = 99
    outer = Outer(inner=inner, y=0)
    with pytest.raises(ValidationError):
        outer.encode()


class TimestampCodec(Codec[datetime, int]):
    storage = UInt64

    def encode(self, value: datetime) -> int:
        return int(value.timestamp())

    def decode(self, value: int) -> datetime:
        return datetime.fromtimestamp(value, tz=UTC)


Timestamp = Annotated[datetime, TimestampCodec()]


class Event(BinaryModel):
    id: UInt32
    timestamp: Timestamp


def test_codec_field_wrong_type_construction():
    with pytest.raises(ValidationError):
        Event(id=1, timestamp=12345)
    event = Event(id=1, timestamp=datetime(2026, 1, 1, tzinfo=UTC))
    assert Event.decode(event.encode()) == event
    event.timestamp = "not a datetime"
    with pytest.raises(ValidationError):
        event.encode()


class SmallCodec(Codec[int, int]):
    storage = Annotated[int, UInt8, Range(0, 10)]

    def encode(self, value: int) -> int:
        return value

    def decode(self, value: int) -> int:
        return value


class Coded(BinaryModel):
    x: Annotated[int, SmallCodec()]


def test_codec_storage_range_on_all_paths():
    assert Coded(x=5).encode() == b"\x05"
    with pytest.raises(ValidationError):
        Coded(x=50)
    with pytest.raises(ValidationError):
        Coded.decode(b"\x32")
    coded = Coded(x=5)
    coded.x = 50
    with pytest.raises(ValidationError):
        coded.encode()


class LE(BinaryModel):
    xs: Annotated[list[Annotated[UInt8, Range(0, 10)]], Array(count_prefix=UInt8)]


def test_list_element_range_on_all_three_paths():
    with pytest.raises(ValidationError):
        LE(xs=[100])
    with pytest.raises(ValidationError):
        LE.decode(b"\x01\x64")
    good = LE(xs=[1, 10])
    assert LE.decode(good.encode()) == good
    bad = LE(xs=[5])
    bad.xs = [100]
    with pytest.raises(ValidationError):
        bad.encode()


class Capped(BinaryModel):
    v: Annotated[UInt8, Range(0, 10)]

    def __binal_validate__(self) -> None:
        if self.v > 5:
            raise ValidationError("v must be <= 5", path="Capped")


def test_field_error_precedes_model_error():
    with pytest.raises(ValidationError) as excinfo:
        Capped(v=99)
    assert "Capped.v" in str(excinfo.value)
    assert "v must be <= 5" not in str(excinfo.value)
    capped = Capped(v=5)
    capped.v = 7
    with pytest.raises(ValidationError) as excinfo:
        capped.encode()
    assert "v must be <= 5" in str(excinfo.value)


class Guarded(BinaryModel):
    data: Annotated[bytes, Prefixed(UInt16)]
    cks: Annotated[UInt32, Checksum(CRC32, fields=("data",))]

    def __binal_validate__(self) -> None:
        if self.data == b"evil":
            raise ValidationError("evil data", path="Guarded")


def _encode_guarded(data: bytes) -> bytes:
    body = len(data).to_bytes(2, "big") + data
    return body + (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")


def test_checksum_error_precedes_model_error():
    assert Guarded(data=b"ok").encode() == _encode_guarded(b"ok")
    # Correct checksum, but the model hook fails: ValidationError.
    with pytest.raises(ValidationError):
        Guarded.decode(_encode_guarded(b"evil"))
    # Corrupt checksum and a hook failure: the checksum (DecodeError)
    # wins, so the wire error is not reported as a semantic error.
    bad = bytearray(_encode_guarded(b"evil"))
    bad[-1] ^= 0xFF
    with pytest.raises(DecodeError) as excinfo:
        Guarded.decode(bytes(bad))
    assert "Checksum mismatch" in str(excinfo.value)


def test_validation_error_paths_and_offsets():
    # Construction: full dotted path, no wire offset.
    with pytest.raises(ValidationError) as excinfo:
        LE(xs=[100])
    assert excinfo.value.path == "LE.xs[0]"
    assert excinfo.value.offset is None

    # Decode: nested model path, offset of the failing field.
    with pytest.raises(ValidationError) as excinfo:
        Outer.decode(b"\x63\x00")
    assert excinfo.value.path == "Outer.inner.x"
    assert excinfo.value.offset == 0
    with pytest.raises(ValidationError) as excinfo:
        LE.decode(b"\x01\x64")
    assert excinfo.value.path == "LE.xs[0]"
    assert excinfo.value.offset == 1

    # Encode: the same paths and offsets as decode.
    outer = Outer(inner=Inner(x=5), y=0)
    outer.inner.x = 99
    with pytest.raises(ValidationError) as excinfo:
        outer.encode()
    assert excinfo.value.path == "Outer.inner.x"
    assert excinfo.value.offset == 0
    le = LE(xs=[5])
    le.xs = [100]
    with pytest.raises(ValidationError) as excinfo:
        le.encode()
    assert excinfo.value.path == "LE.xs[0]"
    assert excinfo.value.offset == 1

    # Construction of a nested model built without __init__ (no
    # _binal_validated marker) validates the nested model too.
    inner = object.__new__(Inner)
    inner.x = 99
    with pytest.raises(ValidationError) as excinfo:
        Outer(inner=inner, y=0)
    assert excinfo.value.path == "Outer.inner.x"
    assert excinfo.value.offset is None


def test_failed_encode_writes_nothing():
    interval = Interval(start=10, end=20)
    interval.end = 5
    writer = Writer()
    with pytest.raises(ValidationError):
        encode_into(interval, writer, "big", "Interval")
    assert bytes(writer.data) == b""

    stream = io.BytesIO()
    with pytest.raises(ValidationError):
        interval.write(stream)
    assert stream.getvalue() == b""

    with pytest.raises(ValidationError):
        interval.encode()

    # A field failure, not just a model-hook failure, also writes
    # nothing: revalidation runs before the first byte.
    le = LE(xs=[5])
    le.xs = [100]
    writer = Writer()
    with pytest.raises(ValidationError):
        encode_into(le, writer, "big", "LE")
    assert bytes(writer.data) == b""


class Point(BinaryModel):
    v: UInt8
    xs: Annotated[list[UInt8], Array(count=2)]


class Blob(BinaryModel):
    data: Annotated[bytes, Exact(2)]


def test_hash_consistent_with_eq():
    a = Point(v=1, xs=[1, 2])
    b = Point(v=1, xs=[1, 2])
    c = Point(v=2, xs=[1, 2])
    assert a == b
    assert hash(a) == hash(b)
    assert a != c
    assert len({a, b}) == 1
    by_point = {a: "first"}
    assert by_point[b] == "first"
    # List fields hash via tuple conversion.
    a.xs = [3, 4]
    assert hash(a) != hash(b)
    assert a not in {b}
    # Bytearray values hash as their bytes.
    blob = Blob(data=bytearray(b"ab"))
    assert blob == Blob(data=b"ab")
    assert hash(blob) == hash(Blob(data=b"ab"))
    assert len({blob, Blob(data=b"ab")}) == 1


def test_dangling_sized_and_array_are_schema_errors():
    with pytest.raises(SchemaError):

        class BadSized(BinaryModel):
            n: UInt8
            x: Annotated[UInt8, Sized("n")]

    with pytest.raises(SchemaError):

        class BadArray(BinaryModel):
            x: Annotated[UInt8, Array(2)]

    with pytest.raises(SchemaError):

        class BadArrayBytes(BinaryModel):
            x: Annotated[bytes, Exact(2), Array(2)]

    with pytest.raises(SchemaError):

        class BadSizedCodec(BinaryModel):
            n: UInt8
            x: Annotated[int, SmallCodec(), Sized("n")]

    # Framing markers on framed fields still compile.
    class Good(BinaryModel):
        n: UInt8
        payload: Annotated[bytes, Sized("n")]

    assert Good(n=2, payload=b"ab").encode() == b"\x02ab"


class SizedPacket(BinaryModel):
    length: Annotated[UInt8, LengthOf("data")]
    data: Annotated[bytes, Prefixed(UInt16)]


def test_derived_length_mismatch_on_encode():
    packet = SizedPacket(data=b"ab")
    assert packet.length == 2
    packet.data = b"abcd"
    with pytest.raises(ValidationError) as excinfo:
        packet.encode()
    assert "SizedPacket.length" in str(excinfo.value)
    # Restoring the target restores encodability.
    packet.data = b"ab"
    assert packet.encode() == SizedPacket(data=b"ab").encode()
    # Setting the derived field itself to a wrong value also fails.
    packet.length = 99
    with pytest.raises(ValidationError):
        packet.encode()


class Rng(BinaryModel):
    lo: UInt8
    hi: UInt8

    def __binal_validate__(self) -> None:
        if self.lo > self.hi:
            raise ValidationError("lo must be <= hi", path="Rng")


def test_decode_partial_adjusts_validation_error_offset():
    with pytest.raises(ValidationError) as excinfo:
        Rng.decode_partial(b"xxx\x05\x03", offset=3)
    assert excinfo.value.offset == 3
    with pytest.raises(ValidationError) as excinfo:
        LE.decode_partial(b"xx\x01\x64", offset=2)
    assert excinfo.value.path == "LE.xs[0]"
    assert excinfo.value.offset == 3
