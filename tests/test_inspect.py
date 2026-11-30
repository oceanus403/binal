"""``Format.inspect``: where fields were read, and what decoding failed on."""

from __future__ import annotations

import pytest

from binal import DecodeError, Format, Limits

RECORDING = Format("""
struct Recording {
    byte_order little,
    magic: bytes size 4 = b"REC1",
    count: u8,
    flags: Flags,
    points: ref(u32) Points(count),
}
struct Flags { compressed: u1, level: u7 }
struct Points(n: int) { points: [Point; n], crc: u32 = crc32(bytesof(points)) }
struct Point { x: i16, y: i16 }
""")
DATA = RECORDING.encode(
    "Recording",
    {
        "count": 2,
        "flags": {"compressed": 1, "level": 5},
        "points": {"points": [{"x": 1, "y": 2}, {"x": -3, "y": 4}]},
    },
)


def test_fields_and_gaps() -> None:
    found = RECORDING.inspect("Recording", DATA + b"tail")
    assert found.error is None
    assert found.explanation is None
    by_path = {f.path: f for f in found.fields}
    assert by_path["magic"].value == b"REC1"
    assert by_path["points"].target == "<Points at 10>"
    point = by_path["<Points at 10>.points[1].x"]
    assert (point.start_bit, point.end_bit) == (14 * 8, 16 * 8)
    assert (point.type, point.value) == ("i16", -3)
    assert by_path["flags.compressed"].end_bit - by_path["flags"].start_bit <= 8
    assert found.gaps == ((0, len(DATA), len(DATA) + 4),)
    assert "(not described)" in str(found)


@pytest.mark.parametrize(
    ("data", "path", "span"),
    [
        (b"REC2" + DATA[4:], "magic", "bytes 0..4"),
        (DATA[:-1], "<Points at 10>.crc", "bytes 18..21"),
        (DATA[:-1] + b"\0", "<Points at 10>.crc", "bytes 18..22"),
        (DATA[:15], "<Points at 10>.points[1].x", "bytes 14..15"),
        (DATA[:4], "count", "byte 4"),
    ],
)
def test_failure(data: bytes, path: str, span: str) -> None:
    found = RECORDING.inspect("Recording", data)
    assert isinstance(found.error, DecodeError)
    with pytest.raises(DecodeError) as raised:
        RECORDING.decode("Recording", data)
    assert str(found.error) == str(raised.value)
    assert found.explanation is not None
    lines = [line.strip() for line in found.explanation.splitlines()]
    assert f"--> {path}" in lines
    assert span in lines
    assert found.explanation in str(found)


def test_failed_alternative_leaves_no_fields() -> None:
    fmt = Format("""
        struct S { v: either(A, B) }
        struct A { a: u8, magic: u8 where magic == 1 }
        struct B { b: bytes size 2 }
    """)
    found = fmt.inspect("S", b"\x00\x02")
    assert [f.path for f in found.fields] == ["v", "v.b"]
    assert found.error is None


def test_reference_out_of_range() -> None:
    data = DATA[:6] + b"\xff\xff\xff\xff"
    found = RECORDING.inspect("Recording", data)
    assert found.error is not None
    assert found.explanation is not None
    assert [f.path for f in found.fields if "." not in f.path][-1] == "points"


def test_number_of_fields_is_limited() -> None:
    fmt = Format("struct S { a: u8, b: u8, c: u8 }")
    limits = Limits(max_collection_size=2)
    found = fmt.inspect("S", b"123", limits=limits)
    assert [f.path for f in found.fields] == ["a", "b"]
    assert found.gaps == ()
    assert "(more fields follow)" in found.layout
