"""Editing documents: checksums, nested spaces, and stored forms."""

import zlib
from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC32,
    ULEB128,
    BinaryModel,
    Checksum,
    Follow,
    Format,
    LengthOf,
    Prefixed,
    Ref,
    Sized,
    Space,
    UInt8,
    UInt16,
    UInt32,
    ValidationError,
    When,
)


class Blob(BinaryModel, byte_order="little"):
    data: Annotated[bytes, Prefixed(UInt16)]


class Signed(BinaryModel, byte_order="little"):
    payload: Annotated[Blob, Ref(UInt16)]
    crc: Annotated[UInt32, Checksum(CRC32, fields=("payload",))] = field(init=False)


def test_a_checksum_covers_the_address_a_reference_gets():
    data = Signed(payload=Blob(data=b"X")).encode()
    assert int.from_bytes(data[2:6], "little") == zlib.crc32(data[:2])
    assert Signed.decode(data).payload.data == b"X"

    doc = Signed.open(data + bytes(32))
    doc[doc.root.payload] = Blob(data=bytes(100))
    assert Signed.decode(doc.encode()).payload.data == bytes(100)


class Item(BinaryModel, byte_order="little"):
    name: Annotated[str, Prefixed(UInt8)]


class Index(BinaryModel, byte_order="little"):
    first: Annotated[Item, Ref(UInt16)]
    second: Annotated[Item, Ref(UInt16)]


class Page(BinaryModel, byte_order="little"):
    next: Annotated["Page | None", Ref(UInt16, null=0)]
    content: Annotated[bytes, Prefixed(UInt8)]


class Paged(BinaryModel, byte_order="little"):
    size: Annotated[UInt16, LengthOf("index")] = field(init=False)
    head: Annotated[bytes, Sized(lambda s: min(s["size"], 4))] = field(init=False)
    more: Annotated[Page | None, Ref(UInt16), When(lambda s: s["size"] > 4)] = field(
        init=False
    )
    index: Annotated[
        Index, Space(gather=("head", Follow("more", "content", "next", 8)))
    ]


def test_objects_inside_a_gathered_space_can_be_edited():
    data = Paged(index=Index(first=Item("alpha"), second=Item("beta"))).encode()
    doc = Paged.open(data)
    assert doc.encode() == data

    doc[doc.root.index.first] = Item("a much longer name")
    edited = Paged.decode(doc.encode())
    assert edited.index.first.name == "a much longer name"
    assert edited.index.second.name == "beta"


def test_a_shorter_gathered_value_leaves_nothing_of_its_old_end():
    fmt = Format("""
    struct Record { size: u8 = sizeof(text), head: bytes size size, text: space Text gather(head) }
    struct Text { value: str }
    """)
    doc = fmt.open("Record", b"\x05hello")
    doc.root = {"text": {"value": "hi"}}
    assert doc.encode()[:3] == b"\x02hi"


class Record(BinaryModel):
    tag: UInt8
    value: ULEB128
    tail: UInt8


def test_a_varint_longer_than_needed_keeps_its_form_until_its_value_changes():
    data = bytes.fromhex("07 8100 09")
    doc = Record.open(data)
    assert doc.encode() == data

    root = doc.root
    root.tag = 8
    doc.root = root
    assert doc.encode() == bytes.fromhex("08 8100 09")

    root.value = 2
    doc.root = root
    assert doc.encode()[:3] == bytes.fromhex("08 0209")


@pytest.mark.parametrize("length", ["u8 = sizeof(body)", "uleb128 = sizeof(body)"])
def test_a_length_counts_the_form_a_varint_keeps(length: str):
    fmt = Format(f"""
    struct Frame {{ length: {length}, body: Body size length, end: u8 }}
    struct Body {{ id: uleb128, n: u8 }}
    """)
    data = bytes.fromhex("03 8100 05 ff")
    doc = fmt.open("Frame", data)
    assert doc.encode() == data


def test_a_varint_length_prefix_keeps_its_form():
    fmt = Format("struct Frame { body: bytes prefix uleb128, end: u8 }")
    data = bytes.fromhex("8200 aabb ff")
    assert fmt.open("Frame", data).encode() == data


def test_references_inside_a_varint_prefixed_value():
    fmt = Format("""
    struct Frame { entry: Entry prefix uleb128 }
    struct Entry { n: u8, target: ref(u8) Target }
    struct Target { value: u16be }
    """)
    value = {"entry": {"n": 7, "target": {"value": 0x1234}}}
    data = fmt.encode("Frame", value)
    assert data == bytes.fromhex("02 07 03 1234")
    assert fmt.decode("Frame", data) == value
    doc = fmt.open("Frame", data)
    doc[doc.root["entry"]["target"]] = {"value": 0x5678}
    assert doc.encode() == bytes.fromhex("02 07 03 5678")


def test_an_argument_computed_from_bytes_inside_a_varint_prefixed_value():
    fmt = Format("""
    struct Frame { a: u32le, body: Body(crc32(bytesof(a))) prefix uleb128 }
    struct Body(key: int) { x: u32be = key }
    """)
    data = fmt.encode("Frame", {"a": 1, "body": {}})
    assert fmt.decode("Frame", data)["body"]["x"] == zlib.crc32(data[:4])


def test_editing_an_object_that_overlaps_another_keeps_the_others_value():
    # A string table that stores "bar" as the end of "foobar".
    fmt = Format("""
    struct Names { whole: ref(u8) Name, tail: ref(u8) Name }
    struct Name { text: str terminated 0 }
    """)
    data = b"\x02\x05foobar\x00"
    doc = fmt.open("Names", data)
    assert doc.encode() == data

    doc[doc.root["whole"]] = {"text": "foobaz"}
    names = fmt.decode("Names", doc.encode())
    assert names["whole"] == {"text": "foobaz"}
    assert names["tail"] == {"text": "bar"}


def test_an_object_that_overlaps_a_reference_stays_where_it_is():
    fmt = Format("""
    struct Root { a: ref(u8) Word, b: ref(u8) Word }
    struct Word { value: u16be }
    """)
    data = bytes([1, 3, 9, 5, 6])  # `a` is the bytes of `b` and the next one
    doc = fmt.open("Root", data)
    assert doc.encode() == data

    doc[doc.root["b"]] = {"value": 0x0102}
    assert doc.encode() == bytes([1, 3, 9, 1, 2])

    # Moving `b` would change the bytes `a` also covers.
    doc[doc.root["b"]] = {"value": 0x0102}
    doc.root = {"a": doc.root["a"], "b": {"value": 7}}
    with pytest.raises(ValidationError, match="shares bytes"):
        doc.encode()
