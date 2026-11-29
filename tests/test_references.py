"""References and address spaces in models.

``Ref`` stores an address and makes the object there the field's
value; ``Space`` reads a nested model from its own (optionally
compressed) address space. TIFF, modelled here in Python, is checked
against what Pillow reports for the fixture.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import field
from pathlib import Path
from typing import Annotated, Any

import pytest

import binal
from binal import (
    Array,
    BinaryModel,
    Const,
    Context,
    CountOf,
    Follow,
    LengthOf,
    Prefixed,
    Ref,
    Reference,
    SchemaError,
    Sized,
    Space,
    UInt8,
    UInt16,
    UInt32,
    When,
)

FIXTURES = Path(__file__).parent.parent / "formats" / "fixtures"


class Node(BinaryModel):
    value: UInt8
    next: Annotated[Node | None, Ref(UInt8, null=0)]


class List(BinaryModel):
    head: Annotated[Node | None, Ref(UInt8, null=0)]


def test_objects_are_allocated_and_read_back() -> None:
    value = List(head=Node(value=5, next=Node(value=6, next=None)))
    data = value.encode()
    assert data == bytes([1, 5, 3, 6, 0])
    assert List.decode(data) == value
    assert List.decode(b"\x00") == List(head=None)


def test_a_document_keeps_cycles_and_identity() -> None:
    data = bytes([1, 10, 3, 20, 1])  # 1 -> 3 -> 1
    with pytest.raises(binal.DecodeError, match="cycle"):
        List.decode(data)
    doc = List.open(data)
    assert isinstance(doc.root, List)
    head = doc.root.head
    assert isinstance(head, Reference)
    first = doc[head]
    assert isinstance(first, Node) and first.value == 10
    second = doc[first.next]
    assert doc[second.next].value == 10
    assert second.next == head
    assert doc.encode() == data


def test_a_python_object_graph_with_a_cycle_has_no_plain_encoding() -> None:
    node = Node(value=1, next=None)
    node.next = node
    with pytest.raises(binal.EncodeError, match="contains itself"):
        List(head=node).encode()


def test_shared_objects_are_copies_unless_interned() -> None:
    class Pair(BinaryModel):
        a: Annotated[Node, Ref(UInt8)]
        b: Annotated[Node, Ref(UInt8)]

    class Interned(BinaryModel):
        a: Annotated[Node, Ref(UInt8, intern=True)]
        b: Annotated[Node, Ref(UInt8, intern=True)]

    shared = Node(value=7, next=None)
    # Equal values are distinct objects: two copies.
    assert Pair(a=shared, b=shared).encode() == bytes([2, 4, 7, 0, 7, 0])
    # Interned, equal objects are stored once.
    assert Interned(a=shared, b=Node(value=7, next=None)).encode() == bytes(
        [2, 2, 7, 0]
    )


class Page(BinaryModel):
    tag: UInt8
    body: Annotated[bytes, Sized(3)]


class Book(BinaryModel):
    page_size: UInt8
    first: Annotated[Page, Ref(UInt8, base="page_size", unit="page_size")]


def test_base_and_unit_place_objects_in_pages() -> None:
    # Page 1 of 4-byte pages after a 4-byte base: byte 8.
    data = bytes([4, 1]) + bytes(6) + bytes([9, 1, 2, 3])
    book = Book.decode(data)
    assert book.first == Page(tag=9, body=b"\x01\x02\x03")
    assert Book.open(data).encode() == data


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        (Annotated[Node, Ref(UInt8, null=0)], r"needs the field to be Node \| None"),
        (Annotated[Node | None, Ref(UInt8)], "needs the address that means none"),
        (Annotated[bytes, Ref(UInt8), Sized(lambda s: 1)], "not a callable"),
        (Annotated[Node, Ref(UInt8), Sized(2)], "Sized does not apply to a Ref"),
        (Annotated[Node, Ref(Annotated[int, binal.VarInt("uleb128")])], "whole-byte"),
        (Annotated[bytes, Space()], "Space applies to a nested BinaryModel"),
    ],
)
def test_invalid_references_are_schema_errors(annotation: Any, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        bad = type("Bad", (BinaryModel,), {"__annotations__": {"x": annotation}})
        bad.schema()


class Strings(BinaryModel, byte_order="big"):
    size: UInt8
    blob: Annotated[bytes, Ref(UInt8), Sized("size")]
    name: Annotated[str | None, Ref(UInt8, null=0), Prefixed(UInt8)]
    words: Annotated[list[UInt16], Ref(UInt8), Array(2)]


@pytest.mark.parametrize("name", ["hi", None])
def test_a_ref_points_to_bytes_strings_and_lists(name: str | None) -> None:
    value = Strings(size=3, blob=b"abc", name=name, words=[1, 2])
    data = value.encode()
    assert Strings.decode(data) == value
    assert Strings.open(data).encode() == data
    # The size is a parameter of the referenced type: no Python runs.
    assert binal.host_parts(Strings) == ()


def test_marker_arguments_are_checked() -> None:
    with pytest.raises(SchemaError, match="unit"):
        Ref(UInt8, unit=0)
    with pytest.raises(SchemaError, match="codec"):
        Space("gzip")  # type: ignore[arg-type]


# -- Spaces --------------------------------------------------------------


class Item(BinaryModel, byte_order="big"):
    name: Annotated[str, Prefixed(UInt8)]


class Inner(BinaryModel, byte_order="big"):
    count: Annotated[UInt8, CountOf("items")] = field(init=False)
    items: Annotated[list[Annotated[Item, Ref(UInt8)]], Array("count")]


class Archive(BinaryModel, byte_order="big"):
    size: Annotated[UInt16, LengthOf("body")] = field(init=False)
    body: Annotated[Inner, Space("zlib"), Sized("size")]


def test_a_compressed_space_has_its_own_addresses() -> None:
    archive = Archive(body=Inner(items=[Item(name="a"), Item(name="bc")]))
    data = archive.encode()
    inner = zlib.decompress(data[2:])
    # Addresses inside the space are relative to the decompressed bytes.
    assert inner == bytes([2, 3, 5, 1]) + b"a" + bytes([2]) + b"bc"
    assert Archive.decode(data) == archive
    assert Archive.open(data).encode() == data


class Link(BinaryModel, byte_order="big"):
    next: Annotated[Link | None, Ref(UInt8, null=0)]
    content: Annotated[bytes, Prefixed(UInt8)]


class Payload(BinaryModel, byte_order="big"):
    count: Annotated[UInt8, CountOf("items")] = field(init=False)
    items: Annotated[list[UInt16], Array("count")]


class Chained(BinaryModel, byte_order="big"):
    total: Annotated[UInt8, LengthOf("payload")] = field(init=False)
    head: Annotated[bytes, Sized(lambda s: min(s["total"], 3))] = field(init=False)
    chain: Annotated[Link | None, Ref(UInt8), When(lambda s: s["total"] > 3)] = field(
        init=False
    )
    payload: Annotated[
        Payload, Space(gather=("head", Follow("chain", "content", "next", 2)))
    ]


def test_a_gathered_space_fills_its_pieces_from_the_model() -> None:
    chained = Chained(payload=Payload(items=[0x0102, 0x0304, 0x0506]))
    data = chained.encode()
    # 7 payload bytes: 3 in `head`, then a chain of 2-byte pieces.
    assert data == bytes.fromhex("07 030102 05 0902 0304 00 02 0506")
    assert Chained.decode(data) == chained
    assert Chained.open(data).encode() == data
    assert chained.head == b"\x03\x01\x02"
    assert chained.chain == Link(Link(None, b"\x05\x06"), b"\x03\x04")
    # A payload that fits in `head` needs no chain.
    small = Chained(payload=Payload(items=[7]))
    assert small.encode() == bytes([3, 1, 0, 7])
    assert small.chain is None


def test_gather_pieces_are_earlier_fields() -> None:
    with pytest.raises(SchemaError, match="must be an earlier field"):

        class Later(BinaryModel):
            payload: Annotated[Payload, Space(gather=("head",))]
            head: Annotated[bytes, Sized(1)] = field(init=False)


# -- TIFF, in Python -----------------------------------------------------

UNIT = {3: 2, 8: 2, 4: 4, 9: 4, 11: 4, 5: 8, 10: 8, 12: 8}


def value_size(scope: Any) -> int:
    return scope["count"] * UNIT.get(scope["type"], 1)


class Blob(BinaryModel, byte_order="little"):
    type: Annotated[int, Context()]
    count: Annotated[int, Context()]
    data: Annotated[bytes, Sized(value_size)]


class Entry(BinaryModel, byte_order="little"):
    tag: UInt16
    type: UInt16
    count: UInt32
    inline: Annotated[bytes | None, Sized(4), When(lambda s: value_size(s) <= 4)] = None
    data: Annotated[
        Blob | None, Ref(UInt32, align=2), When(lambda s: value_size(s) > 4)
    ] = None


class Ifd(BinaryModel, byte_order="little"):
    count: Annotated[UInt16, CountOf("entries")] = field(init=False)
    entries: Annotated[list[Entry], Array("count")]
    next: Annotated[Ifd | None, Ref(UInt32, null=0, align=2)]


class Tiff(BinaryModel, byte_order="little"):
    order: Annotated[bytes, Const(b"II")] = field(init=False)
    magic: Annotated[UInt16, Const(42)] = field(init=False)
    ifd: Annotated[Ifd, Ref(UInt32, align=2)]


def tiff_fixture() -> tuple[bytes, dict[str, Any]]:
    data = (FIXTURES / "image.tiff").read_bytes()
    return data, json.loads((FIXTURES / "image.tiff.json").read_text())


def test_tiff_decodes_to_what_pillow_reports() -> None:
    data, expected = tiff_fixture()
    tiff, _ = Tiff.decode_partial(data)
    entries = {e.tag: e for e in tiff.ifd.entries}
    assert set(map(str, entries)) == set(expected["tag_counts"])
    for tag, entry in entries.items():
        if entry.type != 2:  # Pillow counts ASCII values as one string
            assert entry.count == expected["tag_counts"][str(tag)]
    width = int.from_bytes(entries[256].inline or b"", "little")
    assert width == expected["width"]
    description = entries[270].data
    assert description is not None
    assert description.data.rstrip(b"\0").decode() == expected["description"]
    assert tiff.ifd.next is None


def test_tiff_opens_lazily_and_reencodes_losslessly() -> None:
    data, expected = tiff_fixture()
    doc = Tiff.open(data)
    ifd = doc[doc.root.ifd]
    assert isinstance(ifd, Ifd)
    description = next(e for e in ifd.entries if e.tag == 270)
    assert isinstance(description.data, Reference)
    assert doc[description.data].data.rstrip(b"\0").decode() == expected["description"]
    assert doc.encode() == data


def test_tiff_with_context_is_not_portable_and_says_why() -> None:
    kinds = {(p.path, p.kind) for p in binal.host_parts(Tiff)}
    assert ("Blob.type", "context") in kinds
    assert ("Entry.inline", "function") in kinds
    with pytest.raises(binal.NotPortableError):
        binal.export_schema(Tiff)


def test_a_portable_reference_model_exports_its_schema() -> None:
    source = binal.export_schema(List).to_source()
    assert "head: ref(u8, null 0) Node," in source
    assert "next: ref(u8, null 0) Node," in source
