"""Formats and documents: schemas run with plain values, and files
whose references keep their identity.

Reference identity is not value equality: two references are equal
exactly when they name the same object.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pytest

import binal
from binal import BinaryModel, Document, Format, Prefixed, Reference, UInt8, UInt16

FORMATS = Path(__file__).parent.parent / "formats"
FIXTURES = FORMATS / "fixtures"

LIST = """
struct List { head: ref(u8, null 0) Node }
struct Node { value: u8, next: ref(u8, null 0) Node }
"""


def tiff() -> tuple[Format, bytes, dict[str, object]]:
    data = (FIXTURES / "image.tiff").read_bytes()
    expected = json.loads((FIXTURES / "image.tiff.json").read_text())
    return Format.load(FORMATS / "tiff.binal"), data, expected


def test_a_document_reads_objects_when_asked_and_encodes_losslessly() -> None:
    fmt, data, expected = tiff()
    doc = fmt.open("Tiff", data)
    ifd = doc.root["ifd"]
    assert isinstance(ifd, Reference)
    assert ifd.document is doc
    entries = doc[ifd]["entries"]
    tags = {e["tag"]: e for e in entries}
    assert set(map(str, tags)) == set(expected["tag_counts"])  # type: ignore[arg-type]
    description = tags[270]["data"]
    assert isinstance(description, Reference)
    assert doc[description].rstrip(b"\0").decode() == expected["description"]
    type_name, space, address, size = doc.location(description)
    assert (type_name, space) == ("Data", 0)
    assert data[address : address + size] == doc[description]
    assert doc.encode() == data


def test_an_edited_object_is_relocated_and_every_reference_follows() -> None:
    fmt, data, _ = tiff()
    doc = fmt.open("Tiff", data)
    ifd = doc.root["ifd"]
    entries = doc[ifd]["entries"]
    description = next(e for e in entries if e["tag"] == 270)
    text = b"a much longer description than the original one\0"
    description["count"] = len(text)
    description.pop("data")
    description["data"] = text  # a plain value where a reference goes: a new object
    doc[ifd] = {"entries": entries, "next": doc[ifd]["next"]}
    edited = doc.encode()
    again = fmt.open("Tiff", edited)
    tags = {e["tag"]: e for e in again[again.root["ifd"]]["entries"]}
    assert again[tags[270]["data"]] == text
    # The grown object no longer fits where it was: it is appended, and
    # every other entry reads as before.
    assert len(edited) > len(data)
    before = {e["tag"]: e for e in fmt.decode_prefix("Tiff", data)[0]["ifd"]["entries"]}
    after = {
        e["tag"]: e for e in fmt.decode_prefix("Tiff", edited)[0]["ifd"]["entries"]
    }
    assert {t: e for t, e in after.items() if t != 270} == {
        t: e for t, e in before.items() if t != 270
    }


def test_references_are_equal_when_they_name_the_same_object() -> None:
    fmt = Format(LIST)
    # A cycle: node at 1 -> node at 3 -> node at 1.
    data = bytes([1, 10, 3, 20, 1])
    doc = fmt.open("List", data)
    head = doc.root["head"]
    second = doc[head]["next"]
    back = doc[second]["next"]
    assert back == head and doc.same(back, head)
    assert hash(back) == hash(head)
    assert back != second
    assert {head, second, back} == {head, second}
    assert [doc[r]["value"] for r, _ in doc.objects()] == [10, 20]
    # A cycle has no plain value; decode says so and points to documents.
    with pytest.raises(binal.DecodeError, match="cycle"):
        fmt.decode("List", data)
    assert doc.encode() == data


def test_equal_values_at_two_addresses_are_two_objects() -> None:
    fmt = Format(
        "struct Pair { a: ref(u8) Leaf, b: ref(u8) Leaf } struct Leaf { v: u8 }"
    )
    doc = fmt.open("Pair", bytes([2, 3, 7, 7]))
    a, b = doc.root["a"], doc.root["b"]
    assert doc[a] == doc[b] == {"v": 7}
    assert a != b and not doc.same(a, b)
    # Editing one object leaves the other alone.
    doc[a] = {"v": 8}
    assert doc[b] == {"v": 7}
    assert doc.encode() == bytes([2, 3, 8, 7])


def test_a_reference_belongs_to_its_document() -> None:
    fmt = Format(LIST)
    one = fmt.open("List", bytes([1, 10, 0]))
    two = fmt.open("List", bytes([1, 10, 0]))
    foreign = two.root["head"]
    assert one.root["head"] != foreign
    with pytest.raises(ValueError, match="another document"):
        one[foreign]
    with pytest.raises(TypeError, match="document it belongs to"):
        one.root = {"head": foreign}


def test_new_objects_are_allocated() -> None:
    fmt = Format(LIST)
    doc = fmt.open("List", bytes([0]))
    assert doc.root == {"head": None}
    doc.root = {"head": {"value": 5, "next": {"value": 6, "next": None}}}
    encoded = doc.encode()
    assert fmt.decode("List", encoded) == {
        "head": {"value": 5, "next": {"value": 6, "next": None}}
    }


def test_a_failed_object_read_is_reported_every_time() -> None:
    doc = Format(LIST).open("List", bytes([9]))
    head = doc.root["head"]
    for _ in range(2):
        with pytest.raises(binal.DecodeError, match="past the end"):
            doc[head]
    with pytest.raises(binal.DecodeError):
        doc.resolve_all()


def test_formats_load_text_and_json_and_refuse_host_parts(tmp_path: Path) -> None:
    fmt = Format("struct P { n: u8, body: bytes size n }")
    assert fmt.types == ("P",)
    assert fmt.decode("P", b"\x02hi") == {"n": 2, "body": b"hi"}
    assert fmt.encode("P", {"body": b"hey", "n": 3}) == b"\x03hey"
    assert fmt.decode_prefix("P", b"\x01xrest") == ({"n": 1, "body": b"x"}, 2)
    path = tmp_path / "p.json"
    path.write_text(fmt.to_json())
    assert Format.load(path).to_source() == fmt.to_source()
    with pytest.raises(binal.SchemaError, match=r"host .*P\.id"):
        Format("struct P { id: host(0, bytes size 16) }")


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_a_models_portable_schema_runs_as_a_format() -> None:
    fmt = binal.export_schema(Packet).format()
    data = Packet(version=2, payload=b"xyz").encode()
    assert fmt.decode("Packet", data) == {"version": 2, "payload": b"xyz"}
    doc: Document = fmt.open("Packet", data)
    assert doc.encode() == data
