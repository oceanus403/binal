"""Offset/pointer fields (P2)."""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    Offset,
    Prefixed,
    Sized,
    UInt8,
    UInt16,
)
from binal.errors import DecodeError, SchemaError


class Pkt(BinaryModel):
    version: UInt8
    payload_off: Annotated[UInt16, Offset("payload")] = field(init=False)
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_offset_absolute_from_start():
    p = Pkt(version=1, payload=b"Hello")
    enc = p.encode()
    # version(1) + off(2) = 3; the payload field starts at byte 3.
    assert enc == bytes.fromhex("010003000548656c6c6f")
    assert Pkt.decode(enc) == p


class PktSelf(BinaryModel):
    version: UInt8
    payload_off: Annotated[UInt16, Offset("payload", base="self")] = field(init=False)
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_offset_relative_to_self():
    p = PktSelf(version=1, payload=b"Hello")
    enc = p.encode()
    # payload at 3, offset field at 1 -> 3 - 1 = 2.
    assert enc == bytes.fromhex("010002000548656c6c6f")
    assert PktSelf.decode(enc) == p


class Gap(BinaryModel):
    off: Annotated[UInt16, Offset("data")] = field(init=False)
    gap: Annotated[bytes, Sized(3)]
    data: Annotated[bytes, Sized(2)]


def test_offset_round_trip_sequential():
    g = Gap(gap=b"XYZ", data=b"AB")
    enc = g.encode()
    assert enc == bytes.fromhex("000558595a4142")
    assert Gap.decode(enc) == g


def test_offset_seeks_to_data_placed_ahead():
    # off=8, gap, 3 filler bytes, data at 8. The decoder seeks to the
    # data and the model's consumed bytes cover it.
    crafted = bytes.fromhex("000858595a0000004142")
    d = Gap.decode(crafted)
    assert d.gap == b"XYZ"
    assert d.data == b"AB"


def test_offset_out_of_range_rejected():
    enc = bytearray(Gap(gap=b"XYZ", data=b"AB").encode())
    enc[0] = 0xFF
    enc[1] = 0xFF
    with pytest.raises(DecodeError):
        Gap.decode(bytes(enc))


def test_offset_target_must_be_declared_after():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Sized(2)]
            off: Annotated[UInt16, Offset("data")] = field(init=False)


def test_offset_field_needs_an_integer_type():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            off: Annotated[bytes, Offset("data")] = field(init=False)
            data: Annotated[bytes, Sized(2)]


def test_offset_target_must_exist():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            off: Annotated[UInt16, Offset("nope")] = field(init=False)
            data: Annotated[bytes, Sized(2)]


def test_offset_is_derived_not_a_constructor_arg():
    with pytest.raises(TypeError):
        Pkt(version=1, payload_off=3, payload=b"Hi")  # type: ignore[call-arg]


def test_offset_decode_partial_reports_consumed():
    # The data lives at 8, so the record consumes all 10 bytes.
    crafted = bytes.fromhex("000858595a0000004142") + b"TAIL"
    inst, consumed = Gap.decode_partial(crafted)
    assert inst.data == b"AB"
    assert consumed == 10


class Back(BinaryModel):
    head: Annotated[bytes, Sized(4)]
    off: Annotated[UInt16, Offset("data")] = field(init=False)
    data: Annotated[bytes, Sized(4)]
    tail: UInt8


def test_offset_target_pointing_backwards():
    # The target re-reads bytes the sequential reader already passed
    # (head, at 0); the fields after the target still read from the
    # sequential position (byte 6), not from start + target size.
    wire = b"ABCD" + (0).to_bytes(2, "big") + b"\xee"
    m = Back.decode(wire)
    assert m.head == b"ABCD"
    assert m.data == b"ABCD"
    assert m.tail == 0xEE
    # Encoding lays the target out sequentially (at 6), so the
    # re-encoded bytes differ from the backward-pointing wire -- but
    # decoding the re-encoded form gives the same values.
    assert Back.decode(Back(head=b"ABCD", data=b"ABCD", tail=0xEE).encode()) == m


def test_offset_target_overlapping_sequential_position():
    # Target at 1 overlaps the already-read head (bytes 1-5); the
    # reader restores to the furthest consumed byte (5), and the
    # field after the target reads from the sequential position (6).
    wire = b"ABCD" + (1).to_bytes(2, "big") + b"\xee"
    m = Back.decode(wire)
    assert m.data == b"BCD\x00"
    assert m.tail == 0xEE
