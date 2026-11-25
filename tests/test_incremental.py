"""Partial decoding and incremental parsing (P2)."""

from typing import Annotated

import pytest

from binal import BinaryModel, Prefixed, UInt8, UInt16
from binal.errors import DecodeError


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_decode_partial_returns_consumed():
    p1 = Packet(version=1, payload=b"Hello")
    p2 = Packet(version=2, payload=b"World!")
    data = b"\xff\xff" + p1.encode() + p2.encode()
    inst, consumed = Packet.decode_partial(data, offset=2)
    assert inst == p1
    assert consumed == len(p1.encode())
    inst2, consumed2 = Packet.decode_partial(data, offset=2 + consumed)
    assert inst2 == p2
    assert consumed2 == len(p2.encode())


def test_decode_partial_allows_trailing_data():
    p1 = Packet(version=1, payload=b"Hello")
    inst, consumed = Packet.decode_partial(p1.encode() + b"\x00\x00")
    assert inst == p1
    assert consumed == len(p1.encode())


def test_decode_partial_error_offset_is_relative_to_input():
    # The record starts at offset 5; the truncation is in its prefix.
    with pytest.raises(DecodeError) as exc_info:
        Packet.decode_partial(b"\x00" * 5 + b"\x01\x00", offset=5)
    assert exc_info.value.offset is not None
    assert exc_info.value.offset >= 5


def test_decode_partial_bad_offset():
    with pytest.raises(DecodeError):
        Packet.decode_partial(b"\x01\x00\x05Hello", offset=999)
    with pytest.raises(DecodeError):
        Packet.decode_partial(b"\x01\x00\x05Hello", offset=-1)


def test_decode_stays_strict():
    p1 = Packet(version=1, payload=b"Hello")
    p2 = Packet(version=2, payload=b"World!")
    with pytest.raises(DecodeError):
        Packet.decode(p1.encode() + p2.encode())


def test_incremental_parser_chunked():
    p1 = Packet(version=1, payload=b"Hello")
    p2 = Packet(version=2, payload=b"World!")
    parser = Packet.incremental_parser()
    assert parser.feed(p1.encode()[:4]) == []
    assert parser.feed(p1.encode()[4:] + p2.encode()[:3]) == [p1]
    assert parser.feed(p2.encode()[3:]) == [p2]
    assert parser.close() is None


def test_incremental_parser_one_byte_at_a_time():
    p1 = Packet(version=1, payload=b"Hello")
    parser = Packet.incremental_parser()
    out = []
    for byte in p1.encode():
        out += parser.feed(bytes([byte]))
    assert out == [p1]
    assert parser.close() is None


def test_incremental_parser_incomplete_vs_invalid():
    # Incomplete input is held silently; only a real error raises.
    p1 = Packet(version=1, payload=b"Hello")
    parser = Packet.incremental_parser()
    assert parser.feed(b"\x01\x00\x05Hel") == []
    assert parser.feed(b"lo") == [p1]
    assert parser.close() is None


def test_incremental_parser_close_on_truncated_raises():
    parser = Packet.incremental_parser()
    parser.feed(b"\x01\x00\x05He")
    with pytest.raises(DecodeError):
        parser.close()


def test_incremental_parser_feed_after_close_raises():
    parser = Packet.incremental_parser()
    parser.close()
    with pytest.raises(DecodeError):
        parser.feed(b"\x01")


class Greedy(BinaryModel):
    data: bytes


def test_incremental_parser_greedy_only_at_close():
    g = Greedy(data=b"abc")
    parser = Greedy.incremental_parser()
    assert parser.feed(b"ab") == []
    assert parser.feed(b"c") == []
    assert parser.close() == g


def test_incremental_parser_zero_progress_raises():
    class Empty(BinaryModel):
        pass

    parser = Empty.incremental_parser()
    with pytest.raises(DecodeError):
        parser.feed(b"\x01\x02\x03")
