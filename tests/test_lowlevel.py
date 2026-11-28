"""P4: public low-level binary I/O (BinaryReader/BinaryWriter)."""

import pytest

from binal import BinaryReader, BinaryWriter
from binal.errors import DecodeError


def test_low_level_round_trip():
    w = BinaryWriter()
    w.write_int(0x1234, 16, False, "big")
    w.write_int(-5, 8, True, "little")
    w.write_float(1.5, "binary32", "little")
    w.write_varint(300, "uleb128", False)
    w.write_bits(0b101, 3)
    w.write_bits(0b11, 2)
    w.write_bytes(b"AB")
    data = w.bytes()

    r = BinaryReader(data)
    assert r.read_int(16, False, "big") == 0x1234
    assert r.read_int(8, True, "little") == -5
    assert r.read_float("binary32", "little") == 1.5
    assert r.read_varint("uleb128", False) == 300
    assert r.read_bits(3) == 0b101
    assert r.read_bits(2) == 0b11
    assert r.read_bytes(2) == b"AB"
    assert r.at_eof()


def test_low_level_truncation_rejected():
    with pytest.raises(DecodeError):
        BinaryReader(b"\x01").read_int(16, False, "big")


def test_low_level_seek():
    r = BinaryReader(b"\x00\x01\x02\x03")
    r.seek(2)
    assert r.read_bytes(2) == b"\x02\x03"
    assert r.remaining() == 0


def test_low_level_seek_out_of_range():
    r = BinaryReader(b"\x00\x01")
    with pytest.raises(DecodeError):
        r.seek(5)


def test_low_level_tell_counts_partial_byte():
    w = BinaryWriter()
    w.write_bits(0b101, 3)
    assert w.tell() == 1
    assert w.tell_bits() == 3
    w.flush_bits()
    assert w.tell() == 1
    assert w.bytes() == bytes([0b10100000])
