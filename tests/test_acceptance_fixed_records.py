"""Acceptance: fixed-layout record file (audit SS11a).

A sensor log: a fixed-size header followed by fixed-size records.
Every record is 16 bytes, so the file is random-access by arithmetic
as well as by ``read_at``.

Evaluation: 2 models, ~15 lines. The manual equivalent is a
``struct`` format string plus an unpack loop (~10 lines) -- shorter
to write once, but with no names, no types, and no validation: a
short read silently yields a partial tuple, and a field added in the
middle shifts every later offset by hand. The models type-check
under Pyright (same shapes as the consumer-typing fixtures), the
wire bytes are pinned by a hand-computed vector, no manual binary
operations survive (the oracle uses ``struct`` only to compute the
expected bytes in the test), and a truncated file fails loudly.
"""

from __future__ import annotations

import struct
from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    BinaryReader,
    Const,
    Float32,
    UInt8,
    UInt16,
    UInt64,
)
from binal.errors import BinalError


class Header(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"SLOG")] = field(init=False)
    version: UInt8
    count: UInt16


class Record(BinaryModel, byte_order="big"):
    timestamp: UInt64
    temperature: Float32
    humidity: UInt8
    status: UInt8
    pressure: UInt16


def test_record_is_fixed_size() -> None:
    assert Record.fixed_size() == 16
    assert Header.fixed_size() == 7


def test_known_vector() -> None:
    record = Record(
        timestamp=1_700_000_000, temperature=21.5, humidity=55, status=3, pressure=1013
    )
    # Oracle: the same record packed by hand.
    expected = struct.pack(">QfBBH", 1_700_000_000, 21.5, 55, 3, 1013)
    assert record.encode() == expected
    assert Record.decode(expected) == record


def test_file_round_trip_via_read_at(tmp_path) -> None:
    records = [
        Record(
            timestamp=1_700_000_000 + i,
            temperature=20.0 + i,
            humidity=50 + i,
            status=i,
            pressure=1000 + i,
        )
        for i in range(5)
    ]
    data = Header(version=1, count=5).encode() + b"".join(r.encode() for r in records)
    path = tmp_path / "log.bin"
    path.write_bytes(data)
    with BinaryReader.open(path) as reader:
        header = reader.read_at(Header, 0, 7)
        assert (header.version, header.count) == (1, 5)
        for i, want in enumerate(records):
            assert reader.read_at(Record, offset=7 + 16 * i, size=16) == want
        # decode_partial at a computed offset agrees.
        got, consumed = Record.decode_partial(data, 7 + 16 * 2)
        assert (got, consumed) == (records[2], 16)


def test_malformed() -> None:
    records = [Record(timestamp=1, temperature=1.0, humidity=1, status=0, pressure=1)]
    data = Header(version=1, count=1).encode() + records[0].encode()
    with pytest.raises(BinalError):
        Header.decode(b"XLOG\x01\x00\x01")
    with pytest.raises(BinalError):
        Record.decode(data[7:-1])  # truncated record
    with pytest.raises(BinalError):
        Record.decode(data[7:] + b"\x00")  # trailing byte
    # Header claims 2 records but the file holds 1.
    data2 = Header(version=1, count=2).encode() + records[0].encode()
    with pytest.raises(BinalError):
        Record.decode_partial(data2, 7 + 16)
