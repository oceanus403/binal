"""Acceptance: context-dependent records (audit SS11e).

A file header carries a protocol version; each record is decoded
with that version as external context, and the version selects the
record layout (a v1-only field vs a v2-only field, plus a
version-dependent payload size). The header is decoded first, then
records are decoded with ``version=header.version`` -- no globals,
no per-version model classes.

Evaluation: 2 models, ~25 lines. The manual equivalent is a version
branch around two different struct formats plus a dispatch table
(~25 lines) -- and every new version doubles the branch. The models
state the version condition once per field (``When`` over the
context) and the same record class serves all versions. No manual
binary operations survive in the record path. A missing version
fails before any byte is read; decoding with the wrong version
yields a detectably different record.
"""

from __future__ import annotations

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    Const,
    Context,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    When,
)
from binal.errors import BinalError, ValidationError


class FileHeader(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"VER1")] = field(init=False)
    version: UInt8
    count: UInt16


class Record(BinaryModel, byte_order="big"):
    version: Annotated[int, Context()]
    tag: UInt16
    # v1 carries a 16-bit sequence number; v2 carries a 32-bit one.
    seq16: Annotated[UInt16 | None, When(lambda v: v["version"] == 1)]
    seq32: Annotated[UInt32 | None, When(lambda v: v["version"] == 2)]
    # v2 payloads are 8 bytes, v1 payloads are 4.
    payload: Annotated[
        bytes,
        Sized(lambda v: 8 if v["version"] == 2 else 4),
    ]


def _v1_bytes() -> bytes:
    return bytes.fromhex("0001000701020304")


def _v2_bytes() -> bytes:
    return bytes.fromhex("0001000000070102030405060708")


def test_v1_known_vector() -> None:
    record = Record(version=1, tag=1, seq16=7, seq32=None, payload=b"\x01\x02\x03\x04")
    assert record.encode() == _v1_bytes()
    assert Record.decode(_v1_bytes(), context={"version": 1}) == record


def test_v2_known_vector() -> None:
    record = Record(
        version=2,
        tag=1,
        seq16=None,
        seq32=7,
        payload=b"\x01\x02\x03\x04\x05\x06\x07\x08",
    )
    assert record.encode() == _v2_bytes()
    assert Record.decode(_v2_bytes(), context={"version": 2}) == record


def test_file_round_trip() -> None:
    records = [
        Record(
            version=2,
            tag=1,
            seq16=None,
            seq32=7,
            payload=b"\x01\x02\x03\x04\x05\x06\x07\x08",
        ),
        Record(
            version=2,
            tag=2,
            seq16=None,
            seq32=8,
            payload=b"\x08\x07\x06\x05\x04\x03\x02\x01",
        ),
    ]
    data = FileHeader(version=2, count=2).encode() + b"".join(
        r.encode() for r in records
    )
    header = FileHeader.decode(data[:7])
    assert (header.version, header.count) == (2, 2)
    offset = 7
    for want in records:
        got, consumed = Record.decode_partial(
            data, offset, context={"version": header.version}
        )
        assert got == want
        offset += consumed
    assert offset == len(data)


def test_malformed_and_context_errors() -> None:
    # Missing required context fails before any byte is read.
    with pytest.raises(ValidationError):
        Record.decode(_v1_bytes())
    # Wrong version decodes a different shape: v2 bytes read as v1
    # take seq16 from the first two seq32 bytes (0x0000) and a
    # 4-byte payload from the next four bytes. decode_partial is
    # the right call here: the v1 shape consumes only 8 of the 14
    # v2 bytes, so decode() would (correctly) reject the trailing 6.
    decoded, consumed = Record.decode_partial(_v2_bytes(), 0, context={"version": 1})
    assert consumed == 8
    assert decoded.seq16 == 0
    assert decoded.payload == b"\x00\x07\x01\x02"
    assert decoded != Record(
        version=2,
        tag=1,
        seq16=None,
        seq32=7,
        payload=b"\x01\x02\x03\x04\x05\x06\x07\x08",
    )
    # Truncated payload.
    with pytest.raises(BinalError):
        Record.decode(_v2_bytes()[:-1], context={"version": 2})
    # Unknown version: neither sequence field is present, so the
    # payload starts right after the tag and only 6 of the 8 v1
    # bytes are consumed -- the version is the caller's contract to
    # get right, and a wrong one is observable as a short read.
    decoded, consumed = Record.decode_partial(_v1_bytes(), 0, context={"version": 3})
    assert consumed == 6
    assert decoded.seq16 is None and decoded.seq32 is None
    assert decoded.payload == b"\x00\x07\x01\x02"
