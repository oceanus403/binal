from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC32,
    BinaryModel,
    Checksum,
    Const,
    Padding,
    Prefixed,
    UInt8,
    UInt32,
)
from binal.errors import DecodeError


class Record(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"DATA")] = field(init=False)
    version: UInt8
    reserved: Annotated[bytes, Padding(3)] = field(init=False)
    content: Annotated[bytes, Prefixed(UInt32)]
    checksum: Annotated[UInt32, Checksum(CRC32, fields=("content",))] = field(
        init=False
    )


def test_const_padding_checksum():
    record = Record(version=1, content=b"Hello")
    data = record.encode()
    assert data[:4] == b"DATA"
    assert Record.decode(data) == record


def test_const_mismatch():
    record = Record(version=1, content=b"Hello")
    bad = b"XXXX" + record.encode()[4:]
    with pytest.raises(DecodeError):
        Record.decode(bad)


def test_checksum_mismatch():
    record = Record(version=1, content=b"Hello")
    bad = bytearray(record.encode())
    bad[-1] ^= 0xFF
    with pytest.raises(DecodeError):
        Record.decode(bytes(bad))
