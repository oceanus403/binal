"""Editing documents: checksums, nested spaces, and stored forms."""

import zlib
from dataclasses import field
from typing import Annotated

from binal import (
    CRC32,
    BinaryModel,
    Checksum,
    Prefixed,
    Ref,
    UInt16,
    UInt32,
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
