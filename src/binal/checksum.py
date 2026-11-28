"""Checksum algorithms and the Checksum field marker.

The CRCs are computed by ``fastcrc`` (SIMD carry-less multiplication
where the CPU has it); each name below is one catalogued CRC model.
Any ``bytes -> int`` callable is a valid algorithm, so a CRC that is
not listed here can be passed directly.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable

from fastcrc import crc8, crc16, crc32, crc64

type ChecksumAlgorithm = Callable[[bytes], int]


def CRC8(data: bytes) -> int:
    """CRC-8/SMBUS (poly 0x07), as an unsigned 8-bit integer."""
    return crc8.smbus(data)


def CRC16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (CRC-16/IBM-3740), as an unsigned 16-bit integer."""
    return crc16.ibm_3740(data)


def CRC16Modbus(data: bytes) -> int:
    """CRC-16/MODBUS, as an unsigned 16-bit integer."""
    return crc16.modbus(data)


def CRC32(data: bytes) -> int:
    """CRC-32 (ISO-HDLC, the zlib/Ethernet CRC), as an unsigned 32-bit integer."""
    return crc32.iso_hdlc(data)


def CRC32C(data: bytes) -> int:
    """CRC-32C (Castagnoli, iSCSI), as an unsigned 32-bit integer."""
    return crc32.iscsi(data)


def CRC64(data: bytes) -> int:
    """CRC-64/XZ, as an unsigned 64-bit integer."""
    return crc64.xz(data)


def Adler32(data: bytes) -> int:
    """Adler-32 checksum, as an unsigned 32-bit integer."""
    return zlib.adler32(data)


class Checksum:
    """Mark a field as a checksum over the encoded bytes of other fields.

    Example::

        checksum: Annotated[UInt32, Checksum(CRC32, fields=("content",))]
    """

    def __init__(
        self,
        algorithm: ChecksumAlgorithm,
        fields: tuple[str, ...] | list[str] = (),
    ) -> None:
        self.algorithm = algorithm
        self.fields = tuple(fields)

    def __repr__(self) -> str:
        name = getattr(self.algorithm, "__name__", repr(self.algorithm))
        return f"Checksum({name}, fields={self.fields!r})"


__all__ = [
    "CRC8",
    "CRC16",
    "CRC32",
    "CRC32C",
    "CRC64",
    "Adler32",
    "CRC16Modbus",
    "Checksum",
    "ChecksumAlgorithm",
]
