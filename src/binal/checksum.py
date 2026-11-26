"""Checksum algorithms and the Checksum field marker."""

from __future__ import annotations

import zlib
from collections.abc import Callable


def CRC32(data: bytes) -> int:
    """CRC-32 (IEEE) checksum, as an unsigned 32-bit integer."""
    return zlib.crc32(data) & 0xFFFFFFFF


def CRC16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE checksum, as an unsigned 16-bit integer."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (
                ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
            )
    return crc


def Adler32(data: bytes) -> int:
    """Adler-32 checksum, as an unsigned 32-bit integer."""
    return zlib.adler32(data) & 0xFFFFFFFF


type ChecksumAlgorithm = Callable[[bytes], int]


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


__all__ = ["CRC16", "CRC32", "Adler32", "Checksum", "ChecksumAlgorithm"]
