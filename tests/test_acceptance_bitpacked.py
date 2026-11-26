"""Acceptance: packed bit-level structure (audit SS11c).

A mixed-endian bit model nested under a byte-ordered parent: a
little-endian ``UInt32``-storage ``BitModel`` (and a little-endian,
lsb-first one) nested in a big-endian parent. The acceptance
criterion is nested identity -- a nested bit model encodes exactly
as it does standalone -- plus hand-computed golden bytes for both
bit orders.

Evaluation: 3 models, ~20 lines. The manual equivalent is
mask/shift packing per field plus byte swaps (~25 lines, and the
lsb variant is a second, different packing routine). The models
state the packing once (storage width + bit order) and the nested
identity test pins the precedence rule, so a parent cannot silently
change a child's bytes. No manual binary operations survive in the
model path (the test oracle packs one integer by hand). Wire bytes
are pinned; a storage-width mismatch is a ``SchemaError`` at class
definition, and a truncated bit model fails on decode.
"""

from __future__ import annotations

from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    BitModel,
    Bits,
    UInt8,
    UInt16,
    UInt32,
)
from binal.errors import BinalError, SchemaError


class Flags32(BitModel, storage=UInt32, byte_order="little"):
    a: Annotated[int, Bits(5)]
    b: Annotated[int, Bits(11)]
    c: Annotated[int, Bits(16)]


class Flags16Lsb(BitModel, storage=UInt16, byte_order="little", bit_order="lsb"):
    x: Annotated[int, Bits(3)]
    y: Annotated[int, Bits(13)]


class Packet(BinaryModel, byte_order="big"):
    tag: UInt8
    flags: Flags32
    low: Flags16Lsb
    tail: UInt16


def test_golden_bytes_msb_storage() -> None:
    # Fields pack into one 32-bit integer, first field most
    # significant: (3 << 27) | (0x123 << 16) | 0xBEEF, little-endian.
    value = (3 << 27) | (0x123 << 16) | 0xBEEF
    inner = Flags32(a=3, b=0x123, c=0xBEEF)
    assert inner.encode() == value.to_bytes(4, "little")
    assert Flags32.decode(value.to_bytes(4, "little")) == inner


def test_golden_bytes_lsb_storage() -> None:
    # lsb-first: the first field is least significant:
    # (0x1ABC << 3) | 5, little-endian.
    value = (0x1ABC << 3) | 5
    inner = Flags16Lsb(x=5, y=0x1ABC)
    assert inner.encode() == value.to_bytes(2, "little")
    assert Flags16Lsb.decode(value.to_bytes(2, "little")) == inner


def test_nested_identity() -> None:
    """Standalone and nested encodings are identical (SS6 rule)."""
    inner = Flags32(a=3, b=0x123, c=0xBEEF)
    low = Flags16Lsb(x=5, y=0x1ABC)
    packet = Packet(tag=0xAA, flags=inner, low=low, tail=0x1234)
    raw = packet.encode()
    assert raw[1:5] == inner.encode()
    assert raw[5:7] == low.encode()
    assert raw == b"\xaa" + inner.encode() + low.encode() + b"\x12\x34"
    assert Packet.decode(raw) == packet


def test_storage_width_mismatch_is_schema_error() -> None:
    with pytest.raises(SchemaError):

        class TooWide(BitModel, storage=UInt16):
            a: Annotated[int, Bits(12)]
            b: Annotated[int, Bits(8)]


def test_malformed() -> None:
    with pytest.raises(BinalError):
        Flags32.decode(b"\x01\x02\x03")  # truncated storage
    with pytest.raises(BinalError):
        Packet.decode(
            Packet(
                tag=1, flags=Flags32(a=0, b=0, c=0), low=Flags16Lsb(x=0, y=0), tail=0
            ).encode()[:-1]
        )
