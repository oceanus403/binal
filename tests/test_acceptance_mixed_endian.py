"""Acceptance: mixed-endian format (audit SS11d).

A big-endian header over little-endian body sections, with one
field carrying a per-field ``ByteOrder`` override. The nested
models declare their own byte order, which wins over the parent's
(SS6 precedence); the marker wins over both.

Evaluation: 3 models, ~20 lines. The manual equivalent is a mix of
``>`` and ``<`` struct formats with a separate unpack per section
(~15 lines) -- easy to get one section's endianness wrong, and the
mistake decodes to plausible-looking values instead of failing. The
models state the order once per section, and the known vectors pin
each section's bytes. No manual binary operations survive in the
model path (the oracle is ``int.to_bytes`` in the test). A
swapped-endian input decodes to detectably wrong values.
"""

from __future__ import annotations

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    ByteOrder,
    Const,
    UInt8,
    UInt16,
    UInt32,
)
from binal.errors import BinalError


class Header(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"MIX1")] = field(init=False)
    version: UInt16
    count: UInt16


class Sample(BinaryModel, byte_order="little"):
    value: UInt32
    channel: UInt8


class Body(BinaryModel, byte_order="little"):
    samples: Annotated[list[Sample], Array(count_prefix=UInt16)]
    # One big-endian field inside the little-endian body, by marker.
    total: Annotated[UInt32, ByteOrder("big")]


class File(BinaryModel, byte_order="big"):
    header: Header
    body: Body


def test_known_vector() -> None:
    sample = Sample(value=0x11223344, channel=7)
    assert sample.encode() == bytes.fromhex("4433221107")
    body = Body(samples=[sample], total=0x01020304)
    assert body.encode() == bytes.fromhex("0100443322110701020304")
    file = File(
        header=Header(version=1, count=1),
        body=body,
    )
    expected = b"MIX1" + (1).to_bytes(2, "big") + (1).to_bytes(2, "big") + body.encode()
    assert file.encode() == expected
    assert File.decode(expected) == file


def test_swapped_endian_body_decodes_wrong() -> None:
    """Endianness mistakes are observable, not silent."""
    good = File(
        header=Header(version=1, count=1),
        body=Body(samples=[Sample(value=0x11223344, channel=7)], total=1),
    ).encode()
    # Re-encode the sample big-endian instead of little-endian:
    # header (8) + count prefix (2), then the 5-byte sample.
    bad = good[:10] + bytes.fromhex("1122334407") + good[15:]
    decoded = File.decode(bad)
    assert decoded.body.samples[0].value == 0x44332211
    assert decoded.body.samples[0].value != 0x11223344


def test_malformed() -> None:
    with pytest.raises(BinalError):
        Header.decode(b"MIX1\x00\x01")  # truncated header
    with pytest.raises(BinalError):
        File.decode(b"MIX1\x00\x01\x00\x01\x00")  # truncated body
