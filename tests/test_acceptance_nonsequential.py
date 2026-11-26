"""Acceptance: non-sequential layout (audit SS11g).

An archive whose data section lives at a directory-recorded offset
past a gap, not at the sequential position: the header records
``data_off``, the name table follows sequentially, then four filler
bytes, then the data section. Decoding seeks to ``data_off`` for the
data and restores the position, so the section's location is
directory-driven rather than implied by the layout. The same offset
also drives ``read_at`` access to the data section on its own.

Limitation found while writing this fixture (recorded, not worked
around): an ``Offset`` target that points *backwards* -- to bytes
the sequential reader already passed -- is not supported by the
library's end-position accounting. After an offset target the reader
advances to ``max(sequential_end, target_end)``; for a backward
target that overshoots the input (``decoder.py``, offset-target
seek). The supported shape is the one used here and in
``test_offset.py``: the target sits at or ahead of the sequential
position, possibly past a gap. A backward-pointing directory entry
is a real format shape the library cannot read today.

Evaluation: 3 models, ~20 lines. The manual equivalent is explicit
``seek`` calls plus a hand-rolled directory parse (~20 lines), and
every offset must be recomputed by hand when a section moves. The
models compute the offset on encode (a derived field) and verify it
on decode. No manual binary operations survive in the archive path
(the test assembles the gapped wire bytes once, by hand, as the
oracle). A corrupt offset fails; re-encoding a decoded archive
round-trips with the offset recomputed for the compact (gapless)
encoded layout.
"""

from __future__ import annotations

from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    BinaryReader,
    Const,
    Offset,
    Prefixed,
    UInt8,
    UInt16,
)
from binal.errors import BinalError


class NameEntry(BinaryModel):
    name: Annotated[str, Prefixed(UInt8)]


class DataSection(BinaryModel):
    payload: Annotated[bytes, Prefixed(UInt16)]


class Archive(BinaryModel, byte_order="big"):
    magic: Annotated[bytes, Const(b"ARC1")]
    data_off: Annotated[UInt16, Offset("data")]
    names: Annotated[list[NameEntry], Array(count_prefix=UInt8)]
    data: DataSection


def _hand_built(names: list[str], data: bytes) -> bytes:
    """Wire bytes with a 4-byte gap between the name table and data.

    Header (6 bytes: magic + data offset), then the name table,
    then filler, then the data section. ``data_off`` points past
    the gap at the data section's start.
    """
    names_bytes = bytes([len(names)]) + b"".join(
        bytes([len(name)]) + name.encode() for name in names
    )
    data_off = 6 + len(names_bytes) + 4
    return (
        b"ARC1"
        + data_off.to_bytes(2, "big")
        + names_bytes
        + b"\x00\x00\x00\x00"
        + len(data).to_bytes(2, "big")
        + data
    )


def test_gapped_archive_decodes() -> None:
    raw = _hand_built(["alpha", "beta"], b"PAYLOAD")
    archive = Archive.decode(raw)
    assert archive.data.payload == b"PAYLOAD"
    assert [entry.name for entry in archive.names] == ["alpha", "beta"]
    # Header (6) + name table (1 + 6 + 5 = 12) + gap (4).
    assert archive.data_off == 22


def test_read_at_data_section(tmp_path) -> None:
    raw = _hand_built(["alpha", "beta"], b"PAYLOAD")
    path = tmp_path / "arc.bin"
    path.write_bytes(raw)
    with BinaryReader.open(path) as reader:
        section = reader.read_at(DataSection, offset=22)
        assert section.payload == b"PAYLOAD"


def test_re_encode_round_trips_with_recomputed_offset() -> None:
    archive = Archive.decode(_hand_built(["alpha", "beta"], b"PAYLOAD"))
    encoded = archive.encode()
    assert Archive.decode(encoded) == archive
    # The encoded layout is compact (no gap), so the offset now
    # points right after the name table.
    redecoded = Archive.decode(encoded)
    assert redecoded.data_off == 6 + 12


def test_malformed() -> None:
    raw = bytearray(_hand_built(["alpha"], b"DATA"))
    # Corrupt the data offset: past the end of the file.
    raw[4:6] = (0xFFFF).to_bytes(2, "big")
    with pytest.raises(BinalError):
        Archive.decode(bytes(raw))
    # Truncated data section.
    raw = bytearray(_hand_built(["alpha"], b"DATA"))
    with pytest.raises(BinalError):
        Archive.decode(bytes(raw[:-2]))
    # Bad magic.
    raw = bytearray(_hand_built(["alpha"], b"DATA"))
    raw[0] = ord("X")
    with pytest.raises(BinalError):
        Archive.decode(bytes(raw))
