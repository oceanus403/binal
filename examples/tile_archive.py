"""A map tile archive: an index, then tiles read one at a time.

Opening the archive reads only its header and index. A tile is then
read at its offset, and how it is stored comes from its index entry.
"""

import tempfile
import zlib
from dataclasses import field
from enum import IntFlag
from pathlib import Path
from typing import Annotated

from binal import (
    Array,
    BinaryModel,
    BinaryReader,
    BinaryWriter,
    Const,
    CountOf,
    UInt8,
    UInt32,
)


class Storage(IntFlag):
    ZLIB = 1


class Entry(BinaryModel, byte_order="little"):
    zoom: UInt8
    x: UInt32
    y: UInt32
    offset: UInt32
    size: UInt32
    storage: Annotated[Storage, UInt8]


class Index(BinaryModel, byte_order="little"):
    magic: Annotated[bytes, Const(b"TILE")] = field(init=False)
    version: Annotated[UInt8, Const(1)] = field(init=False)
    count: Annotated[UInt32, CountOf("entries")] = field(init=False)
    entries: Annotated[list[Entry], Array("count")]


type Key = tuple[int, int, int]


def write(path: Path, tiles: dict[Key, bytes]) -> None:
    """Write the tiles, each compressed if that makes it smaller."""
    entries: list[Entry] = []
    bodies: list[bytes] = []
    offset = Index([]).encoded_size() + len(tiles) * (Entry.fixed_size() or 0)
    for (zoom, x, y), tile in tiles.items():
        packed = zlib.compress(tile)
        storage = Storage.ZLIB if len(packed) < len(tile) else Storage(0)
        body = packed if storage else tile
        entries.append(Entry(zoom, x, y, offset, len(body), storage))
        bodies.append(body)
        offset += len(body)
    with BinaryWriter.open(path) as writer:
        writer.write_at(Index(entries), 0)
        for entry, body in zip(entries, bodies, strict=True):
            writer.write_at(body, entry.offset)


def read_tile(path: Path, key: Key) -> bytes:
    """One tile, without reading the others."""
    with BinaryReader.open(path) as reader:
        index = reader.read_at(Index, 0)
        for entry in index.entries:
            if (entry.zoom, entry.x, entry.y) == key:
                reader.seek(entry.offset)
                body = reader.read_bytes(entry.size)
                return zlib.decompress(body) if entry.storage else body
    raise KeyError(key)


def main() -> None:
    tiles = {
        (0, 0, 0): b"\x89PNG" + bytes(500),
        (1, 0, 0): bytes(range(64)),
        (1, 1, 0): b"sea" * 100,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "world.tiles"
        write(path, tiles)
        print(f"{sum(map(len, tiles.values()))} bytes as {path.stat().st_size}")
        for key, tile in tiles.items():
            assert read_tile(path, key) == tile
        print(read_tile(path, (1, 1, 0))[:6])


if __name__ == "__main__":
    main()
