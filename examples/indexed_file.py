"""Indexed-file example: an index model plus BinaryReader.read_at.

No indexed-file framework is needed: the file is an index (a model
with one entry per record -- offset, size, and the context flags
for that record) followed by the records themselves. Read the
index, then decode each record at its recorded offset.
"""

from enum import IntFlag
from typing import Annotated

from binal import (
    Array,
    BinaryModel,
    BinaryReader,
    BinaryWriter,
    Context,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    When,
)


class RecordFlags(IntFlag):
    HAS_PAYLOAD = 1


class Record(BinaryModel):
    flags: Annotated[RecordFlags, Context()]
    kind: UInt8
    payload: Annotated[
        bytes | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_PAYLOAD),
        Sized(4),
    ]


class IndexEntry(BinaryModel):
    offset: UInt32
    size: UInt16
    flags: UInt8


class Index(BinaryModel):
    entries: Annotated[list[IndexEntry], Array(count_prefix=UInt8)]


def build(path: str, records: list[Record]) -> None:
    """Write the index followed by the records."""
    encoded = [record.encode() for record in records]
    index_size = 1 + len(records) * 7  # count prefix + 7 bytes per entry
    entries = []
    offset = index_size
    for record, data in zip(records, encoded):
        entries.append(
            IndexEntry(offset=offset, size=len(data), flags=int(record.flags))
        )
        offset += len(data)
    with BinaryWriter.open(path) as writer:
        writer.write_at(Index(entries=entries), 0)
        for entry, data in zip(entries, encoded):
            writer.write_at(data, entry.offset)


def read(path: str) -> list[Record]:
    """Read the index, then each record at its recorded offset."""
    with BinaryReader.open(path) as reader:
        index = reader.read_at(Index, 0)
        assert isinstance(index, Index)
        return [
            reader.read_at(
                Record,
                offset=entry.offset,
                size=entry.size,
                context={"flags": RecordFlags(entry.flags)},
            )
            for entry in index.entries
        ]


def main() -> None:
    import tempfile

    records = [
        Record(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data"),
        Record(flags=RecordFlags(0), kind=2, payload=None),
        Record(flags=RecordFlags.HAS_PAYLOAD, kind=3, payload=b"more"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/indexed.bin"
        build(path, records)
        print(read(path))


if __name__ == "__main__":
    main()
