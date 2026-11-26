"""Valid consumer code: derived fields take no constructor argument.

Derived fields (``Const``, ``LengthOf``, ``CountOf``, ``Checksum``,
``Offset``, ``Padding``) are marked ``= field(init=False)`` so the
synthesized constructor excludes them; they are still readable
attributes with their declared types. Uses only the public API
(``binal``) plus ``dataclasses.field``. Checked by Pyright.
"""

from dataclasses import field
from typing import Annotated, reveal_type

from binal import (
    CRC32,
    Array,
    BinaryModel,
    Checksum,
    Const,
    CountOf,
    LengthOf,
    Offset,
    Padding,
    Prefixed,
    UInt8,
    UInt16,
    UInt32,
)


class Framed(BinaryModel):
    magic: Annotated[bytes, Const(b"PK")] = field(init=False)
    version: UInt8
    length: Annotated[UInt16, LengthOf("payload")] = field(init=False)
    payload: Annotated[bytes, Prefixed(UInt16)]
    reserved: Annotated[bytes, Padding(2)] = field(init=False)
    checksum: Annotated[UInt32, Checksum(CRC32, fields=("payload",))] = field(
        init=False
    )


framed = Framed(version=1, payload=b"Hello")
reveal_type(framed)
reveal_type(framed.magic)
reveal_type(framed.length)
reveal_type(framed.reserved)
reveal_type(framed.checksum)
framed_typed: Framed = Framed.decode(framed.encode())


class Counted(BinaryModel):
    count: Annotated[UInt8, CountOf("items")] = field(init=False)
    items: Annotated[list[UInt8], Array("count")]


counted = Counted(items=[1, 2, 3])
reveal_type(counted)
reveal_type(counted.count)
reveal_type(counted.items)
counted_typed: Counted = Counted.decode(counted.encode())


class WithOffset(BinaryModel):
    offset: Annotated[UInt16, Offset("payload")] = field(init=False)
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


with_offset = WithOffset(version=1, payload=b"Hello")
reveal_type(with_offset)
reveal_type(with_offset.offset)
with_offset_typed: WithOffset = WithOffset.decode(with_offset.encode())
