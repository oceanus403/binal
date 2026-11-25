"""Public low-level binary I/O.

:class:`BinaryReader` and :class:`BinaryWriter` are the primitives
``BinaryModel`` is built on, exposed for code that needs to read or
write a binary format without declaring a model: custom codecs,
ad-hoc parsers, and formats whose shape is only known at runtime.

They are deliberately small: sequential reads and writes of integers,
floats, varints, bits, and bytes, with the same resource limits a
model enforces. For declarative, type-safe modeling, use
:class:`~binal.BinaryModel` instead.
"""

from __future__ import annotations

from ._internal.buffer import Reader, Writer

__all__ = ["BinaryReader", "BinaryWriter"]


class BinaryReader(Reader):
    """A sequential binary reader: ints, floats, varints, bits, bytes.

    ``BinaryReader(data)`` reads from ``data`` (bytes, bytearray, or
    memoryview). ``read_int(bits, signed, byte_order)``,
    ``read_float(bits, byte_order)``, ``read_varint(kind, zigzag)``,
    ``read_bits(width)``, and ``read_bytes(n)`` consume input and
    raise :class:`~binal.DecodeError` on truncation or overlong
    varints. ``seek(pos)`` moves to an absolute byte position;
    ``remaining()`` and ``at_eof()`` report what is left. Limits
    (``max_field_length``, ``max_varint_bytes``, ...) come from
    :class:`~binal.Limits` and are checked before allocation.
    """


class BinaryWriter(Writer):
    """A sequential binary writer: ints, floats, varints, bits, bytes.

    ``write_int(value, bits, signed, byte_order)``,
    ``write_float(value, bits, byte_order)``,
    ``write_varint(value, kind, zigzag)``, ``write_bits(value, width)``,
    and ``write_bytes(value)`` append to the output; ``bytes()``
    returns the accumulated bytes. ``tell()`` is the current byte
    position (a pending partial byte counts); ``tell_bits()`` is the
    bit position. ``flush_bits()`` pads the current partial byte.
    """
