"""Byte/bit buffer access for encoding and decoding."""

from __future__ import annotations

import builtins
import struct
from collections.abc import Sequence

from ..errors import DecodeError
from ..limits import Limits
from ..types import BitOrderName, ByteOrderName, FloatFormat, VarIntKind
from .floats import FLOAT_BITS, pack_float, unpack_float
from .limits_check import check_output_size

_STRUCT_CODES = {8: "b", 16: "h", 32: "i", 64: "q"}


def _int_array_format(
    count: int, bits: int, signed: bool, byte_order: ByteOrderName
) -> str | None:
    code = _STRUCT_CODES.get(bits)
    if code is None:
        return None
    return f"{'>' if byte_order == 'big' else '<'}{count}{code if signed else code.upper()}"


class Writer:
    """Append-only binary writer with bit-level support."""

    def __init__(
        self, bit_order: BitOrderName = "msb", limits: Limits | None = None
    ) -> None:
        self.data = bytearray()
        self.bit_order: BitOrderName = bit_order
        self.limits = limits if limits is not None else Limits()
        # Nesting depth of the model currently being encoded (tracked by
        # encode_into); used to enforce max_nesting_depth.
        self.depth = 0
        self._bits = 0
        self._nbits = 0

    def _check_output_size(self, n: int) -> None:
        check_output_size(n, self.limits)

    def _append_byte(self, byte: int) -> None:
        self._check_output_size(len(self.data) + 1)
        self.data.append(byte)

    def _append_bytes(self, data: builtins.bytes) -> None:
        self._check_output_size(len(self.data) + len(data))
        self.data.extend(data)

    def tell(self) -> int:
        # A pending partial byte already occupies a byte position on the
        # wire (it is flushed by the next byte-aligned write), so it
        # counts here. This keeps field offsets -- and checksum
        # placeholders recorded after bit fields -- correct.
        return len(self.data) + (1 if self._nbits else 0)

    def tell_bits(self) -> int:
        """Total bits written so far, including a partial byte."""
        return len(self.data) * 8 + self._nbits

    def set_bit_order(self, order: BitOrderName) -> None:
        """Switch the bit order, flushing any pending bits first.

        A change of bit order aligns to the next byte boundary: the
        pending byte is completed with zeros (the same padding the
        end of an encoding gets) before the new order takes over.
        Switching to the order already in effect is a no-op, so
        same-order nesting packs contiguously across the boundary.
        """
        if order == self.bit_order:
            return
        self.flush_bits()
        self.bit_order = order

    def flush_bits(self) -> None:
        if self._nbits == 0:
            return
        if self.bit_order == "msb":
            byte = (self._bits << (8 - self._nbits)) & 0xFF
        else:
            byte = self._bits & 0xFF
        self._append_byte(byte)
        self._bits = 0
        self._nbits = 0

    def align(self, alignment: int) -> None:
        self.flush_bits()
        while len(self.data) % alignment != 0:
            self._append_byte(0)

    def write_bytes(self, value: builtins.bytes) -> None:
        self.flush_bits()
        self._append_bytes(value)

    def write_bits(self, value: int, width: int) -> None:
        if width == 0:
            return
        mask = (1 << width) - 1
        value &= mask
        if self.bit_order == "msb":
            self._bits = (self._bits << width) | value
            self._nbits += width
            while self._nbits >= 8:
                shift = self._nbits - 8
                self._append_byte((self._bits >> shift) & 0xFF)
                self._bits &= (1 << shift) - 1 if shift else 0
                self._nbits -= 8
        else:
            self._bits |= value << self._nbits
            self._nbits += width
            while self._nbits >= 8:
                self._append_byte(self._bits & 0xFF)
                self._bits >>= 8
                self._nbits -= 8

    def write_int(
        self, value: int, bits: int, signed: bool, byte_order: ByteOrderName
    ) -> None:
        if bits < 1:
            raise ValueError(f"integer width must be at least 1, got {bits}")
        if bits % 8 == 0:
            self.flush_bits()
            nbytes = bits // 8
            try:
                self._append_bytes(
                    value.to_bytes(
                        nbytes,
                        byte_order,
                        signed=signed,
                    )
                )
            except OverflowError as exc:
                raise ValueError(
                    f"integer {value} does not fit in {bits} bits"
                ) from exc
        else:
            self.write_bits(value, bits)

    def write_int_array(
        self, values: Sequence[int], bits: int, signed: bool, byte_order: ByteOrderName
    ) -> bool:
        """Write whole-byte integers that fit ``bits``, in one append.

        Returns False, having written nothing past the pending-bit
        flush, when the result would exceed ``max_model_size``, so
        the caller can write element by element and fail at the
        exact element.
        """
        self.flush_bits()
        nbytes = bits // 8
        if len(self.data) + len(values) * nbytes > self.limits.max_model_size:
            return False
        fmt = _int_array_format(len(values), bits, signed, byte_order)
        if fmt is not None:
            self._append_bytes(struct.pack(fmt, *values))
        else:
            self._append_bytes(
                b"".join(v.to_bytes(nbytes, byte_order, signed=signed) for v in values)
            )
        return True

    def write_float(
        self, value: float, fmt: FloatFormat, byte_order: ByteOrderName
    ) -> None:
        self.flush_bits()
        self._append_bytes(pack_float(value, fmt, byte_order))

    def write_varint(
        self, value: int, kind: VarIntKind, zigzag: bool, bits: int | None = None
    ) -> None:
        self.flush_bits()
        if zigzag:
            value = _zigzag_encode(value, bits)
        max_bytes = self._varint_cap(zigzag, bits)
        groups: list[int] = []
        if kind == "sleb128":
            v = value
            while True:
                byte = v & 0x7F
                v >>= 7
                if (v == 0 and not byte & 0x40) or (v == -1 and byte & 0x40):
                    groups.append(byte)
                    break
                groups.append(byte | 0x80)
                if len(groups) > max_bytes:
                    break
        else:
            if value < 0:
                raise ValueError(f"{kind.upper()} cannot encode negative values")
            v = value
            while True:
                groups.append(v & 0x7F)
                v >>= 7
                if not v or len(groups) > max_bytes:
                    break
            if kind == "vlq":
                # Most significant group first; every byte but the last
                # carries the continuation bit.
                groups.reverse()
                groups = [g | 0x80 for g in groups[:-1]] + groups[-1:]
            else:
                groups = [g | 0x80 for g in groups[:-1]] + groups[-1:]
        if len(groups) > max_bytes:
            raise ValueError("varint exceeds maximum encoded length")
        self._append_bytes(builtins.bytes(groups))

    def _varint_cap(self, zigzag: bool, bits: int | None) -> int:
        if zigzag and bits is not None:
            # A zigzag value of `bits` bits encodes to ceil((bits + 1) / 7).
            return (bits + 1 + 6) // 7
        return self.limits.max_varint_bytes

    def bytes(self) -> builtins.bytes:
        self.flush_bits()
        return bytes(self.data)


class Reader:
    """Sequential binary reader with bit-level support."""

    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
    ) -> None:
        # The input bytes. A streaming reader replaces this with its
        # growing bytearray buffer; internal reads use _data directly
        # so they never copy, while `data` returns a bytes snapshot.
        # A memoryview is kept as-is (no copy): streaming readers
        # decode from a memoryview over their buffer.
        self._data: bytes | bytearray | memoryview = (
            data if isinstance(data, memoryview) else bytes(data)
        )
        self.pos = 0
        self.bit_order: BitOrderName = bit_order
        self.limits = limits if limits is not None else Limits()
        # Nesting depth of the model currently being decoded (tracked by
        # decode_into); used to enforce max_nesting_depth.
        self.depth = 0
        self._bit_byte = 0
        self._bit_pos = 0  # bits already consumed in _bit_byte (0-7)

    @property
    def data(self) -> bytes:
        """All bytes available to this reader (the whole input)."""
        return bytes(self._data)

    def remaining(self) -> int:
        if self._bit_pos:
            return len(self._data) - self.pos - 1
        return len(self._data) - self.pos

    def remaining_total(self) -> int | None:
        """Total bytes left in the input, or None if it is not known.

        The in-memory reader knows its total; a streaming reader does
        not (more data may arrive), so it returns None.
        """
        return self.remaining()

    def at_eof(self) -> bool:
        """True if no more bytes can be read.

        A partial byte still counts as data: while a bit field is being
        read, the current byte is not exhausted yet.
        """
        return self.pos >= len(self._data)

    def bits_remaining(self) -> int:
        """Bits left in the input (including a partial byte)."""
        return (len(self._data) - self.pos) * 8 - self._bit_pos

    def offset(self) -> int:
        return self.pos

    def bytes_consumed(self) -> int:
        return self.pos + (1 if self._bit_pos else 0)

    def bits_consumed(self) -> int:
        """Bits consumed so far, including a partial byte."""
        return self.pos * 8 + self._bit_pos

    def checkpoint(self) -> tuple[int, int, int, BitOrderName]:
        """Save the reader's position for later restoration.

        One mechanism for "restore on failure", used by
        ``Offset`` decoding and by ``BinaryReader.read_at`` alike:
        save the checkpoint, do the seek/decode, and restore it in
        a ``finally`` (or on error) so the position is where it was
        before the call, whether the decode succeeded or not.
        """
        return (self.pos, self._bit_pos, self._bit_byte, self.bit_order)

    def restore(self, checkpoint: tuple[int, int, int, BitOrderName]) -> None:
        """Restore a position saved by :meth:`checkpoint`."""
        self.pos, self._bit_pos, self._bit_byte, self.bit_order = checkpoint

    def window(self, start: int, n: int) -> tuple[bytes, bool]:
        """Up to ``n`` input bytes from absolute position ``start``, and
        whether more input could follow them.

        The in-memory reader holds its whole input, so it returns all
        of it from ``start`` (without copying when the input is bytes)
        and nothing can follow.
        """
        data = self._data
        if isinstance(data, bytes):
            return (data[start:] if start else data), False
        return bytes(data[start:]), False

    def _fill(self, n: int) -> None:
        """Ensure ``n`` bytes are buffered from the current position.

        A no-op for the in-memory reader; streaming readers override it
        to pull more bytes from the underlying stream.
        """

    def _ensure(self, n: int, path: str = "") -> None:
        self._fill(n)
        if self.remaining() < n:
            raise DecodeError(
                "Unexpected end of input",
                path=path,
                offset=self.pos,
                expected=n,
                available=self.remaining(),
                reason="Unexpected end of input",
                # The input ended mid-field: more data may complete
                # it. Streaming readers branch on this flag, not on
                # the reason string.
                is_incomplete=True,
                claimed=n,
            )

    def set_bit_order(self, order: BitOrderName) -> None:
        """Switch the bit order, skipping past a partial byte first.

        A change of bit order aligns to the next byte boundary: any
        unread bits in the current partial byte are discarded (the
        mirror of the writer's flush). Switching to the order already
        in effect is a no-op, so same-order nesting reads contiguously
        across the boundary.
        """
        if order == self.bit_order:
            return
        self.align_byte()
        self.bit_order = order

    def align_byte(self) -> None:
        if self._bit_pos:
            self.pos += 1
            self._bit_pos = 0

    def seek(self, pos: int, path: str = "") -> None:
        """Move to an absolute byte position (offset/pointer fields).

        The position is relative to the start of the input this reader
        covers (the model start). Seeking is to a byte boundary, so it
        is an error while a bit field is in progress.
        """
        if self._bit_pos:
            raise DecodeError(
                "Cannot seek while a bit field is in progress",
                path=path,
                reason="Cannot seek while a bit field is in progress",
            )
        if pos < 0 or pos > len(self._data):
            raise DecodeError(
                f"Offset {pos} out of range for input of {len(self._data)} bytes",
                path=path,
                offset=pos,
                expected=f"between 0 and {len(self._data)}",
                received=pos,
                reason="Offset out of range",
            )
        self.pos = pos

    def read_bytes(self, n: int, path: str = "") -> bytes:
        if n < 0:
            raise DecodeError(
                f"Negative length {n}",
                path=path,
                offset=self.pos,
                expected="a non-negative length",
                received=n,
                reason="Negative length",
            )
        self.align_byte()
        self._ensure(n, path)
        chunk = bytes(self._data[self.pos : self.pos + n])
        self.pos += n
        return chunk

    def read_to_end(self, path: str = "") -> bytes:
        """Read all remaining bytes (greedy fields)."""
        return self.read_bytes(self.remaining(), path)

    def read_byte(self, path: str = "") -> int:
        return self.read_bytes(1, path)[0]

    def read_bits(self, width: int, path: str = "") -> int:
        if width == 0:
            return 0
        result = 0
        bits_read = 0
        while bits_read < width:
            if self._bit_pos == 0:
                self._ensure(1, path)
                self._bit_byte = self._data[self.pos]
            avail = 8 - self._bit_pos
            take = min(avail, width - bits_read)
            if self.bit_order == "msb":
                shift = 8 - self._bit_pos - take
                chunk = (self._bit_byte >> shift) & ((1 << take) - 1)
                result = (result << take) | chunk
            else:
                chunk = (self._bit_byte >> self._bit_pos) & ((1 << take) - 1)
                result |= chunk << bits_read
            self._bit_pos += take
            bits_read += take
            if self._bit_pos == 8:
                self.pos += 1
                self._bit_pos = 0
        return result

    def read_int(
        self, bits: int, signed: bool, byte_order: ByteOrderName, path: str = ""
    ) -> int:
        if bits < 1:
            raise ValueError(f"integer width must be at least 1, got {bits}")
        if bits % 8 == 0:
            raw = self.read_bytes(bits // 8, path)
            return int.from_bytes(raw, byte_order, signed=signed)
        value = self.read_bits(bits, path)
        if signed and value & (1 << (bits - 1)):
            value -= 1 << bits
        return value

    def read_int_array(
        self, count: int, bits: int, signed: bool, byte_order: ByteOrderName
    ) -> list[int] | None:
        """Read ``count`` whole-byte integers in one pass.

        Returns None, having read nothing, when the input's total
        length is unknown (streaming) or too short, so the caller
        can read element by element and fail at the exact element.
        """
        nbytes = bits // 8
        total = self.remaining_total()
        if total is None or total < count * nbytes:
            return None
        self.align_byte()
        start = self.pos
        fmt = _int_array_format(count, bits, signed, byte_order)
        if fmt is not None:
            values = list(struct.unpack_from(fmt, self._data, start))
        else:
            data = self._data
            values = [
                int.from_bytes(data[i : i + nbytes], byte_order, signed=signed)
                for i in range(start, start + count * nbytes, nbytes)
            ]
        self.pos = start + count * nbytes
        return values

    def read_float(
        self, fmt: FloatFormat, byte_order: ByteOrderName, path: str = ""
    ) -> float:
        raw = self.read_bytes(FLOAT_BITS[fmt] // 8, path)
        return unpack_float(raw, fmt, byte_order)

    def read_varint(
        self,
        kind: VarIntKind,
        zigzag: bool,
        bits: int | None = None,
        path: str = "",
    ) -> int:
        cap = self._varint_cap(zigzag, bits)
        result = 0
        shift = 0
        count = 0
        while True:
            byte = self.read_byte(path)
            count += 1
            if count > cap:
                raise DecodeError(
                    "Varint too long",
                    path=path,
                    expected=f"at most {cap} bytes",
                    reason="Varint too long",
                )
            if kind == "vlq":
                result = (result << 7) | (byte & 0x7F)
            else:
                result |= (byte & 0x7F) << shift
                shift += 7
            if not byte & 0x80:
                break
        if kind == "sleb128" and byte & 0x40:
            result -= 1 << shift
        if not zigzag:
            return result
        value = (result >> 1) ^ -(result & 1)
        if bits is not None:
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            if not lo <= value <= hi:
                raise DecodeError(
                    f"Zigzag value {value} out of range for {bits}-bit varint",
                    path=path,
                    expected=f"integer between {lo} and {hi}",
                    received=value,
                    reason="Zigzag value out of range",
                )
        return value

    def _varint_cap(self, zigzag: bool, bits: int | None) -> int:
        if zigzag and bits is not None:
            return (bits + 1 + 6) // 7
        return self.limits.max_varint_bytes


def _zigzag_encode(value: int, bits: int | None) -> int:
    """Map a signed integer to an unsigned one: 0, -1, 1, -2 -> 0, 1, 2, 3.

    ``bits`` bounds the value to a ``bits``-wide two's complement range;
    ``None`` is arbitrary precision.
    """
    if bits is not None:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if not lo <= value <= hi:
            raise ValueError(f"zigzag value {value} out of range for {bits}-bit varint")
    return value << 1 if value >= 0 else (-value << 1) - 1


__all__ = ["Reader", "Writer"]
