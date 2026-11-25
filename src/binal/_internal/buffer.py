"""Byte/bit buffer access for encoding and decoding."""

from __future__ import annotations

import struct
from typing import Literal, cast

from ..errors import DecodeError


class Writer:
    """Append-only binary writer with bit-level support."""

    def __init__(self, bit_order: str = "msb") -> None:
        self.data = bytearray()
        self.bit_order = bit_order
        self._bits = 0
        self._nbits = 0

    def tell(self) -> int:
        return len(self.data)

    def flush_bits(self) -> None:
        if self._nbits == 0:
            return
        if self.bit_order == "msb":
            byte = (self._bits << (8 - self._nbits)) & 0xFF
        else:
            byte = self._bits & 0xFF
        self.data.append(byte)
        self._bits = 0
        self._nbits = 0

    def align(self, alignment: int) -> None:
        self.flush_bits()
        while len(self.data) % alignment != 0:
            self.data.append(0)

    def write_bytes(self, value: bytes) -> None:
        self.flush_bits()
        self.data.extend(value)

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
                self.data.append((self._bits >> shift) & 0xFF)
                self._bits &= (1 << shift) - 1 if shift else 0
                self._nbits -= 8
        else:
            self._bits |= value << self._nbits
            self._nbits += width
            while self._nbits >= 8:
                self.data.append(self._bits & 0xFF)
                self._bits >>= 8
                self._nbits -= 8

    def write_int(self, value: int, bits: int, signed: bool, byte_order: str) -> None:
        if bits % 8 == 0:
            self.flush_bits()
            nbytes = bits // 8
            try:
                self.data.extend(
                    value.to_bytes(
                        nbytes,
                        cast(Literal["big", "little"], byte_order),
                        signed=signed,
                    )
                )
            except OverflowError as exc:
                raise ValueError(
                    f"integer {value} does not fit in {bits} bits"
                ) from exc
        else:
            self.write_bits(value, bits)

    def write_float(self, value: float, bits: int, byte_order: str) -> None:
        self.flush_bits()
        fmt_char = {16: "e", 32: "f", 64: "d"}[bits]
        prefix = ">" if byte_order == "big" else "<"
        self.data.extend(struct.pack(f"{prefix}{fmt_char}", value))

    def write_varint(self, value: int, kind: str, zigzag: bool) -> None:
        self.flush_bits()
        if zigzag:
            value = (value << 1) ^ (value >> 63)
        if kind == "sleb128":
            # Signed LEB128.
            more = True
            v = value
            while more:
                byte = v & 0x7F
                v >>= 7
                sign_bit = byte & 0x40
                if (v == 0 and not sign_bit) or (v == -1 and sign_bit):
                    more = False
                else:
                    byte |= 0x80
                self.data.append(byte)
            return
        # ULEB128 (unsigned, also used for zigzag-encoded values).
        if value < 0:
            raise ValueError("ULEB128 cannot encode negative values")
        v = value
        while True:
            byte = v & 0x7F
            v >>= 7
            if v:
                self.data.append(byte | 0x80)
            else:
                self.data.append(byte)
                break

    def bytes(self) -> bytes:
        self.flush_bits()
        return bytes(self.data)


class Reader:
    """Sequential binary reader with bit-level support."""

    def __init__(
        self, data: bytes | bytearray | memoryview, bit_order: str = "msb"
    ) -> None:
        self.data = bytes(data)
        self.pos = 0
        self.bit_order = bit_order
        self._bit_byte = 0
        self._bit_pos = 0  # bits already consumed in _bit_byte (0-7)

    def remaining(self) -> int:
        if self._bit_pos:
            return len(self.data) - self.pos - 1
        return len(self.data) - self.pos

    def offset(self) -> int:
        return self.pos

    def bytes_consumed(self) -> int:
        return self.pos + (1 if self._bit_pos else 0)

    def _ensure(self, n: int, path: str = "") -> None:
        if self.remaining() < n:
            raise DecodeError(
                "Unexpected end of input",
                path=path,
                offset=self.pos,
                expected=n,
                available=self.remaining(),
                reason="Unexpected end of input",
            )

    def align_byte(self) -> None:
        if self._bit_pos:
            self.pos += 1
            self._bit_pos = 0

    def read_bytes(self, n: int, path: str = "") -> bytes:
        self.align_byte()
        self._ensure(n, path)
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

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
                self._bit_byte = self.data[self.pos]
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

    def read_int(self, bits: int, signed: bool, byte_order: str, path: str = "") -> int:
        if bits % 8 == 0:
            raw = self.read_bytes(bits // 8, path)
            return int.from_bytes(
                raw, cast(Literal["big", "little"], byte_order), signed=signed
            )
        value = self.read_bits(bits, path)
        if signed and value & (1 << (bits - 1)):
            value -= 1 << bits
        return value

    def read_float(self, bits: int, byte_order: str, path: str = "") -> float:
        fmt_char = {16: "e", 32: "f", 64: "d"}[bits]
        prefix = ">" if byte_order == "big" else "<"
        size = bits // 8
        raw = self.read_bytes(size, path)
        return float(struct.unpack(f"{prefix}{fmt_char}", raw)[0])

    def read_varint(self, kind: str, zigzag: bool, path: str = "") -> int:
        if kind == "sleb128":
            result = 0
            shift = 0
            while True:
                byte = self.read_byte(path)
                result |= (byte & 0x7F) << shift
                shift += 7
                if not (byte & 0x80):
                    if byte & 0x40:
                        result |= -(1 << shift)
                    break
            return result
        # ULEB128.
        result = 0
        shift = 0
        while True:
            byte = self.read_byte(path)
            result |= (byte & 0x7F) << shift
            shift += 7
            if not (byte & 0x80):
                break
        if zigzag:
            return (result >> 1) ^ -(result & 1)
        return result


__all__ = ["Reader", "Writer"]
