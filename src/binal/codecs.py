"""Codecs: a Python representation over a binary storage type.

:class:`Codec` is the base class for custom codecs. The other classes
here are the built-in semantic types -- UUIDs, addresses, dates and
times, fixed-point and decimal numbers, BCD, complex and rational
numbers -- each a codec over an integer, bytes, or tuple storage.
Codecs that need no parameters also come as ready ``Annotated``
aliases (``UUID``, ``IPv4``, ``Decimal64BID``, ...).
"""

from __future__ import annotations

import ipaddress
import math
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any, Literal

from ._internal.decimals import DecimalEncoding, decode_decimal, encode_decimal
from ._internal.expr import EvalScope
from .errors import SchemaError
from .fields import Sized
from .types import Float32, Float64, Int32, Int64, Integer, UInt32

type TimeUnit = Literal["s", "ms", "us"]
type UUIDLayout = Literal["rfc4122", "microsoft"]


class Codec[PyT, StorageT](ABC):
    """Base class for custom codecs.

    A codec converts between a Python value (``PyT``) and a value of
    its ``storage`` type (``StorageT``), which Binal reads and writes.
    Subclasses set ``storage`` (on the class, or per instance in
    ``__init__``) and implement both methods; ``scope`` is the same
    evaluation scope ``When`` predicates and computed lengths receive
    (earlier fields and context fields)::

        class Celsius(Codec[float, int]):
            storage = Int16

            def encode(self, value: float, scope: EvalScope) -> int:
                return round(value * 100)

            def decode(self, value: int, scope: EvalScope) -> float:
                return value / 100

        temperature: Annotated[float, Celsius()]

    The storage value is validated against ``storage`` (type and
    constraints) after ``encode`` and before ``decode``. An exception
    raised by either method becomes an ``EncodeError``/``DecodeError``
    carrying the field path.
    """

    storage: Any

    @abstractmethod
    def encode(self, value: PyT, scope: EvalScope, /) -> StorageT: ...

    @abstractmethod
    def decode(self, value: StorageT, scope: EvalScope, /) -> PyT: ...


# -- Identifiers and addresses -------------------------------------------------


class UUIDCodec(Codec[uuid.UUID, bytes]):
    """A UUID as 16 bytes.

    ``layout="rfc4122"`` is the big-endian RFC 4122 byte order;
    ``"microsoft"`` is the GUID layout, whose first three fields are
    little-endian.
    """

    storage = Annotated[bytes, Sized(16)]

    def __init__(self, layout: UUIDLayout = "rfc4122") -> None:
        if layout not in ("rfc4122", "microsoft"):
            raise SchemaError(
                f"UUID layout must be 'rfc4122' or 'microsoft', got {layout!r}"
            )
        self.layout = layout

    def encode(self, value: object, scope: EvalScope, /) -> bytes:
        if not isinstance(value, uuid.UUID):
            raise _wrong_type(value, "a uuid.UUID")
        return value.bytes if self.layout == "rfc4122" else value.bytes_le

    def decode(self, value: bytes, scope: EvalScope, /) -> uuid.UUID:
        if self.layout == "rfc4122":
            return uuid.UUID(bytes=value)
        return uuid.UUID(bytes_le=value)


class IPv4Codec(Codec[ipaddress.IPv4Address, int]):
    """An IPv4 address as a big-endian 32-bit integer (network order)."""

    storage = Annotated[int, Integer(32, byte_order="big")]

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if not isinstance(value, ipaddress.IPv4Address):
            raise _wrong_type(value, "an IPv4Address")
        return int(value)

    def decode(self, value: int, scope: EvalScope, /) -> ipaddress.IPv4Address:
        return ipaddress.IPv4Address(value)


class IPv6Codec(Codec[ipaddress.IPv6Address, bytes]):
    """An IPv6 address as 16 bytes (network order)."""

    storage = Annotated[bytes, Sized(16)]

    def encode(self, value: object, scope: EvalScope, /) -> bytes:
        if not isinstance(value, ipaddress.IPv6Address):
            raise _wrong_type(value, "an IPv6Address")
        return value.packed

    def decode(self, value: bytes, scope: EvalScope, /) -> ipaddress.IPv6Address:
        return ipaddress.IPv6Address(value)


class MACCodec(Codec[str, bytes]):
    """A MAC address as 6 bytes.

    The value is a string of six hex octets separated by ``:`` or
    ``-``; decoding gives the lowercase ``:``-separated form.
    """

    storage = Annotated[bytes, Sized(6)]

    def encode(self, value: object, scope: EvalScope, /) -> bytes:
        if not isinstance(value, str):
            raise _wrong_type(value, "a MAC address string")
        octets = value.replace("-", ":").split(":")
        if len(octets) != 6 or any(len(o) != 2 for o in octets):
            raise ValueError(f"{value!r} is not a MAC address like 'aa:bb:cc:dd:ee:ff'")
        return bytes.fromhex("".join(octets))

    def decode(self, value: bytes, scope: EvalScope, /) -> str:
        return value.hex(":")


# -- Dates and times -----------------------------------------------------------

_PER_UNIT_US = {"s": 1_000_000, "ms": 1_000, "us": 1}
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_NAIVE_EPOCH = datetime(1970, 1, 1)
_EPOCH_DATE = date(1970, 1, 1)
_ONE_US = timedelta(microseconds=1)


def _check_unit(unit: str) -> int:
    if unit not in _PER_UNIT_US:
        raise SchemaError(f"time unit must be 's', 'ms', or 'us', got {unit!r}")
    return _PER_UNIT_US[unit]


def _whole_units(delta: timedelta, per: int, unit: str) -> int:
    count, rest = divmod(delta // _ONE_US, per)
    if rest:
        raise ValueError(f"{delta} is not a whole number of {unit!r}")
    return count


class Timestamp(Codec[datetime, int]):
    """An aware ``datetime`` as whole ``unit``s since the Unix epoch (UTC).

    Decoding gives a UTC datetime; encoding takes any aware datetime
    and rejects a naive one, whose instant is unknown.
    """

    def __init__(self, storage: Any = Int64, unit: TimeUnit = "s") -> None:
        self.storage = storage
        self.unit = unit
        self._per = _check_unit(unit)

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if not isinstance(value, datetime):
            raise _wrong_type(value, "a datetime")
        if value.tzinfo is None:
            raise ValueError(
                "a Timestamp needs an aware datetime; use DateTime for naive"
            )
        return _whole_units(value - _UTC_EPOCH, self._per, self.unit)

    def decode(self, value: int, scope: EvalScope, /) -> datetime:
        return _UTC_EPOCH + value * self._per * _ONE_US


class DateTime(Codec[datetime, int]):
    """A naive ``datetime`` (wall-clock time) as whole ``unit``s since 1970-01-01."""

    def __init__(self, storage: Any = Int64, unit: TimeUnit = "s") -> None:
        self.storage = storage
        self.unit = unit
        self._per = _check_unit(unit)

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if not isinstance(value, datetime):
            raise _wrong_type(value, "a datetime")
        if value.tzinfo is not None:
            raise ValueError(
                "a DateTime takes a naive datetime; use Timestamp for aware"
            )
        return _whole_units(value - _NAIVE_EPOCH, self._per, self.unit)

    def decode(self, value: int, scope: EvalScope, /) -> datetime:
        return _NAIVE_EPOCH + value * self._per * _ONE_US


class Date(Codec[date, int]):
    """A ``date`` as days since 1970-01-01."""

    def __init__(self, storage: Any = Int32) -> None:
        self.storage = storage

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if isinstance(value, datetime) or not isinstance(value, date):
            raise TypeError(f"expected a date, got {type(value).__name__}")
        return (value - _EPOCH_DATE).days

    def decode(self, value: int, scope: EvalScope, /) -> date:
        return _EPOCH_DATE + timedelta(days=value)


class Time(Codec[time, int]):
    """A naive ``time`` of day as whole ``unit``s since midnight."""

    def __init__(self, storage: Any = UInt32, unit: TimeUnit = "ms") -> None:
        self.storage = storage
        self.unit = unit
        self._per = _check_unit(unit)

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if not isinstance(value, time):
            raise _wrong_type(value, "a time")
        if value.tzinfo is not None:
            raise ValueError("a Time takes a naive time")
        since_midnight = datetime.combine(_EPOCH_DATE, value) - _NAIVE_EPOCH
        return _whole_units(since_midnight, self._per, self.unit)

    def decode(self, value: int, scope: EvalScope, /) -> time:
        micros = value * self._per
        if not 0 <= micros < 86_400_000_000:
            raise ValueError(f"{value} {self.unit} is not a time of day")
        return (_NAIVE_EPOCH + micros * _ONE_US).time()


class Duration(Codec[timedelta, int]):
    """A ``timedelta`` as whole ``unit``s."""

    def __init__(self, storage: Any = Int64, unit: TimeUnit = "s") -> None:
        self.storage = storage
        self.unit = unit
        self._per = _check_unit(unit)

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if not isinstance(value, timedelta):
            raise _wrong_type(value, "a timedelta")
        return _whole_units(value, self._per, self.unit)

    def decode(self, value: int, scope: EvalScope, /) -> timedelta:
        return value * self._per * _ONE_US


# -- Numbers -------------------------------------------------------------------


class FixedPoint(Codec[float, int]):
    """A binary fixed-point number: a ``bits``-wide integer over ``2**fraction_bits``.

    Encoding rounds to the nearest step (ties to even); a value whose
    scaled integer does not fit ``bits`` is a ``ValidationError``.
    """

    def __init__(self, bits: int, fraction_bits: int, *, signed: bool = True) -> None:
        if type(fraction_bits) is not int or fraction_bits < 0:
            raise SchemaError(
                f"FixedPoint fraction_bits must be a non-negative int, got {fraction_bits!r}"
            )
        self.storage = Annotated[int, Integer(bits, signed=signed)]
        self.fraction_bits = fraction_bits

    def encode(self, value: object, scope: EvalScope, /) -> int:
        if type(value) is bool or not isinstance(value, (int, float)):
            raise TypeError(f"expected a float, got {type(value).__name__}")
        if not math.isfinite(value):
            raise ValueError(f"{value} has no fixed-point representation")
        return round(value * (1 << self.fraction_bits))

    def decode(self, value: int, scope: EvalScope, /) -> float:
        return value / (1 << self.fraction_bits)


def Q(m: int, n: int, *, signed: bool = True) -> FixedPoint:
    """Q-format fixed point ``Qm.n``: ``m`` integer bits and ``n`` fraction bits.

    A signed format has one more bit for the sign (``Q15.16`` is 32
    bits); an unsigned one (``UQm.n``) is ``m + n`` bits.
    """
    return FixedPoint(m + n + (1 if signed else 0), n, signed=signed)


class DecimalFixed(Codec[Decimal, int]):
    """A decimal fixed-point number: a ``bits``-wide integer over ``10**scale``.

    The value is a ``Decimal`` (or ``int``) and must be exact at that
    scale: ``Decimal("1.234")`` with ``scale=2`` is an error, not
    rounded. Decoding gives a ``Decimal`` with ``scale`` digits.
    """

    def __init__(self, bits: int, scale: int, *, signed: bool = True) -> None:
        if type(scale) is not int:
            raise SchemaError(f"DecimalFixed scale must be an int, got {scale!r}")
        self.storage = Annotated[int, Integer(bits, signed=signed)]
        self.scale = scale

    def encode(self, value: object, scope: EvalScope, /) -> int:
        scaled = _decimal(value).scaleb(self.scale)
        if not scaled.is_finite() or scaled != scaled.to_integral_value():
            raise ValueError(f"{value} is not exact at scale {self.scale}")
        return int(scaled)

    def decode(self, value: int, scope: EvalScope, /) -> Decimal:
        return Decimal(value).scaleb(-self.scale)


class DecimalFloat(Codec[Decimal, int]):
    """An IEEE 754 decimal floating-point number (decimal32/64/128).

    ``encoding`` is ``"bid"`` (binary integer significand) or ``"dpd"``
    (densely packed decimal). Encoding is exact: a value with more
    digits than the format holds, or out of its exponent range, is an
    error rather than rounded.
    """

    def __init__(
        self, bits: Literal[32, 64, 128], encoding: DecimalEncoding = "bid"
    ) -> None:
        if bits not in (32, 64, 128):
            raise SchemaError(f"DecimalFloat bits must be 32, 64, or 128, got {bits!r}")
        if encoding not in ("bid", "dpd"):
            raise SchemaError(
                f"DecimalFloat encoding must be 'bid' or 'dpd', got {encoding!r}"
            )
        self.storage = Annotated[int, Integer(bits)]
        self.bits = bits
        self.encoding: DecimalEncoding = encoding

    def encode(self, value: object, scope: EvalScope, /) -> int:
        return encode_decimal(_decimal(value), self.bits, self.encoding)

    def decode(self, value: int, scope: EvalScope, /) -> Decimal:
        return decode_decimal(value, self.bits, self.encoding)


class BCD(Codec[int, bytes]):
    """A binary-coded decimal integer of ``digits`` digits.

    ``packed=True`` stores two digits per byte (a leading zero nibble
    pads an odd count); ``packed=False`` stores one digit per byte, in
    the low nibble. ``signed=True`` adds a sign nibble -- ``0xC`` for
    plus, ``0xD`` for minus; decoding also accepts ``0xA``/``0xE``/
    ``0xF`` and ``0xB``: as the last nibble when packed, or as the high
    nibble of the last byte when unpacked.
    """

    def __init__(
        self, digits: int, *, packed: bool = True, signed: bool = False
    ) -> None:
        if type(digits) is not int or digits < 1:
            raise SchemaError(f"BCD digits must be a positive int, got {digits!r}")
        self.digits = digits
        self.packed = packed
        self.signed = signed
        nbytes = (digits + signed + 1) // 2 if packed else digits
        self.storage = Annotated[bytes, Sized(nbytes)]

    def encode(self, value: object, scope: EvalScope, /) -> bytes:
        if type(value) is not int:
            raise TypeError(f"expected an int, got {type(value).__name__}")
        if value < 0 and not self.signed:
            raise ValueError(f"unsigned BCD cannot hold {value}")
        text = str(abs(value))
        if len(text) > self.digits:
            raise ValueError(f"{value} has more than {self.digits} digits")
        nibbles = [int(c) for c in text.zfill(self.digits)]
        sign = 0xD if value < 0 else 0xC
        if not self.packed:
            raw = bytearray(nibbles)
            if self.signed:
                raw[-1] |= sign << 4
            return bytes(raw)
        if self.signed:
            nibbles.append(sign)
        if len(nibbles) % 2:
            nibbles.insert(0, 0)
        return bytes(
            (hi << 4) | lo for hi, lo in zip(nibbles[::2], nibbles[1::2], strict=True)
        )

    def decode(self, value: bytes, scope: EvalScope, /) -> int:
        sign_nibble = 0xC
        if self.packed:
            nibbles = [n for byte in value for n in (byte >> 4, byte & 0xF)]
            if self.signed:
                sign_nibble = nibbles.pop()
            if len(nibbles) > self.digits and nibbles.pop(0):
                raise ValueError(f"BCD pad nibble is not zero in {value.hex()}")
        else:
            nibbles = [byte & 0xF for byte in value]
            zones = [byte >> 4 for byte in value]
            if self.signed:
                sign_nibble = zones.pop()
            if any(zones):
                raise ValueError(
                    f"unpacked BCD high nibble is not zero in {value.hex()}"
                )
        if any(n > 9 for n in nibbles):
            raise ValueError(f"invalid BCD digit in {value.hex()}")
        if sign_nibble not in (0xA, 0xB, 0xC, 0xD, 0xE, 0xF):
            raise ValueError(f"invalid BCD sign nibble {sign_nibble:#x}")
        magnitude = int("".join(map(str, nibbles)))
        return -magnitude if sign_nibble in (0xB, 0xD) else magnitude


class ComplexCodec(Codec[complex, tuple[float, float]]):
    """A complex number as its real then imaginary part, two floats."""

    def __init__(self, part: Any = Float64) -> None:
        self.storage = tuple[part, part]

    def encode(self, value: object, scope: EvalScope, /) -> tuple[float, float]:
        if type(value) is bool or not isinstance(value, (int, float, complex)):
            raise TypeError(f"expected a complex, got {type(value).__name__}")
        number = complex(value)
        return (number.real, number.imag)

    def decode(self, value: tuple[float, float], scope: EvalScope, /) -> complex:
        return complex(*value)


class Rational(Codec[Fraction, tuple[int, int]]):
    """A ``Fraction`` as its numerator then its (positive) denominator.

    The value is stored in lowest terms; a zero denominator on the
    wire is a decode error.
    """

    def __init__(self, numerator: Any = Int32, denominator: Any = UInt32) -> None:
        self.storage = tuple[numerator, denominator]

    def encode(self, value: object, scope: EvalScope, /) -> tuple[int, int]:
        if type(value) is bool or not isinstance(value, (int, Fraction)):
            raise TypeError(f"expected a Fraction, got {type(value).__name__}")
        fraction = Fraction(value)
        return (fraction.numerator, fraction.denominator)

    def decode(self, value: tuple[int, int], scope: EvalScope, /) -> Fraction:
        numerator, denominator = value
        if denominator == 0:
            raise ValueError("zero denominator")
        return Fraction(numerator, denominator)


def _wrong_type(value: object, label: str) -> TypeError:
    return TypeError(f"expected {label}, got {type(value).__name__}")


def _decimal(value: object) -> Decimal:
    """A ``Decimal`` or ``int`` as a ``Decimal``; floats are inexact, so rejected."""
    if isinstance(value, Decimal):
        return value
    if type(value) is int:
        return Decimal(value)
    raise TypeError(f"expected a Decimal, got {type(value).__name__}")


UUID = Annotated[uuid.UUID, UUIDCodec()]
GUID = Annotated[uuid.UUID, UUIDCodec("microsoft")]
IPv4 = Annotated[ipaddress.IPv4Address, IPv4Codec()]
IPv6 = Annotated[ipaddress.IPv6Address, IPv6Codec()]
MAC = Annotated[str, MACCodec()]
Complex64 = Annotated[complex, ComplexCodec(Float32)]
Complex128 = Annotated[complex, ComplexCodec(Float64)]
Decimal32BID = Annotated[Decimal, DecimalFloat(32, "bid")]
Decimal32DPD = Annotated[Decimal, DecimalFloat(32, "dpd")]
Decimal64BID = Annotated[Decimal, DecimalFloat(64, "bid")]
Decimal64DPD = Annotated[Decimal, DecimalFloat(64, "dpd")]
Decimal128BID = Annotated[Decimal, DecimalFloat(128, "bid")]
Decimal128DPD = Annotated[Decimal, DecimalFloat(128, "dpd")]

__all__ = [
    "BCD",
    "GUID",
    "MAC",
    "UUID",
    "Codec",
    "Complex64",
    "Complex128",
    "ComplexCodec",
    "Date",
    "DateTime",
    "Decimal32BID",
    "Decimal32DPD",
    "Decimal64BID",
    "Decimal64DPD",
    "Decimal128BID",
    "Decimal128DPD",
    "DecimalFixed",
    "DecimalFloat",
    "Duration",
    "FixedPoint",
    "IPv4",
    "IPv4Codec",
    "IPv6",
    "IPv6Codec",
    "MACCodec",
    "Q",
    "Rational",
    "Time",
    "TimeUnit",
    "Timestamp",
    "UUIDCodec",
    "UUIDLayout",
]
