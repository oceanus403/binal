"""IEEE 754 decimal interchange formats (decimal32/64/128, BID and DPD).

A value is ``sign | combination (5) | exponent continuation (w) |
trailing significand (t)``. BID stores the significand as one binary
integer; DPD stores the leading digit in the combination field and the
rest as 10-bit declets of three digits. Encoding is exact: a value with
more digits than the format's precision, or an exponent out of range
that zero digits cannot absorb, is an error rather than rounded.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

type DecimalEncoding = Literal["bid", "dpd"]

# bits -> (precision p, exponent continuation w, bias)
_PARAMS = {32: (7, 6, 101), 64: (16, 8, 398), 128: (34, 12, 6176)}


def _declet_encode(d1: int, d2: int, d3: int) -> int:
    """Three decimal digits as one canonical DPD declet."""
    a, b, c, d = (d1 >> 3) & 1, (d1 >> 2) & 1, (d1 >> 1) & 1, d1 & 1
    e, f, g, h = (d2 >> 3) & 1, (d2 >> 2) & 1, (d2 >> 1) & 1, d2 & 1
    i, j, k, m = (d3 >> 3) & 1, (d3 >> 2) & 1, (d3 >> 1) & 1, d3 & 1
    match (a, e, i):
        case (0, 0, 0):
            bits = (b, c, d, f, g, h, 0, j, k, m)
        case (0, 0, 1):
            bits = (b, c, d, f, g, h, 1, 0, 0, m)
        case (0, 1, 0):
            bits = (b, c, d, j, k, h, 1, 0, 1, m)
        case (1, 0, 0):
            bits = (j, k, d, f, g, h, 1, 1, 0, m)
        case (1, 1, 0):
            bits = (j, k, d, 0, 0, h, 1, 1, 1, m)
        case (1, 0, 1):
            bits = (f, g, d, 0, 1, h, 1, 1, 1, m)
        case (0, 1, 1):
            bits = (b, c, d, 1, 0, h, 1, 1, 1, m)
        case _:
            bits = (0, 0, d, 1, 1, h, 1, 1, 1, m)
    out = 0
    for bit in bits:
        out = (out << 1) | bit
    return out


_ENCODE = [_declet_encode(n // 100, n // 10 % 10, n % 10) for n in range(1000)]
_DECODE = {code: n for n, code in enumerate(_ENCODE)}
# The 24 non-canonical declets (pattern x x d 1 1 h 1 1 1 m with x x != 0 0)
# decode like their canonical form, where those two bits are zero.
for _code in range(1024):
    if _code not in _DECODE:
        _DECODE[_code] = _DECODE[_code & 0b0011111111]


def encode_decimal(value: Decimal, bits: int, encoding: DecimalEncoding) -> int:
    """``value`` as the format's bit pattern; ``ValueError`` if it does not fit."""
    p, w, bias = _PARAMS[bits]
    t = bits - 6 - w
    sign, digits, exponent = value.as_tuple()
    top = sign << (bits - 1)
    if value.is_infinite():
        return top | (0b11110 << (bits - 6))
    if value.is_nan():
        payload = int("".join(map(str, digits)) or "0")
        if payload >= 10 ** (p - 1):
            raise ValueError(f"NaN payload of {value} does not fit in decimal{bits}")
        signaling = 1 if value.is_snan() else 0
        trailing = payload if encoding == "bid" else _declets(payload, t // 10)
        return top | (0b11111 << (bits - 6)) | (signaling << (bits - 7)) | trailing
    if not isinstance(exponent, int):  # pragma: no cover - specials handled above
        raise TypeError(f"{value} is not finite")
    exp: int = exponent
    coefficient = int("".join(map(str, digits)))
    q_max = 3 * (1 << w) - 1 - bias
    # Absorb an exp above the range into trailing zero digits, and
    # trailing zero digits into an exp below it: both are exact.
    while exp > q_max and coefficient * 10 < 10**p:
        coefficient *= 10
        exp -= 1
    while exp < -bias and coefficient % 10 == 0 and coefficient:
        coefficient //= 10
        exp += 1
    if coefficient == 0:
        exp = min(max(exp, -bias), q_max)
    if coefficient >= 10**p or not -bias <= exp <= q_max:
        raise ValueError(f"{value} does not fit in decimal{bits} exactly")
    biased = exp + bias
    if encoding == "bid":
        if coefficient >> (t + 3) == 0:
            return top | (biased << (t + 3)) | coefficient
        return (
            top
            | (0b11 << (bits - 3))
            | (biased << (t + 1))
            | (coefficient & ((1 << (t + 1)) - 1))
        )
    lead, rest = divmod(coefficient, 10 ** (p - 1))
    e_hi, e_lo = biased >> w, biased & ((1 << w) - 1)
    combination = (e_hi << 3) | lead if lead < 8 else 0b11000 | (e_hi << 1) | (lead & 1)
    return top | (combination << (bits - 6)) | (e_lo << t) | _declets(rest, t // 10)


def decode_decimal(raw: int, bits: int, encoding: DecimalEncoding) -> Decimal:
    """The value of a format's bit pattern."""
    p, w, bias = _PARAMS[bits]
    t = bits - 6 - w
    sign = raw >> (bits - 1)
    combination = (raw >> (bits - 6)) & 0b11111
    trailing = raw & ((1 << t) - 1)
    if combination == 0b11110:
        return Decimal("-Infinity" if sign else "Infinity")
    if combination == 0b11111:
        payload = trailing if encoding == "bid" else _undeclets(trailing, t // 10)
        if payload >= 10 ** (p - 1):
            payload = 0  # a non-canonical payload is zero
        kind = "sNaN" if (raw >> (bits - 7)) & 1 else "NaN"
        return Decimal(f"{'-' if sign else ''}{kind}{payload or ''}")
    if encoding == "bid":
        if combination >> 3 != 0b11:
            biased = (raw >> (t + 3)) & ((1 << (w + 2)) - 1)
            coefficient = raw & ((1 << (t + 3)) - 1)
        else:
            biased = (raw >> (t + 1)) & ((1 << (w + 2)) - 1)
            coefficient = (0b100 << (t + 1)) | (raw & ((1 << (t + 1)) - 1))
        if coefficient >= 10**p:
            coefficient = 0  # a non-canonical significand is zero
    else:
        if combination >> 3 != 0b11:
            e_hi, lead = combination >> 3, combination & 0b111
        else:
            e_hi, lead = (combination >> 1) & 0b11, 8 | (combination & 1)
        biased = (e_hi << w) | ((raw >> t) & ((1 << w) - 1))
        coefficient = lead * 10 ** (p - 1) + _undeclets(trailing, t // 10)
    return Decimal((sign, tuple(map(int, str(coefficient))), biased - bias))


def _declets(number: int, count: int) -> int:
    out = 0
    for shift in range(count):
        number, group = divmod(number, 1000)
        out |= _ENCODE[group] << (10 * shift)
    return out


def _undeclets(bits: int, count: int) -> int:
    number = 0
    for shift in reversed(range(count)):
        number = number * 1000 + _DECODE[(bits >> (10 * shift)) & 0x3FF]
    return number


__all__ = ["DecimalEncoding", "decode_decimal", "encode_decimal"]
