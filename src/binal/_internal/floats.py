"""Binary floating-point formats: one pack/unpack pair per format.

``struct`` covers the IEEE 754 formats CPython implements natively
(binary16/32/64). ``tibs`` covers bfloat16 and the OCP 8-bit formats
(E4M3 has no infinity, E5M2 has one). The 80-bit x87 extended format
and binary128 are wider than a Python ``float``: every ``float``
encodes exactly, and decoding rounds to the nearest ``float``
(round-half-even, overflowing to infinity).
"""

from __future__ import annotations

import math
import struct

from tibs import Dtype

from ..types import ByteOrderName, FloatFormat

FLOAT_BITS: dict[FloatFormat, int] = {
    "e4m3": 8,
    "e5m2": 8,
    "binary16": 16,
    "bfloat16": 16,
    "binary32": 32,
    "binary64": 64,
    "x87": 80,
    "binary128": 128,
}

# Largest finite value of each format; None where every float fits.
FLOAT_MAX: dict[FloatFormat, float | None] = {
    "e4m3": 448.0,
    "e5m2": 57344.0,
    "binary16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "binary32": 3.4028234663852886e38,
    "binary64": None,
    "x87": None,
    "binary128": None,
}

# Formats without an infinity encoding.
NO_INFINITY: frozenset[FloatFormat] = frozenset({"e4m3"})

_STRUCT = {"binary16": "e", "binary32": "f", "binary64": "d"}
_TIBS = {
    ("bfloat16", "big"): Dtype("bf16_be"),
    ("bfloat16", "little"): Dtype("bf16_le"),
    ("e4m3", "big"): Dtype("ocp_e4m3_overflow"),
    ("e4m3", "little"): Dtype("ocp_e4m3_overflow"),
    ("e5m2", "big"): Dtype("ocp_e5m2_overflow"),
    ("e5m2", "little"): Dtype("ocp_e5m2_overflow"),
}

# Wide formats: (exponent bits, stored significand bits, explicit integer bit).
_WIDE = {"x87": (15, 64, True), "binary128": (15, 112, False)}


def pack_float(value: float, fmt: FloatFormat, byte_order: ByteOrderName) -> bytes:
    """Encode ``value``; ``ValueError`` if it does not fit the format."""
    code = _STRUCT.get(fmt)
    if code is not None:
        try:
            return struct.pack((">" if byte_order == "big" else "<") + code, value)
        except (struct.error, OverflowError) as exc:
            raise ValueError(f"float {value} does not fit in {fmt}") from exc
    dtype = _TIBS.get((fmt, byte_order))
    if dtype is not None:
        if (math.isinf(value) and fmt in NO_INFINITY) or (
            math.isfinite(value) and abs(value) > (FLOAT_MAX[fmt] or math.inf)
        ):
            raise ValueError(f"float {value} does not fit in {fmt}")
        return dtype.pack(value).to_bytes()
    exp_bits, frac_bits, explicit = _WIDE[fmt]
    nbytes = (1 + exp_bits + frac_bits + 7) // 8
    return _pack_wide(value, exp_bits, frac_bits, explicit).to_bytes(nbytes, byte_order)


def unpack_float(raw: bytes, fmt: FloatFormat, byte_order: ByteOrderName) -> float:
    """Decode one value of the format from exactly its bytes."""
    code = _STRUCT.get(fmt)
    if code is not None:
        return float(
            struct.unpack((">" if byte_order == "big" else "<") + code, raw)[0]
        )
    dtype = _TIBS.get((fmt, byte_order))
    if dtype is not None:
        value = dtype.unpack(raw)
        assert isinstance(value, float)
        return value
    exp_bits, frac_bits, explicit = _WIDE[fmt]
    return _unpack_wide(int.from_bytes(raw, byte_order), exp_bits, frac_bits, explicit)


def _pack_wide(value: float, exp_bits: int, frac_bits: int, explicit: bool) -> int:
    """A float as a wide IEEE-style bit pattern; exact for every float."""
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    top = (1 << exp_bits) - 1
    bias = top >> 1
    if math.isnan(value):
        exponent, frac = top, 1 << (frac_bits - 1 - (1 if explicit else 0))
        if explicit:
            frac |= 1 << (frac_bits - 1)
    elif math.isinf(value):
        exponent, frac = top, (1 << (frac_bits - 1)) if explicit else 0
    elif value == 0.0:
        exponent, frac = 0, 0
    else:
        mantissa, exp2 = math.frexp(abs(value))
        significand = int(mantissa * (1 << 53))  # exact: 53 bits
        exp2 -= 53
        # Normalize so the leading 1 sits at the integer-bit position.
        precision = frac_bits if explicit else frac_bits + 1
        shift = precision - significand.bit_length()
        significand <<= shift
        exp2 -= shift
        # A float's range lies well inside these formats' normal range.
        exponent = exp2 + bias + precision - 1
        frac = significand if explicit else significand - (1 << frac_bits)
    return (sign << (exp_bits + frac_bits)) | (exponent << frac_bits) | frac


def _unpack_wide(bits: int, exp_bits: int, frac_bits: int, explicit: bool) -> float:
    """A wide IEEE-style bit pattern as the nearest float."""
    sign = -1.0 if bits >> (exp_bits + frac_bits) else 1.0
    top = (1 << exp_bits) - 1
    bias = top >> 1
    exponent = (bits >> frac_bits) & top
    frac = bits & ((1 << frac_bits) - 1)
    if exponent == top:
        fraction = frac & ((1 << (frac_bits - 1)) - 1) if explicit else frac
        return math.copysign(math.nan, sign) if fraction else sign * math.inf
    if explicit:
        significand = frac
        scale = max(exponent, 1) - bias - (frac_bits - 1)
    else:
        significand = frac if exponent == 0 else frac | (1 << frac_bits)
        scale = max(exponent, 1) - bias - frac_bits
    try:
        # Integer true division is correctly rounded in CPython.
        if scale >= 0:
            magnitude = float(significand << scale)
        else:
            magnitude = significand / (1 << -scale)
    except OverflowError:
        magnitude = math.inf
    return sign * magnitude


__all__ = ["FLOAT_BITS", "FLOAT_MAX", "NO_INFINITY", "pack_float", "unpack_float"]
