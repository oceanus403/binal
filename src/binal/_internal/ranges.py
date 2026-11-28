"""Numeric range checks shared by the encoder and the validator.

These are the range rules for every numeric binary type: an integer
must fit its width, a bit field its width, a varint its kind, a float
its precision. They raise :class:`~binal.errors.ValidationError`
(the value is wrong, not the wire), and live here -- instead of in
the encoder -- so :mod:`binal._internal.validate` can use them
without importing the encoder (which imports the validator to
revalidate at the start of ``encode_into``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..errors import ValidationError
from .btype import BitType, FloatType, IntType, VarIntType
from .floats import FLOAT_MAX, NO_INFINITY


def int_range(btype: IntType) -> tuple[int, int]:
    if btype.signed:
        return -(1 << (btype.bits - 1)), (1 << (btype.bits - 1)) - 1
    return 0, (1 << btype.bits) - 1


def ints_in_range(values: Sequence[Any], lo: int, hi: int) -> bool:
    """True if every item is an exact ``int`` within ``[lo, hi]``.

    Runs as C-level passes over the items (types, then the extremes),
    for list fast paths that fall back to per-item checks on False.
    """
    return set(map(type, values)) <= {int} and (
        not values or (lo <= min(values) and max(values) <= hi)
    )


def _range_error(value: Any, path: str, lo: int, hi: int) -> None:
    raise ValidationError(
        "",
        path=path,
        expected=f"integer between {lo} and {hi}",
        received=value,
    )


def check_int_range(btype: IntType, value: Any, path: str) -> None:
    lo, hi = int_range(btype)
    if not (lo <= value <= hi):
        _range_error(value, path, lo, hi)


def check_bit_range(btype: BitType, value: Any, path: str) -> None:
    # Callers resolve a computed width before calling (the encoder
    # replaces it, the validator only calls with a literal width); a
    # non-literal width here is a programming error, not a value error.
    if not isinstance(btype.width, int):
        raise ValidationError(
            "Bit width must be resolved before range checking",
            path=path,
        )
    width = btype.width
    if btype.signed:
        lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    else:
        lo, hi = 0, (1 << width) - 1
    if not (lo <= value <= hi):
        _range_error(value, path, lo, hi)


def check_varint_range(btype: VarIntType, value: Any, path: str) -> None:
    if btype.zigzag and btype.bits is not None:
        lo, hi = -(1 << (btype.bits - 1)), (1 << (btype.bits - 1)) - 1
        if not (lo <= value <= hi):
            _range_error(value, path, lo, hi)
    elif btype.kind == "uleb128" and not btype.zigzag and value < 0:
        # Plain ULEB128 is unsigned and arbitrary precision: any
        # non-negative integer is valid, negatives are not.
        raise ValidationError(
            "",
            path=path,
            expected="a non-negative integer",
            received=value,
        )
    # Plain SLEB128 is signed and arbitrary precision: any int is valid.


def check_float_range(btype: FloatType, value: Any, path: str) -> None:
    """A finite value must not exceed the format's largest finite value."""
    fmt = btype.format
    limit = FLOAT_MAX[fmt]
    expected = f"a float that fits in {fmt}"
    try:
        as_float = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValidationError("", path=path, expected=expected, received=value) from exc
    if (math.isinf(as_float) and fmt in NO_INFINITY) or (
        limit is not None and math.isfinite(as_float) and abs(as_float) > limit
    ):
        raise ValidationError("", path=path, expected=expected, received=value)


__all__ = [
    "check_bit_range",
    "check_float_range",
    "check_int_range",
    "check_varint_range",
    "int_range",
    "ints_in_range",
]
