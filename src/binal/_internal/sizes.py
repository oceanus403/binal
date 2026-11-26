"""Fixed-size and layout computation over compiled field specs.

Pure functions: given a list of :class:`~binal._internal.spec.FieldSpec`
objects, compute the model's fixed size in bytes (or ``None`` when any
field is dynamic) and each field's static byte offset and size. Sizes
come from the one size function, :func:`btype.fixed_bits`, over the
field's :class:`~binal._internal.btype.BinaryType`. The compiler uses
them while compiling (array counts, nested-model sizes);
:meth:`BinaryModel.fixed_size` and :meth:`BinaryModel.schema` expose
them to users.

:func:`derived_length` also lives here: the length of a value (the
rule a ``LengthOf`` field computes) is a size question, and the
validator needs it without importing the encoder.
"""

from __future__ import annotations

from typing import Any, cast

from .btype import BinaryType, BitType, StrType, fixed_bits, unwrap
from .spec import FieldSpec


def derived_length(target_value: Any, target_btype: BinaryType | None) -> int:
    """The length of a value, as a ``LengthOf`` field computes it."""
    if isinstance(target_value, (bytes, bytearray)):
        return len(target_value)
    if isinstance(target_value, str):
        encoding = "utf-8"
        if target_btype is not None:
            unwrapped = unwrap(target_btype)
            if isinstance(unwrapped, StrType):
                encoding = unwrapped.encoding
        return len(target_value.encode(encoding))
    if isinstance(target_value, (list, tuple)):
        return len(cast(Any, target_value))
    if target_value is None:
        return 0
    # Nested model: encoded size.
    if hasattr(target_value, "encoded_size"):
        return int(target_value.encoded_size())
    return int(target_value) if isinstance(target_value, int) else len(target_value)  # type: ignore[arg-type]


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def compute_fixed_size(specs: list[FieldSpec]) -> int | None:
    """Total fixed size in bytes, or None if any field is dynamic.

    Simulates the writer: bit fields accumulate, byte-aligned fields
    flush pending bits, and Align rounds the position up.
    """
    pos_bits = 0
    for spec in specs:
        if spec.when is not None:
            return None
        if spec.align is not None:
            pos_bits = _round_up(pos_bits, 8)
            pos_bits = _round_up(pos_bits, spec.align.alignment * 8)
        size_bits = fixed_bits(spec.btype)
        if size_bits is None:
            return None
        if not isinstance(unwrap(spec.btype), BitType):
            pos_bits = _round_up(pos_bits, 8)
        pos_bits += size_bits
    return (pos_bits + 7) // 8


def compute_field_layout(
    specs: list[FieldSpec],
) -> list[tuple[int | None, int | None]]:
    """Byte offset and byte size per field, or None where not statically known.

    Bit fields report the byte offset of their first bit and a size of
    None (they share bytes with their neighbours). Once a field is
    dynamic or conditional, every later offset is unknown.
    """
    layout: list[tuple[int | None, int | None]] = []
    pos_bits = 0
    dynamic = False
    for spec in specs:
        if dynamic or spec.when is not None:
            layout.append((None, _field_size_bytes(spec)))
            dynamic = True
            continue
        if spec.align is not None:
            pos_bits = _round_up(pos_bits, 8)
            pos_bits = _round_up(pos_bits, spec.align.alignment * 8)
        if isinstance(unwrap(spec.btype), BitType):
            offset = pos_bits // 8
        else:
            offset = (pos_bits + 7) // 8
        layout.append((offset, _field_size_bytes(spec)))
        size_bits = fixed_bits(spec.btype)
        if size_bits is None:
            dynamic = True
            continue
        if not isinstance(unwrap(spec.btype), BitType):
            pos_bits = _round_up(pos_bits, 8)
        pos_bits += size_bits
    return layout


def _field_size_bytes(spec: FieldSpec) -> int | None:
    """Fixed size of a field in whole bytes, or None if not byte-sized."""
    if isinstance(unwrap(spec.btype), BitType):
        return None
    bits = fixed_bits(spec.btype)
    if bits is None or bits % 8 != 0:
        return None
    return bits // 8


__all__ = ["compute_field_layout", "compute_fixed_size", "derived_length"]
