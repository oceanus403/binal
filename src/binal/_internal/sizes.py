"""Fixed-size and layout computation over compiled field specs.

Pure functions: given a list of :class:`~binal._internal.spec.FieldSpec`
objects, compute the model's fixed size in bytes (or ``None`` when any
field is dynamic) and each field's static byte offset and size. The
compiler uses them while compiling (array counts, nested-model sizes);
:meth:`BinaryModel.fixed_size` and :meth:`BinaryModel.schema` expose
them to users.
"""

from __future__ import annotations

from .spec import FieldSpec


def field_fixed_bits(spec: FieldSpec) -> int | None:
    """Fixed size of a field in bits, or None if it is dynamic."""
    if spec.kind == "bit":
        return spec.bits.width if spec.bits else 1
    if spec.kind == "int" and spec.int_spec is not None:
        return spec.int_spec.bits
    if spec.kind == "varint":
        return None
    if spec.kind == "float" and spec.float_spec is not None:
        return spec.float_spec.bits
    if spec.kind == "bool":
        return 8
    if spec.kind in ("bytes", "str"):
        if spec.fixed is not None:
            return spec.fixed.length * 8
        return None
    if spec.kind == "list":
        if spec.array is not None and isinstance(spec.array.count, int):
            if spec.element_spec is None:
                return None
            elem_bits = field_fixed_bits(spec.element_spec)
            if elem_bits is None:
                return None
            return spec.array.count * elem_bits
        return None
    if spec.kind == "model" and spec.nested is not None:
        nested_size = spec.nested.fixed_size()
        return None if nested_size is None else nested_size * 8
    if spec.kind == "enum" and spec.int_spec is not None:
        return spec.int_spec.bits
    if spec.kind == "codec" and spec.codec_storage_spec is not None:
        return field_fixed_bits(spec.codec_storage_spec)
    if spec.kind == "padding" and spec.padding is not None:
        return spec.padding.length * 8
    if spec.fixed_size is not None:
        return spec.fixed_size * 8
    return None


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
        size_bits = field_fixed_bits(spec)
        if size_bits is None:
            return None
        if spec.kind != "bit":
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
        if spec.kind == "bit":
            offset = pos_bits // 8
        else:
            offset = (pos_bits + 7) // 8
        layout.append((offset, _field_size_bytes(spec)))
        size_bits = field_fixed_bits(spec)
        if size_bits is None:
            dynamic = True
            continue
        if spec.kind != "bit":
            pos_bits = _round_up(pos_bits, 8)
        pos_bits += size_bits
    return layout


def _field_size_bytes(spec: FieldSpec) -> int | None:
    """Fixed size of a field in whole bytes, or None if not byte-sized."""
    if spec.kind == "bit":
        return None
    bits = field_fixed_bits(spec)
    if bits is None or bits % 8 != 0:
        return None
    return bits // 8


__all__ = ["compute_field_layout", "compute_fixed_size", "field_fixed_bits"]
