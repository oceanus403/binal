"""Fixed-size and layout computation over compiled field specs.

Pure functions: given a list of :class:`~binal._internal.spec.FieldSpec`
objects, compute the model's fixed size in bytes (or ``None`` when any
field is dynamic) and each field's static byte/bit offset and size.
Sizes come from the one size function, :func:`btype.fixed_bits`, over
the field's :class:`~binal._internal.btype.BinaryType`. The compiler uses
them while compiling (array counts, nested-model sizes);
:meth:`BinaryModel.fixed_size` and :meth:`BinaryModel.schema` expose
them to users.

The computation simulates the writer exactly (see :func:`_simulate`):
a field starts bit-packed iff its type packs bits without flushing;
any other field first rounds the position up to a byte; ``Align``
rounds the position up to a byte and then to its alignment; and a
nested model whose bit order differs from the current order aligns
on entry and exit. :func:`compute_fixed_size` and
:func:`compute_field_layout` share the one simulation, so they can
never disagree with each other -- or with the writer.

:func:`derived_length` also lives here: the length of a value (the
rule a ``LengthOf`` field computes) is a size question, and the
validator needs it without importing the encoder.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from ..errors import SchemaError
from ..types import BitOrderName
from .btype import (
    BinaryType,
    BitType,
    CodecType,
    CountFixed,
    CountPrefix,
    EnumType,
    IntType,
    ListType,
    ModelType,
    StrType,
    fixed_bits,
    unwrap,
)
from .generated import BoundedListCodec
from .spec import FieldSpec, config_of, is_compiling, specs_of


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
    if target_btype is not None:
        unwrapped = unwrap(target_btype)
        if isinstance(unwrapped, CodecType) and isinstance(
            unwrapped.codec, BoundedListCodec
        ):
            # A byte-bounded list: its length is the bytes it encodes to.
            return len(unwrapped.codec.storage(target_value).encode())
    if isinstance(target_value, (list, tuple)):
        return len(cast(Any, target_value))
    if target_value is None:
        return 0
    # Nested model: encoded size.
    if hasattr(target_value, "encoded_size"):
        return int(target_value.encoded_size())
    if isinstance(target_value, int):
        return target_value
    return len(target_value)


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def starts_bit_packed(
    btype: BinaryType, order: BitOrderName, seen: frozenset[Any] = frozenset()
) -> bool:
    """Whether a field of this type starts at the current bit position.

    Mirrors the writer: bit fields and non-byte-multiple integers
    pack via ``write_bits``; lists pack iff their elements do (and
    no count prefix is written first); codecs pack iff their storage
    does; an unframed no-storage nested model packs iff its bit order
    agrees with the current order and its first unconditional field
    packs. Everything else flushes to a byte boundary first.
    """
    match unwrap(btype):
        case BitType():
            return True
        case IntType(bits=bits):
            return bits % 8 != 0
        case EnumType(underlying=IntType(bits=bits)):
            return bits % 8 != 0
        case ListType(element=element, count=count):
            if isinstance(count, CountPrefix):
                return False
            return starts_bit_packed(element, order, seen)
        case ModelType(cls=cls, frame=frame):
            if frame is not None:
                return False
            if config_of(cls).storage_bits is not None:
                return False
            if config_of(cls).bit_order != order:
                return False
            return _model_starts_bit_packed(cls, order, seen)
        case _:
            return False


def _model_starts_bit_packed(
    cls: Any, order: BitOrderName, seen: frozenset[Any] = frozenset()
) -> bool:
    """Whether a nested model's first unconditional field packs bits.

    The nested model starts bit-packed iff its first unconditional
    field does (an ``Align`` on that field, or a ``When``, forces a
    byte boundary). A model being compiled, a recursive model, or one
    whose specs cannot be read is assumed not to pack -- the size is
    unknown there anyway.
    """
    if cls in seen or is_compiling(cls):
        return False
    try:
        specs = specs_of(cls)
    except (SchemaError, NameError):
        return False
    seen = seen | {cls}
    for spec in specs:
        if spec.when is not None:
            continue
        if spec.align is not None:
            return False
        return starts_bit_packed(spec.btype, order, seen)
    return False


def _nested_bit_order(btype: BinaryType) -> str | None:
    """The bit order of an unframed no-storage nested model, else None."""
    unwrapped = unwrap(btype)
    if isinstance(unwrapped, ModelType):
        cls = unwrapped.cls
        if unwrapped.frame is None and config_of(cls).storage_bits is None:
            return config_of(cls).bit_order
    return None


def _consumed_bits(btype: BinaryType, size_bits: int, order: BitOrderName) -> int:
    """Bits a field actually consumes on the wire.

    Usually its fixed size, but a fixed-count list of unframed
    no-storage nested models whose bit order differs from the current
    order consumes a whole number of bytes per element (each element
    aligns on entry and exit).
    """
    unwrapped = unwrap(btype)
    if isinstance(unwrapped, ListType):
        elem = unwrap(unwrapped.element)
        if (
            isinstance(elem, ModelType)
            and elem.frame is None
            and config_of(elem.cls).storage_bits is None
            and isinstance(unwrapped.count, CountFixed)
        ):
            elem_order = config_of(elem.cls).bit_order
            if elem_order != order:
                elem_bits = fixed_bits(elem)
                if elem_bits is not None:
                    return unwrapped.count.n * _round_up(elem_bits, 8)
    return size_bits


def _simulate(
    specs: Sequence[FieldSpec], bit_order: BitOrderName = "msb"
) -> tuple[list[tuple[int | None, int | None]], int | None]:
    """Walk the specs as the writer would.

    Returns per-field ``(bit_offset, bit_size)`` -- ``None`` for the
    offset once the position is unknowable (a conditional or dynamic
    field), with the bit size still reported where it is statically
    known -- and the final bit position, or ``None`` if any field's
    size is unknown.
    """
    entries: list[tuple[int | None, int | None]] = []
    pos_bits = 0
    order = bit_order
    dynamic = False
    for spec in specs:
        if dynamic or spec.when is not None:
            entries.append((None, fixed_bits(spec.btype)))
            dynamic = True
            continue
        if spec.align is not None:
            if isinstance(spec.align.alignment, int):
                pos_bits = _round_up(pos_bits, 8)
                pos_bits = _round_up(pos_bits, spec.align.alignment * 8)
            else:
                # A computed alignment: the position is unknowable
                # statically, so this and every later offset is None.
                entries.append((None, fixed_bits(spec.btype)))
                dynamic = True
                continue
        if not starts_bit_packed(spec.btype, order):
            pos_bits = _round_up(pos_bits, 8)
        field_start = pos_bits
        size_bits = fixed_bits(spec.btype)
        if size_bits is None:
            entries.append((field_start, None))
            dynamic = True
            continue
        pos_bits += _consumed_bits(spec.btype, size_bits, order)
        # After an unframed no-storage nested model whose bit order
        # differs, the bit order switches back and the position
        # rounds up to a byte (the exit flush).
        nested_order = _nested_bit_order(spec.btype)
        if nested_order is not None and nested_order != order:
            pos_bits = _round_up(pos_bits, 8)
        # A field's bit size is its wire footprint: the bits it
        # consumes from its start, including trailing alignment
        # padding it performs (e.g. a nested model's exit flush, or
        # per-element alignment in a list of differently-ordered
        # models). The entry alignment before the field belongs to
        # the gap before it, not to the field.
        entries.append((field_start, pos_bits - field_start))
    return entries, None if dynamic else pos_bits


def compute_fixed_bits(
    specs: Sequence[FieldSpec], bit_order: BitOrderName = "msb"
) -> int | None:
    """Total fixed size in bits (logical), or None if any field is dynamic.

    The bit position at the end of the last field, before the final
    flush padding -- the number :func:`btype.fixed_bits` reports for
    an unframed no-storage nested model. ``bit_order`` is the bit
    order the model starts in.
    """
    _entries, final_pos = _simulate(specs, bit_order)
    return final_pos


def compute_fixed_size(
    specs: Sequence[FieldSpec], bit_order: BitOrderName = "msb"
) -> int | None:
    """Total fixed size in bytes, or None if any field is dynamic.

    Simulates the writer exactly (see :func:`_simulate`): bit fields
    accumulate, byte-aligned fields flush pending bits, ``Align``
    rounds the position up, and a nested model whose bit order
    differs aligns on entry and exit. ``bit_order`` is the bit order
    the model starts in (its own class-level order).
    """
    _entries, final_pos = _simulate(specs, bit_order)
    if final_pos is None:
        return None
    return (final_pos + 7) // 8


def compute_field_layout(
    specs: Sequence[FieldSpec], bit_order: BitOrderName = "msb"
) -> list[tuple[int | None, int | None, int | None, int | None]]:
    """Byte offset, byte size, bit offset, and bit size per field.

    Bit offsets and sizes are exact (a bit field's bit size is its
    width, even where it shares a byte); byte size is None where a
    field is not byte-sized. Once a field is dynamic or conditional,
    every later offset is unknown (None). ``bit_order`` is the bit
    order the model starts in.
    """
    entries, _final = _simulate(specs, bit_order)
    layout: list[tuple[int | None, int | None, int | None, int | None]] = []
    for spec, (bit_offset, bit_size) in zip(specs, entries):
        if bit_offset is None:
            layout.append((None, _field_size_bytes(spec), None, bit_size))
        else:
            layout.append(
                (bit_offset // 8, _field_size_bytes(spec), bit_offset, bit_size)
            )
    return layout


def _field_size_bytes(spec: FieldSpec) -> int | None:
    """Fixed size of a field in whole bytes, or None if not byte-sized."""
    if isinstance(unwrap(spec.btype), BitType):
        return None
    bits = fixed_bits(spec.btype)
    if bits is None or bits % 8 != 0:
        return None
    return bits // 8


__all__ = [
    "compute_field_layout",
    "compute_fixed_bits",
    "compute_fixed_size",
    "derived_length",
    "starts_bit_packed",
]
