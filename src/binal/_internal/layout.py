"""Runtime layout of an instance's encoding.

The layout comes from one real encoding pass, not from re-deriving the
encoder's framing rules, so it cannot drift from what ``encode()``
writes. Field kinds and nesting come from the compiled binary types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from ..layout import FieldLayout, ModelLayout
from .btype import ListType, kind_name, unwrap
from .buffer import Writer
from .encoder import encode_into
from .spec import FieldSpec, config_of, is_model, specs_of

if TYPE_CHECKING:
    from ..model import BinaryModel


def build_layout(instance: BinaryModel) -> ModelLayout:
    """The layout of ``instance``'s encoding."""
    cls = type(instance)
    config = config_of(cls)
    writer = Writer(bit_order=config.bit_order, limits=config.limits)
    bit_offsets: dict[str, tuple[int, int]] = {}
    encode_into(instance, writer, config.byte_order, cls.__name__, {}, bit_offsets)
    # The logical end, before the final flush pads to a whole byte.
    total_bits = writer.tell_bits()
    writer.flush_bits()
    fields: list[FieldLayout] = []
    for spec in specs_of(cls):
        if spec.name not in bit_offsets:
            continue  # absent When field: no wire representation
        bit_start, bit_end = bit_offsets[spec.name]
        # Byte extent from the bit range: a field sharing a byte with
        # its neighbours occupies that byte.
        byte_start = bit_start // 8
        byte_end = (bit_end + 7) // 8
        fields.append(
            FieldLayout(
                name=spec.name,
                path=spec.name,
                kind=_kind(spec),
                byte_offset=byte_start,
                bit_offset=bit_start,
                byte_size=byte_end - byte_start,
                bit_size=bit_end - bit_start,
                children=_children(
                    spec, getattr(instance, spec.name), byte_start, bit_start
                ),
            )
        )
    return ModelLayout(
        fields=tuple(fields), total_bytes=len(writer.data), total_bits=total_bits
    )


def _children(
    spec: FieldSpec, value: object, byte_start: int, bit_start: int
) -> tuple[FieldLayout, ...]:
    if is_model(value):
        return _shifted(build_layout(value), byte_start, bit_start, spec.name)
    btype = unwrap(spec.btype)
    if not (isinstance(btype, ListType) and isinstance(value, list)):
        return ()
    items = cast(list[object], value)
    children: list[FieldLayout] = []
    byte_pos, bit_pos = byte_start, bit_start
    for i, item in enumerate(items):
        if not is_model(item):
            return ()
        nested = build_layout(item)
        children.extend(_shifted(nested, byte_pos, bit_pos, f"{spec.name}[{i}]"))
        byte_pos += nested.total_bytes
        bit_pos += nested.total_bytes * 8
    return tuple(children)


def _shifted(
    layout: ModelLayout, byte_off: int, bit_off: int, prefix: str
) -> tuple[FieldLayout, ...]:
    return tuple(_shift(field, byte_off, bit_off, prefix) for field in layout.fields)


def _shift(field: FieldLayout, byte_off: int, bit_off: int, prefix: str) -> FieldLayout:
    path = f"{prefix}.{field.name}"
    return FieldLayout(
        name=field.name,
        path=path,
        kind=field.kind,
        byte_offset=field.byte_offset + byte_off,
        bit_offset=field.bit_offset + bit_off,
        byte_size=field.byte_size,
        bit_size=field.bit_size,
        children=tuple(_shift(c, byte_off, bit_off, path) for c in field.children),
    )


def _kind(spec: FieldSpec) -> str:
    """The layout kind: role fields by role, others by binary type."""
    if spec.padding is not None:
        return "padding"
    if spec.checksum is not None:
        return "checksum"
    if spec.length_of is not None or spec.count_of is not None:
        return "derived"
    if spec.offset is not None:
        return "offset"
    return kind_name(spec.btype)


__all__ = ["build_layout"]
