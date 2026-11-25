"""Runtime layout introspection.

``schema()`` describes a model's static shape; a layout describes where
each field of one particular instance actually lands when encoded:
its path, byte and bit offsets, byte and bit sizes, and -- for nested
models and lists of models -- the nested layout. Dynamic fields report
their actual size for this instance, and gaps left by alignment show
up as the distance between consecutive fields' offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ._internal.buffer import Writer
from ._internal.compiler import FieldSpec

if TYPE_CHECKING:
    from .model import BinaryModel


@dataclass(frozen=True)
class FieldLayout:
    """Where one field lands in an instance's encoding."""

    name: str
    path: str
    kind: str
    byte_offset: int
    bit_offset: int
    byte_size: int
    bit_size: int
    children: tuple[FieldLayout, ...] = ()


@dataclass(frozen=True)
class ModelLayout:
    """The layout of one instance's encoding."""

    fields: tuple[FieldLayout, ...]
    total_bytes: int
    total_bits: int


def _shift(
    layout: ModelLayout, byte_off: int, bit_off: int, prefix: str
) -> ModelLayout:
    """Shift a nested layout to absolute offsets under ``prefix``."""
    return ModelLayout(
        fields=tuple(_shift_field(f, byte_off, bit_off, prefix) for f in layout.fields),
        total_bytes=layout.total_bytes,
        total_bits=layout.total_bits,
    )


def _shift_field(
    field: FieldLayout, byte_off: int, bit_off: int, prefix: str
) -> FieldLayout:
    return FieldLayout(
        name=field.name,
        path=f"{prefix}.{field.name}",
        kind=field.kind,
        byte_offset=field.byte_offset + byte_off,
        bit_offset=field.bit_offset + bit_off,
        byte_size=field.byte_size,
        bit_size=field.bit_size,
        children=tuple(
            _shift_field(c, byte_off, bit_off, f"{prefix}.{field.name}")
            for c in field.children
        ),
    )


def layout_of(instance: Any) -> ModelLayout:
    """Build the runtime layout of ``instance``'s encoding."""
    from ._internal.encoder import encode_into

    cls = cast("type[BinaryModel]", type(instance))
    writer = Writer(
        bit_order=cls._binal_bit_order,  # type: ignore[reportPrivateUsage]
        limits=cls._binal_limits,  # type: ignore[reportPrivateUsage]
    )
    offsets: dict[str, tuple[int, int]] = {}
    bit_offsets: dict[str, tuple[int, int]] = {}
    encode_into(
        instance,
        writer,
        cls._binal_byte_order,  # type: ignore[reportPrivateUsage]
        cls.__name__,
        offsets,
        bit_offsets,
    )
    writer.flush_bits()
    total_bytes = len(writer.data)
    total_bits = writer.tell_bits()
    specs: list[FieldSpec] = cls._binal_specs()  # type: ignore[reportPrivateUsage]
    fields: list[FieldLayout] = []
    for spec in specs:
        if spec.name not in offsets:
            # A When-absent field has no wire representation.
            continue
        bit_start, bit_end = bit_offsets[spec.name]
        # Byte offsets derive from the bit range: a bit field sharing
        # a byte with its neighbours occupies that byte, and a field
        # spanning a partial byte occupies the bytes its bits touch.
        # (The byte offsets recorded during encoding count a pending
        # partial byte, which would give a shared byte a size of 0.)
        byte_start = bit_start // 8
        byte_end = (bit_end + 7) // 8
        path = spec.name
        children: tuple[FieldLayout, ...] = ()
        value = getattr(instance, spec.name, None)
        if spec.kind == "model" and value is not None:
            nested = layout_of(value)
            shifted = _shift(nested, byte_start, bit_start, path)
            children = shifted.fields
        elif spec.kind == "list" and spec.element_spec is not None:
            children = _list_children(spec, value, byte_start, bit_start, path)
        fields.append(
            FieldLayout(
                name=spec.name,
                path=path,
                kind=spec.kind,
                byte_offset=byte_start,
                bit_offset=bit_start,
                byte_size=byte_end - byte_start,
                bit_size=bit_end - bit_start,
                children=children,
            )
        )
    return ModelLayout(
        fields=tuple(fields), total_bytes=total_bytes, total_bits=total_bits
    )


def _list_children(
    spec: FieldSpec,
    value: Any,
    byte_start: int,
    bit_start: int,
    path: str,
) -> tuple[FieldLayout, ...]:
    """Per-element layouts for a list of models.

    Each element is laid out standalone and shifted to its position
    in the list, accumulating sizes. Non-model elements have no
    nested layout, so the list reports no children for them.
    """
    elem_spec = spec.element_spec
    if elem_spec is None or elem_spec.kind != "model":
        return ()
    if not isinstance(value, (list, tuple)):
        return ()
    items: list[Any] = list(cast("list[Any]", value))
    from ._internal.buffer import Writer as _Writer
    from ._internal.encoder import encode_into as _encode_into

    children: list[FieldLayout] = []
    byte_pos = byte_start
    bit_pos = bit_start
    for i, item in enumerate(items):
        nested = layout_of(item)
        prefix = f"{path}[{i}]"
        shifted = _shift(nested, byte_pos, bit_pos, prefix)
        children.extend(shifted.fields)
        # Advance by this element's encoded size.
        w = _Writer()
        item_cls = cast("type[BinaryModel]", type(item))
        _encode_into(
            item,
            w,
            item_cls._binal_byte_order,  # type: ignore[reportPrivateUsage]
            prefix,
            {},
            {},
        )
        w.flush_bits()
        byte_pos += len(w.data)
        bit_pos += w.tell_bits()
    return tuple(children)


__all__ = ["FieldLayout", "ModelLayout", "layout_of"]
