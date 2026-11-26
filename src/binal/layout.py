"""Runtime layout introspection.

``schema()`` describes a model's static shape; a layout describes where
each field of one particular instance actually lands when encoded:
its path, byte and bit offsets, byte and bit sizes, and -- for nested
models and lists of models -- the nested layout. Dynamic fields report
their actual size for this instance, and gaps left by alignment show
up as the distance between consecutive fields' offsets.

A layout is computed from one real encoding pass (``encode_into``),
not by simulating the encoder from the schema: the offsets of dynamic
fields depend on the instance's values (a ``Sized`` length, a list
count, a conditional field's presence), and re-deriving them would
duplicate the encoder's framing and length logic in a second place
that could drift from it. The field *kinds* and the nested structure,
though, come from the fields' ``BinaryType`` values, not from
re-reading the bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ._internal.btype import ListType, ModelType, kind_name, unwrap
from ._internal.buffer import Writer
from ._internal.spec import FieldSpec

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
    """The layout of one instance's encoding.

    ``total_bits`` is the *logical* bit count: the bit position at
    the end of the last field, before the final flush padding.
    ``total_bits_padded`` is the flushed count (``total_bytes * 8``).
    """

    fields: tuple[FieldLayout, ...]
    total_bytes: int
    total_bits: int
    total_bits_padded: int = 0

    def __post_init__(self) -> None:
        # Padded is always derivable from the byte count, so it stays
        # consistent even for a hand-constructed layout.
        object.__setattr__(self, "total_bits_padded", self.total_bytes * 8)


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
    # Logical bit count: the bit position at the end of the last
    # field, captured before the final flush padding. (For a model
    # whose encoding already flushed mid-way -- offset/checksum
    # placeholders -- that padding is real wire content and is
    # included, since the writer already emitted it.)
    total_bits = writer.tell_bits()
    writer.flush_bits()
    total_bytes = len(writer.data)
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
        btype = unwrap(spec.btype)
        if isinstance(btype, ModelType) and value is not None:
            nested = layout_of(value)
            shifted = _shift(nested, byte_start, bit_start, path)
            children = shifted.fields
        elif isinstance(btype, ListType):
            children = _list_children(btype, value, byte_start, bit_start, path)
        fields.append(
            FieldLayout(
                name=spec.name,
                path=path,
                kind=_layout_kind(spec),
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


def _layout_kind(spec: FieldSpec) -> str:
    """The kind name a layout reports for a field.

    Role fields keep their old role names (a padding field is
    ``"padding"``, not ``"bytes"``); every other field reports its
    binary type's kind.
    """
    if spec.padding is not None:
        return "padding"
    if spec.checksum is not None:
        return "checksum"
    if spec.length_of is not None or spec.count_of is not None:
        return "derived"
    if spec.offset is not None:
        return "offset"
    return kind_name(spec.btype)


def _list_children(
    btype: ListType,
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
    elem_btype = unwrap(btype.element)
    if not isinstance(elem_btype, ModelType):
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
