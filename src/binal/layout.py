"""Runtime layout introspection results (see ``BinaryModel.layout()``)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FieldLayout:
    """Where one field lands in an instance's encoding.

    ``children`` holds the fields of a nested model, or of every model
    element of a list, with absolute offsets.
    """

    name: str
    path: str
    kind: str
    byte_offset: int
    bit_offset: int
    byte_size: int
    bit_size: int
    children: tuple[FieldLayout, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelLayout:
    """The layout of one instance's encoding.

    ``total_bits`` is the logical bit count, before the final padding
    to a whole byte; ``total_bytes`` is the encoded size.
    """

    fields: tuple[FieldLayout, ...]
    total_bytes: int
    total_bits: int


__all__ = ["FieldLayout", "ModelLayout"]
