"""Schema introspection: fields, sizes, offsets, layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import BitOrderName, ByteOrderName


@dataclass(frozen=True, slots=True)
class FieldInfo:
    """Public information about one model field."""

    name: str
    type_name: str
    offset: int | None = None
    size: int | None = None
    bit_offset: int | None = None
    bit_size: int | None = None
    metadata: tuple[Any, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class Schema:
    """Compiled schema for a model."""

    model_name: str
    byte_order: ByteOrderName = "big"
    bit_order: BitOrderName = "msb"
    fields: tuple[FieldInfo, ...] = ()
    fixed_size: int | None = None

    def field(self, name: str) -> FieldInfo:
        """The field called ``name``; ``KeyError`` if there is none."""
        for info in self.fields:
            if info.name == name:
                return info
        raise KeyError(name)


__all__ = ["FieldInfo", "Schema"]
