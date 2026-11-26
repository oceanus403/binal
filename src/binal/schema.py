"""Schema introspection: fields, sizes, offsets, layout."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FieldInfo:
    """Public information about one model field."""

    name: str
    type_name: str
    offset: int | None = None
    size: int | None = None
    bit_offset: int | None = None
    bit_size: int | None = None
    metadata: tuple[Any, ...] = ()

    def __repr__(self) -> str:
        return (
            f"FieldInfo(name={self.name!r}, type_name={self.type_name!r}, "
            f"offset={self.offset!r}, size={self.size!r}, "
            f"bit_offset={self.bit_offset!r}, bit_size={self.bit_size!r})"
        )


@dataclass
class Schema:
    """Compiled schema for a model."""

    model_name: str
    byte_order: str = "big"
    bit_order: str = "msb"
    fields: list[FieldInfo] = field(default_factory=list[FieldInfo])
    fixed_size: int | None = None

    def field(self, name: str) -> FieldInfo:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def __repr__(self) -> str:
        return (
            f"Schema(model_name={self.model_name!r}, "
            f"fixed_size={self.fixed_size!r}, fields={self.fields!r})"
        )


__all__ = ["FieldInfo", "Schema"]
