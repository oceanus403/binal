"""The compiled field spec: the data model of schema compilation.

A :class:`FieldSpec` is what a model's annotations compile to -- one
frozen object per field carrying its binary type (a
:class:`~binal._internal.btype.BinaryType`, the single source of truth
for the wire representation), its field-role metadata (``When``,
``Const``, ``LengthOf``, ... -- things that are *not* part of the
wire type), its constraints, and its default. It is plain data, no
behavior, so the modules that produce it (the compiler) and the
modules that consume it (encoder, decoder, layout introspection) all
depend on this leaf instead of on each other.

Frozen on purpose: a compiled schema cannot be mutated after
compilation, so the encoder and the decoder can never disagree about
what a field is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..constraints import Custom, MaxLength, MinLength, Pattern, Range
from .btype import BinaryType

if TYPE_CHECKING:
    from ..checksum import Checksum
    from ..fields import (
        Align,
        Const,
        CountOf,
        LengthOf,
        Offset,
        Padding,
        When,
    )

MISSING = object()


@dataclass(frozen=True)
class FieldSpec:
    name: str
    btype: BinaryType
    annotation: Any = None
    origin: Any = None
    metadata: tuple[Any, ...] = ()
    default: Any = MISSING
    has_default: bool = False
    when: When | None = None
    length_of: LengthOf | None = None
    count_of: CountOf | None = None
    const: Const | None = None
    offset: Offset | None = None
    padding: Padding | None = None
    checksum: Checksum | None = None
    align: Align | None = None
    constraints: tuple[Range | MaxLength | MinLength | Pattern | Custom, ...] = ()
    fixed_size: int | None = None
    is_derived: bool = False
    is_context: bool = False

    @property
    def is_init_field(self) -> bool:
        return not self.is_derived


__all__ = ["MISSING", "FieldSpec"]
