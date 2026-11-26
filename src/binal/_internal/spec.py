"""The compiled field spec: the data model of schema compilation.

A :class:`FieldSpec` is what a model's annotations compile to -- one
object per field carrying its binary representation, markers, and
derived sizes. It is plain data, no behavior, so the modules that
produce it (the compiler) and the modules that consume it (encoder,
decoder, layout introspection) all depend on this leaf instead of on
each other.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..constraints import Custom, MaxLength, MinLength, Pattern, Range

if TYPE_CHECKING:
    from ..checksum import Checksum
    from ..codecs import Codec
    from ..fields import (
        Align,
        Array,
        Bits,
        Const,
        CountOf,
        EnumField,
        Fixed,
        Greedy,
        LengthOf,
        NullTerminated,
        Offset,
        Padding,
        Prefixed,
        Sized,
        TaggedUnion,
        Terminated,
        When,
    )
    from ..model import BinaryModel
    from ..types import FloatCodec, IntegerCodec, VarIntCodec

MISSING = object()


@dataclass
class FieldSpec:
    name: str
    annotation: Any = None
    origin: Any = None
    metadata: tuple[Any, ...] = ()
    default: Any = MISSING
    has_default: bool = False
    # Kind: int, float, bool, bytes, str, list, model, bitmodel, enum,
    # union, codec, varint
    kind: str = ""
    int_spec: IntegerCodec | None = None
    float_spec: FloatCodec | None = None
    varint_spec: VarIntCodec | None = None
    element: Any = None  # annotation of list element
    element_spec: FieldSpec | None = None
    nested: type[BinaryModel] | None = None  # nested model class
    enum_type: type[enum.Enum] | None = None
    union_types: tuple[Any, ...] = ()
    codec: Codec[Any, Any] | type[Codec[Any, Any]] | None = (
        None  # Codec instance or class
    )
    codec_storage_spec: FieldSpec | None = None
    prefixed: Prefixed | None = None
    fixed: Fixed | None = None
    null_terminated: NullTerminated | None = None
    array: Array | None = None
    bits: Bits | None = None
    enum_field: EnumField | None = None
    when: When | None = None
    length_of: LengthOf | None = None
    count_of: CountOf | None = None
    sized: Sized | None = None
    const: Const | None = None
    offset: Offset | None = None
    terminated: Terminated | None = None
    greedy: Greedy | None = None
    # Field-level byte order ("big"/"little"), or None to use the
    # model's byte order. Normalized at compile time from a ByteOrder
    # marker or an IntegerCodec(byte_order=...) override.
    byte_order: str | None = None
    padding: Padding | None = None
    checksum: Checksum | None = None
    align: Align | None = None
    tagged_union: TaggedUnion | None = None
    constraints: list[Range | MaxLength | MinLength | Pattern | Custom] = field(
        default_factory=list[Range | MaxLength | MinLength | Pattern | Custom]
    )
    fixed_size: int | None = None
    is_derived: bool = False

    @property
    def is_init_field(self) -> bool:
        return not self.is_derived


__all__ = ["MISSING", "FieldSpec"]
