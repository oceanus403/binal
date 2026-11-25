"""Annotation resolution and schema compilation."""

from __future__ import annotations

import enum
import typing
from dataclasses import dataclass, field
from types import UnionType
from typing import Any, cast, get_args, get_origin

from ..checksum import Checksum
from ..codecs import Codec
from ..constraints import Custom, MaxLength, MinLength, Pattern, Range
from ..errors import SchemaError
from ..fields import (
    Align,
    Array,
    Bits,
    CountOf,
    EnumField,
    Fixed,
    LengthOf,
    Magic,
    NullTerminated,
    Padding,
    Prefixed,
    Sized,
    TaggedUnion,
    When,
)
from ..types import BoolCodec, FloatCodec, IntegerCodec, VarIntCodec

_MISSING = object()


@dataclass
class FieldSpec:
    name: str
    annotation: Any = None
    origin: Any = None
    metadata: tuple[Any, ...] = ()
    default: Any = _MISSING
    has_default: bool = False
    # Kind: int, float, bool, bytes, str, list, model, bitmodel, enum,
    # union, codec, varint
    kind: str = ""
    int_spec: IntegerCodec | None = None
    float_spec: FloatCodec | None = None
    varint_spec: VarIntCodec | None = None
    element: Any = None  # annotation of list element
    element_spec: FieldSpec | None = None
    nested: Any = None  # nested model class
    enum_type: Any = None
    union_types: tuple[Any, ...] = ()
    codec: Any = None  # Codec instance or class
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
    magic: Magic | None = None
    padding: Padding | None = None
    checksum: Checksum | None = None
    align: Align | None = None
    tagged_union: TaggedUnion | None = None
    constraints: list[Any] = field(default_factory=list[Any])
    fixed_size: int | None = None
    is_derived: bool = False

    @property
    def is_init_field(self) -> bool:
        return not self.is_derived


def _flatten_metadata(metadata: tuple[Any, ...]) -> tuple[Any, ...]:
    flat: list[Any] = []
    for meta in metadata:
        if hasattr(meta, "__metadata__"):
            # Nested Annotated alias, e.g. Annotated[int, Integer(24)].
            flat.extend(_flatten_metadata(tuple(meta.__metadata__)))  # type: ignore[attr-defined]
        else:
            flat.append(meta)
    return tuple(flat)


def split_annotated(ann: Any) -> tuple[Any, tuple[Any, ...]]:
    # typing.get_origin(Annotated[int, x]) returns Annotated in py3.11+
    # get_args returns (int, x, ...)
    if get_origin(ann) is not None:
        args = get_args(ann)
        # Annotated is detected by origin being Annotated-like; check first
        # arg handling via __metadata__ attribute as fallback.
        if hasattr(ann, "__metadata__"):
            return ann.__origin__, _flatten_metadata(tuple(ann.__metadata__))  # type: ignore[attr-defined]
        if args:
            return args[0], _flatten_metadata(tuple(args[1:]))
    if hasattr(ann, "__metadata__"):
        return ann.__origin__, _flatten_metadata(tuple(ann.__metadata__))  # type: ignore[attr-defined]
    return ann, ()


def _parse_primitive_spec(
    spec: FieldSpec, base: Any, metadata: tuple[Any, ...]
) -> None:
    for meta in metadata:
        if isinstance(meta, IntegerCodec):
            spec.int_spec = meta
            spec.kind = "int"
        elif isinstance(meta, FloatCodec):
            spec.float_spec = meta
            spec.kind = "float"
        elif isinstance(meta, BoolCodec):
            spec.kind = "bool"
        elif isinstance(meta, VarIntCodec):
            spec.varint_spec = meta
            spec.kind = "varint"
        elif isinstance(meta, Bits):
            spec.bits = meta
            spec.kind = "bit"
        elif isinstance(meta, Codec) or type(meta) is type and issubclass(meta, Codec):
            spec.codec = meta
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            spec.constraints.append(meta)


def _int_fixed_size(spec: FieldSpec) -> int | None:
    if spec.int_spec is not None and spec.int_spec.bits % 8 == 0:
        return spec.int_spec.bits // 8
    if spec.int_spec is not None:
        return None  # bit-level
    return None


def _compile_element(ann: Any, name: str) -> FieldSpec:
    """Compile a list element annotation into a FieldSpec."""
    base, metadata = split_annotated(ann)
    sub = FieldSpec(name=name, annotation=ann, origin=base, metadata=metadata)
    _parse_primitive_spec(sub, base, metadata)
    # Nested model element.
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel  # local import to avoid cycle

            if issubclass(base, (BinaryModel, BitModel)):
                sub.nested = base
                sub.kind = "model"
                return sub
        except (ImportError, TypeError):
            pass
        if issubclass(base, enum.Enum):
            sub.enum_type = base
            sub.kind = "enum"
            sub.enum_field = EnumField(_default_int_for_enum())
            return sub
    if base is int and sub.kind == "":
        raise SchemaError(
            f"Field '{name}': bare int in collection needs a binary type (e.g. UInt8)"
        )
    if base is float and sub.kind == "":
        raise SchemaError(
            f"Field '{name}': bare float in collection needs a binary type (e.g. Float32)"
        )
    if base is bytes:
        sub.kind = "bytes"
    if base is str:
        sub.kind = "str"
    return sub


def _default_int_for_enum() -> Any:
    from ..types import UInt8

    return UInt8


def compile_fields(cls: Any) -> list[FieldSpec]:
    """Compile a model class's annotations into field specs."""
    try:
        hints = typing.get_type_hints(cls, include_extras=True)
    except Exception as exc:
        raise SchemaError(
            f"Cannot resolve annotations for {cls.__name__}: {exc}"
        ) from exc

    # Preserve definition order from __annotations__.
    names = list(getattr(cls, "__annotations__", {}).keys())
    # get_type_hints may include inherited fields; include them in order.
    for name in hints:
        if name not in names:
            names.append(name)

    specs: list[FieldSpec] = []
    for name in names:
        if name.startswith("_"):
            continue
        ann = hints[name]
        spec = _compile_one(cls, name, ann)
        specs.append(spec)

    _validate_dependencies(cls, specs)
    return specs


def _compile_one(cls: Any, name: str, ann: Any) -> FieldSpec:
    base, metadata = split_annotated(ann)
    spec = FieldSpec(name=name, annotation=ann, origin=base, metadata=metadata)

    # Class-level default.
    if name in getattr(cls, "__dict__", {}):
        spec.default = cls.__dict__[name]
        spec.has_default = True

    # Collect markers first.
    for meta in metadata:
        if isinstance(meta, Prefixed):
            spec.prefixed = meta
        elif isinstance(meta, Fixed):
            spec.fixed = meta
        elif isinstance(meta, NullTerminated):
            spec.null_terminated = meta
        elif isinstance(meta, Array):
            spec.array = meta
        elif isinstance(meta, EnumField):
            spec.enum_field = meta
        elif isinstance(meta, When):
            spec.when = meta
        elif isinstance(meta, LengthOf):
            spec.length_of = meta
        elif isinstance(meta, CountOf):
            spec.count_of = meta
        elif isinstance(meta, Sized):
            spec.sized = meta
        elif isinstance(meta, Magic):
            spec.magic = meta
        elif isinstance(meta, Padding):
            spec.padding = meta
        elif isinstance(meta, Checksum):
            spec.checksum = meta
        elif isinstance(meta, Align):
            spec.align = meta
        elif isinstance(meta, TaggedUnion):
            spec.tagged_union = meta
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            spec.constraints.append(meta)

    _parse_primitive_spec(spec, base, metadata)

    # Codec (instance or class) in metadata.
    for meta in metadata:
        if isinstance(meta, Codec) or (
            isinstance(meta, type) and issubclass(meta, Codec)
        ):
            spec.codec = meta
            spec.kind = "codec"
            storage = getattr(cast(Any, meta), "storage", None)
            if storage is not None:
                storage_base, storage_meta = split_annotated(storage)
                storage_spec = FieldSpec(
                    name=name, annotation=storage, origin=storage_base
                )
                _parse_primitive_spec(storage_spec, storage_base, storage_meta)
                # Storage may be a nested model or primitive.
                if isinstance(storage_base, type):
                    try:
                        from ..model import BinaryModel, BitModel

                        if issubclass(storage_base, (BinaryModel, BitModel)):
                            storage_spec.nested = storage_base
                            storage_spec.kind = "model"
                    except (ImportError, TypeError):
                        pass
                spec.codec_storage_spec = storage_spec
            break

    if spec.magic is not None:
        spec.kind = "magic"
        spec.fixed_size = len(spec.magic.value)
        spec.is_derived = True
        return spec
    if spec.padding is not None:
        spec.kind = "padding"
        spec.fixed_size = spec.padding.length
        spec.is_derived = True
        return spec
    if spec.checksum is not None:
        # Checksum field type determines its size (e.g. UInt32 -> 4).
        spec.kind = "checksum"
        spec.is_derived = True
        if spec.int_spec is not None:
            spec.fixed_size = _int_fixed_size(spec)
        return spec
    if spec.length_of is not None or spec.count_of is not None:
        spec.kind = "derived"
        spec.is_derived = True
        if spec.int_spec is not None:
            spec.fixed_size = _int_fixed_size(spec)
        return spec

    # Union / Optional.
    origin = get_origin(base)
    if origin is UnionType or origin is typing.Union:
        args = get_args(base)
        non_none = tuple(a for a in args if a is not type(None))
        if len(non_none) == 1 and len(args) == 2:
            # Optional[X] – treat as X with When usually present.
            inner = _compile_one(cls, name, non_none[0])
            # Preserve outer markers.
            inner.name = name
            inner.annotation = ann
            inner.when = spec.when or inner.when
            inner.constraints = spec.constraints + inner.constraints
            inner.default = spec.default
            inner.has_default = spec.has_default
            if inner.default is _MISSING and not inner.has_default:
                inner.has_default = True
                inner.default = None
            return inner
        spec.kind = "union"
        spec.union_types = args
        return spec

    # List / collections.
    if origin is list or base is list:
        args = get_args(base)
        elem_ann = args[0] if args else Any
        spec.kind = "list"
        spec.element = elem_ann
        spec.element_spec = _compile_element(elem_ann, name)
        if spec.array is None:
            raise SchemaError(
                f"Field '{name}': list fields need Array(...) metadata, "
                "e.g. Annotated[list[Float32], Array(count_prefix=UInt16)]"
            )
        return spec

    # Nested model.
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel

            if issubclass(base, (BinaryModel, BitModel)):
                spec.kind = "model"
                spec.nested = base
                return spec
        except (ImportError, TypeError):
            pass
        if issubclass(base, enum.Enum):
            spec.kind = "enum"
            spec.enum_type = base
            if spec.enum_field is None:
                spec.enum_field = EnumField(_default_int_for_enum())
            # Underlying size.
            _underlying_base, underlying_meta = split_annotated(
                spec.enum_field.underlying
            )
            for m in underlying_meta:
                if isinstance(m, IntegerCodec):
                    spec.int_spec = m
                    spec.fixed_size = _int_fixed_size(spec)
            return spec

    # Primitive types.
    if base is int:
        if spec.kind == "bit":
            return spec
        if spec.int_spec is None and spec.varint_spec is None:
            raise SchemaError(
                f"Field '{name}': bare int needs a binary type "
                "(e.g. UInt8, Int32, ULEB128, or Annotated[int, Bits(3)])"
            )
        if spec.kind == "":
            spec.kind = "int"
        spec.fixed_size = _int_fixed_size(spec)
        return spec
    if base is float:
        if spec.float_spec is None:
            raise SchemaError(
                f"Field '{name}': bare float needs a binary type (e.g. Float32)"
            )
        spec.kind = "float"
        spec.fixed_size = spec.float_spec.bits // 8
        return spec
    if base is bool:
        spec.kind = "bool"
        if spec.bits is not None:
            spec.kind = "bit"
        else:
            spec.fixed_size = 1
        return spec
    if base is bytes:
        spec.kind = "bytes"
        if spec.fixed is not None:
            spec.fixed_size = spec.fixed.length
        return spec
    if base is str:
        if (
            spec.fixed is None
            and spec.prefixed is None
            and spec.null_terminated is None
            and spec.sized is None
        ):
            raise SchemaError(
                f"Field '{name}': str needs Fixed, Prefixed, NullTerminated, or Sized metadata"
            )
        spec.kind = "str"
        if spec.fixed is not None:
            spec.fixed_size = spec.fixed.length
        return spec

    # Codec already handled above.
    if spec.kind == "codec":
        return spec

    raise SchemaError(f"Field '{name}': unsupported type {ann!r}")


def _validate_dependencies(cls: Any, specs: list[FieldSpec]) -> None:
    names = {s.name for s in specs}
    for spec in specs:
        refs: list[str] = []
        if spec.when is not None:
            refs.append(spec.when.field)
        if spec.length_of is not None:
            refs.append(spec.length_of.field)
        if spec.count_of is not None:
            refs.append(spec.count_of.field)
        if spec.sized is not None:
            refs.append(spec.sized.field)
        if spec.checksum is not None:
            refs.extend(spec.checksum.fields)
        if spec.tagged_union is not None:
            refs.append(spec.tagged_union.discriminator)
        if spec.array is not None and isinstance(spec.array.count, str):
            refs.append(spec.array.count)
        for ref in refs:
            if ref not in names:
                raise SchemaError(
                    f"Field '{spec.name}': references unknown field '{ref}' in {cls.__name__}"
                )
            if ref == spec.name:
                raise SchemaError(f"Field '{spec.name}': cannot reference itself")


def compute_fixed_size(specs: list[FieldSpec]) -> int | None:
    """Total fixed size in bytes, or None if any field is dynamic."""
    total = 0
    for spec in specs:
        if spec.when is not None:
            return None
        if spec.kind in ("bytes", "str", "list", "union", "varint"):
            # Dynamic unless fixed / sized with known size.
            if spec.fixed is not None:
                total += spec.fixed.length
                continue
            return None
        if spec.kind == "model" and spec.nested is not None:
            nested_size = spec.nested.fixed_size()
            if nested_size is None:
                return None
            total += nested_size
            continue
        if spec.fixed_size is None:
            return None
        total += spec.fixed_size
    return total


__all__ = ["FieldSpec", "compile_fields", "compute_fixed_size"]
