"""Annotation resolution and schema compilation.

Compilation turns a model's annotations into :class:`FieldSpec` objects
and validates the schema up front, so a bad model fails at class
definition time (or at first use, when a forward reference cannot be
resolved yet) instead of producing undecodable bytes.
"""

from __future__ import annotations

import enum
import sys
import typing
from dataclasses import dataclass, field
from types import UnionType
from typing import Annotated, Any, cast, get_args, get_origin

from ..checksum import Checksum
from ..codecs import Codec
from ..constraints import Custom, MaxLength, MinLength, Pattern, Range
from ..errors import SchemaError
from ..fields import (
    Align,
    Array,
    Bits,
    ByteOrder,
    Const,
    CountOf,
    EnumField,
    Fixed,
    Greedy,
    LengthOf,
    Magic,
    NullTerminated,
    Offset,
    Padding,
    Prefixed,
    Sized,
    TaggedUnion,
    Terminated,
    When,
    same_when,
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
    # Only Annotated[...] carries metadata. Every other generic (a
    # union, list[...], ...) is returned whole: splitting on
    # get_args()[0] would collapse `Circle | Square` to `Circle` and
    # hide the union from the caller.
    if hasattr(ann, "__metadata__"):
        return ann.__origin__, _flatten_metadata(tuple(ann.__metadata__))  # type: ignore[attr-defined]
    if get_origin(ann) is Annotated:
        args = get_args(ann)
        if args:
            return args[0], _flatten_metadata(tuple(args[1:]))
    return ann, ()


def prefix_spec(prefix_type: Any) -> IntegerCodec | VarIntCodec:
    """Resolve a ``Prefixed``/``Array`` count-prefix type to its codec.

    The prefix type must carry an integer or varint codec; anything else
    (a bare ``int``, a varint used where an integer is expected, ...) is
    a schema error instead of silently defaulting to UInt16.
    """
    _base, meta = split_annotated(prefix_type)
    for m in meta:
        if isinstance(m, (IntegerCodec, VarIntCodec)):
            return m
    raise SchemaError(
        f"Prefix type {prefix_type!r} needs an integer or varint type "
        "(e.g. UInt16, ULEB128)"
    )


def _parse_primitive_spec(
    spec: FieldSpec, base: Any, metadata: tuple[Any, ...]
) -> None:
    # A field has at most one binary representation; e.g. Integer(8)
    # and Bits(3) together are contradictory, not a precedence rule.
    representations: list[str] = []
    for meta in metadata:
        if isinstance(meta, IntegerCodec):
            representations.append("IntegerCodec")
            if meta.bits < 1:
                raise SchemaError(
                    f"Field '{spec.name}': integer width must be at least 1, "
                    f"got {meta.bits}"
                )
            if meta.byte_order is not None and meta.byte_order not in (
                "big",
                "little",
            ):
                raise SchemaError(
                    f"Field '{spec.name}': byte_order must be 'big' or 'little', "
                    f"got {meta.byte_order!r}"
                )
            spec.int_spec = meta
            spec.kind = "int"
        elif isinstance(meta, FloatCodec):
            representations.append("FloatCodec")
            if meta.bits not in (16, 32, 64):
                raise SchemaError(
                    f"Field '{spec.name}': float width must be 16, 32, or 64, "
                    f"got {meta.bits}"
                )
            spec.float_spec = meta
            spec.kind = "float"
        elif isinstance(meta, BoolCodec):
            representations.append("BoolCodec")
            spec.kind = "bool"
        elif isinstance(meta, VarIntCodec):
            representations.append("VarIntCodec")
            if meta.kind not in ("uleb128", "sleb128"):
                raise SchemaError(
                    f"Field '{spec.name}': varint kind must be 'uleb128' or "
                    f"'sleb128', got {meta.kind!r}"
                )
            if meta.bits is not None and meta.bits < 1:
                raise SchemaError(
                    f"Field '{spec.name}': varint width must be at least 1, "
                    f"got {meta.bits}"
                )
            spec.varint_spec = meta
            spec.kind = "varint"
        elif isinstance(meta, Bits):
            representations.append("Bits")
            if meta.width < 1:
                raise SchemaError(
                    f"Field '{spec.name}': bit width must be at least 1, "
                    f"got {meta.width}"
                )
            spec.bits = meta
            spec.kind = "bit"
        elif isinstance(meta, Codec) or type(meta) is type and issubclass(meta, Codec):
            spec.codec = meta
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            spec.constraints.append(meta)
    if len(representations) > 1:
        raise SchemaError(
            f"Field '{spec.name}': conflicting binary representations "
            f"{', '.join(sorted(set(representations)))}; a field has one"
        )


def _int_fixed_size(spec: FieldSpec) -> int | None:
    if spec.int_spec is not None and spec.int_spec.bits % 8 == 0:
        return spec.int_spec.bits // 8
    if spec.int_spec is not None:
        return None  # bit-level
    return None


def _validate_markers(spec: FieldSpec, base: Any) -> None:
    """Reject contradictory or degenerate marker combinations."""
    name = spec.name
    # Role markers: a field has at most one role.
    roles = [
        label
        for label, marker in (
            ("Magic", spec.magic),
            ("Const", spec.const),
            ("Offset", spec.offset),
            ("Padding", spec.padding),
            ("Checksum", spec.checksum),
            ("LengthOf", spec.length_of),
            ("CountOf", spec.count_of),
        )
        if marker is not None
    ]
    if spec.codec is not None:
        roles.append("Codec")
    if len(roles) > 1:
        raise SchemaError(
            f"Field '{name}': conflicting markers {', '.join(roles)}; "
            "a field can have only one role"
        )
    # A list has one count mechanism: Array, Terminated, or Greedy.
    mechanisms = [
        label
        for label, marker in (
            ("Array", spec.array),
            ("Terminated", spec.terminated),
            ("Greedy", spec.greedy),
        )
        if marker is not None
    ]
    if len(mechanisms) > 1:
        raise SchemaError(
            f"Field '{name}': {', '.join(mechanisms)} conflict; a list has "
            "one count mechanism"
        )
    # Length mechanisms for bytes/str: at most one.
    if base is bytes or base is str:
        mechanisms = [
            label
            for label, marker in (
                ("Fixed", spec.fixed),
                ("Prefixed", spec.prefixed),
                ("NullTerminated", spec.null_terminated),
                ("Sized", spec.sized),
            )
            if marker is not None
        ]
        if len(mechanisms) > 1:
            raise SchemaError(
                f"Field '{name}': conflicting length markers "
                f"{', '.join(mechanisms)}; a field can have only one"
            )
        if base is bytes and spec.null_terminated is not None:
            raise SchemaError(
                f"Field '{name}': NullTerminated only applies to str fields"
            )
    if spec.fixed is not None and spec.fixed.length < 0:
        raise SchemaError(
            f"Field '{name}': Fixed length must be at least 0, got {spec.fixed.length}"
        )
    if spec.padding is not None and spec.padding.length < 0:
        raise SchemaError(
            f"Field '{name}': Padding length must be at least 0, "
            f"got {spec.padding.length}"
        )
    if spec.align is not None and spec.align.alignment < 1:
        raise SchemaError(
            f"Field '{name}': Align alignment must be at least 1, "
            f"got {spec.align.alignment}"
        )
    if spec.prefixed is not None:
        prefix_spec(spec.prefixed.prefix_type)
    if spec.array is not None and spec.array.count_prefix is not None:
        prefix_spec(spec.array.count_prefix)


def _compile_storage(ann: Any, name: str, parent: FieldSpec | None = None) -> FieldSpec:
    """Compile a codec's ``storage`` annotation into a FieldSpec.

    Storage must be self-delimiting: an int, float, bool, varint, nested
    model, or bytes/str with a length mechanism. A codec whose storage
    is missing or unsupported is a schema error at class definition
    time, not an encode-time surprise.

    The length mechanism (or integer/float width) usually lives on the
    field, not on the storage annotation -- e.g.
    ``Annotated[str, UpperCodec(), Prefixed(UInt8)]`` -- so markers the
    storage annotation does not carry are inherited from the field
    (``parent``); the storage annotation's own markers win.
    """
    base, metadata = split_annotated(ann)
    sub = FieldSpec(name=name, annotation=ann, origin=base, metadata=metadata)
    for meta in metadata:
        if isinstance(meta, Fixed):
            sub.fixed = meta
        elif isinstance(meta, Prefixed):
            sub.prefixed = meta
        elif isinstance(meta, NullTerminated):
            sub.null_terminated = meta
        elif isinstance(meta, Sized):
            sub.sized = meta
        elif isinstance(meta, ByteOrder):
            sub.byte_order = meta.order
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            sub.constraints.append(meta)
    _parse_primitive_spec(sub, base, metadata)
    _validate_markers(sub, base)
    if parent is not None:
        if sub.fixed is None:
            sub.fixed = parent.fixed
        if sub.prefixed is None:
            sub.prefixed = parent.prefixed
        if sub.null_terminated is None:
            sub.null_terminated = parent.null_terminated
        if sub.sized is None:
            sub.sized = parent.sized
        if sub.int_spec is None:
            sub.int_spec = parent.int_spec
        if sub.varint_spec is None:
            sub.varint_spec = parent.varint_spec
        if sub.float_spec is None:
            sub.float_spec = parent.float_spec
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel  # local import to avoid cycle

            if issubclass(base, (BinaryModel, BitModel)):
                sub.nested = base
                sub.kind = "model"
                sub.fixed_size = base.fixed_size()
                return sub
        except (ImportError, TypeError):
            pass
        if issubclass(base, enum.Enum):
            sub.enum_type = base
            sub.kind = "enum"
            if sub.enum_field is None:
                sub.enum_field = EnumField(_default_int_for_enum())
            _underlying_base, underlying_meta = split_annotated(
                sub.enum_field.underlying
            )
            for m in underlying_meta:
                if isinstance(m, IntegerCodec):
                    sub.int_spec = m
                    sub.fixed_size = _int_fixed_size(sub)
            return sub
    if base is int:
        if sub.int_spec is None and sub.varint_spec is None:
            raise SchemaError(
                f"Field '{name}': codec storage needs an integer type "
                "(e.g. UInt64, ULEB128)"
            )
        if sub.int_spec is not None:
            sub.fixed_size = _int_fixed_size(sub)
        return sub
    if base is float:
        if sub.float_spec is None:
            raise SchemaError(
                f"Field '{name}': codec storage needs a float type (e.g. Float32)"
            )
        sub.fixed_size = sub.float_spec.bits // 8
        return sub
    if base is bool:
        sub.kind = "bool"
        sub.fixed_size = 1
        return sub
    if base is bytes:
        sub.kind = "bytes"
        if sub.fixed is None and sub.prefixed is None and sub.sized is None:
            raise SchemaError(
                f"Field '{name}': codec storage for bytes needs Fixed, "
                "Prefixed, or Sized metadata"
            )
        if sub.fixed is not None:
            sub.fixed_size = sub.fixed.length
        return sub
    if base is str:
        sub.kind = "str"
        if (
            sub.fixed is None
            and sub.prefixed is None
            and sub.null_terminated is None
            and sub.sized is None
        ):
            raise SchemaError(
                f"Field '{name}': codec storage for str needs Fixed, Prefixed, "
                "NullTerminated, or Sized metadata"
            )
        if sub.fixed is not None:
            sub.fixed_size = sub.fixed.length
        return sub
    raise SchemaError(f"Field '{name}': unsupported codec storage type {ann!r}")


def _compile_element(ann: Any, name: str) -> FieldSpec:
    """Compile a list element annotation into a FieldSpec."""
    base, metadata = split_annotated(ann)
    sub = FieldSpec(name=name, annotation=ann, origin=base, metadata=metadata)
    for meta in metadata:
        if isinstance(meta, Fixed):
            sub.fixed = meta
        elif isinstance(meta, Prefixed):
            sub.prefixed = meta
        elif isinstance(meta, NullTerminated):
            sub.null_terminated = meta
        elif isinstance(meta, EnumField):
            sub.enum_field = meta
        elif isinstance(meta, ByteOrder):
            sub.byte_order = meta.order
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            sub.constraints.append(meta)
    _parse_primitive_spec(sub, base, metadata)
    _validate_markers(sub, base)
    # Codec element: the codec's storage satisfies the type requirement.
    if sub.codec is not None:
        storage = getattr(sub.codec, "storage", None)
        if storage is None:
            raise SchemaError(f"Field '{name}': codec has no storage type")
        sub.codec_storage_spec = _compile_storage(storage, name, parent=sub)
        sub.kind = "codec"
        return sub
    # Nested model element.
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel  # local import to avoid cycle

            if issubclass(base, (BinaryModel, BitModel)):
                sub.nested = base
                sub.kind = "model"
                sub.fixed_size = base.fixed_size()
                return sub
        except (ImportError, TypeError):
            pass
        if issubclass(base, enum.Enum):
            sub.enum_type = base
            sub.kind = "enum"
            if sub.enum_field is None:
                sub.enum_field = EnumField(_default_int_for_enum())
            _underlying_base, underlying_meta = split_annotated(
                sub.enum_field.underlying
            )
            for m in underlying_meta:
                if isinstance(m, IntegerCodec):
                    sub.int_spec = m
                    sub.fixed_size = _int_fixed_size(sub)
            return sub
        if issubclass(base, list):
            raise SchemaError(f"Field '{name}': nested lists are not supported")
    origin = get_origin(base)
    if origin is UnionType or origin is typing.Union:
        raise SchemaError(f"Field '{name}': union list elements are not supported")
    if base is int and sub.kind == "":
        raise SchemaError(
            f"Field '{name}': bare int in collection needs a binary type (e.g. UInt8)"
        )
    if base is float and sub.kind == "":
        raise SchemaError(
            f"Field '{name}': bare float in collection needs a binary type (e.g. Float32)"
        )
    if base is bool and sub.kind == "":
        sub.kind = "bool"
        sub.fixed_size = 1
    if base is bytes:
        sub.kind = "bytes"
        if sub.fixed is None and sub.prefixed is None:
            raise SchemaError(
                f"Field '{name}': bytes list elements need Fixed or Prefixed "
                "framing, e.g. Annotated[bytes, Fixed(4)]"
            )
        if sub.fixed is not None:
            sub.fixed_size = sub.fixed.length
    if base is str:
        sub.kind = "str"
        if sub.fixed is None and sub.prefixed is None and sub.null_terminated is None:
            raise SchemaError(
                f"Field '{name}': str list elements need Fixed, Prefixed, or "
                "NullTerminated framing"
            )
        if sub.fixed is not None:
            sub.fixed_size = sub.fixed.length
    if sub.kind == "":
        raise SchemaError(f"Field '{name}': unsupported list element type {ann!r}")
    if sub.kind == "int" and sub.int_spec is not None:
        sub.fixed_size = _int_fixed_size(sub)
    if sub.kind == "float" and sub.float_spec is not None:
        sub.fixed_size = sub.float_spec.bits // 8
    return sub


def _default_int_for_enum() -> Any:
    from ..types import UInt8

    return UInt8


def _validate_offsets(cls: Any, specs: list[FieldSpec]) -> None:
    """An Offset's target must exist, come after the offset field, and
    be a byte-aligned, unconditional field (offsets are byte positions).
    The offset field itself is unconditional, so its value is always
    available when the target is decoded.
    """
    by_name = {s.name: s for s in specs}
    for i, spec in enumerate(specs):
        if spec.offset is None:
            continue
        if spec.when is not None:
            raise SchemaError(
                f"Field '{spec.name}': Offset field cannot be conditional"
            )
        target_name = spec.offset.target
        target = by_name.get(target_name)
        if target is None:
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} "
                f"is not a field of {cls.__name__}"
            )
        if specs.index(target) <= i:
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} must be "
                "declared after the offset field"
            )
        if target.kind == "bit":
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} is a bit "
                "field; offsets are byte positions"
            )
        if target.when is not None:
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} is "
                "conditional; offsets need an unconditional target"
            )


def compile_fields(cls: Any, hints: dict[str, Any] | None = None) -> list[FieldSpec]:
    """Compile a model class's annotations into field specs.

    ``hints`` may carry pre-resolved annotations (from ``__init_subclass__``
    eager compilation); when omitted they are resolved here.
    """
    if hints is None:
        try:
            hints = typing.get_type_hints(cls, include_extras=True)
        except Exception as exc:
            raise SchemaError(
                f"Cannot resolve annotations for {cls.__name__}: {exc}"
            ) from exc

    # Mark the class as compiling so fixed_size() (called while a nested
    # model field is compiled) returns None instead of re-entering this
    # function for a recursive model.
    cls._binal_compiling = True
    try:
        return _compile_fields_inner(cls, hints)
    finally:
        cls._binal_compiling = False


def _compile_fields_inner(cls: Any, hints: dict[str, Any]) -> list[FieldSpec]:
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
    _validate_offsets(cls, specs)
    for spec in specs:
        _validate_byte_order(spec, spec.name)
    return specs


def _apply_const(spec: FieldSpec, name: str, base: Any) -> None:
    """Validate a Const marker against the field's type.

    The constant's type must match the field, and an integer constant
    must fit its width. For bytes/str without a length mechanism, the
    length is inferred from the constant. The field becomes derived:
    it takes no constructor argument and always holds the constant.
    """
    assert spec.const is not None
    value = spec.const.value
    if base is int:
        if type(value) is not int:
            raise SchemaError(f"Field '{name}': Const value {value!r} is not an int")
        if spec.int_spec is not None:
            bits = spec.int_spec.bits
            signed = spec.int_spec.signed
            lo = -(1 << (bits - 1)) if signed else 0
            hi = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
            if not (lo <= value <= hi):
                raise SchemaError(
                    f"Field '{name}': Const value {value} does not fit "
                    f"in {bits}-bit {'signed' if signed else 'unsigned'} int"
                )
        elif (
            spec.varint_spec is not None
            and spec.varint_spec.kind == "uleb128"
            and value < 0
        ):
            raise SchemaError(
                f"Field '{name}': Const value {value} is negative "
                "for an unsigned varint"
            )
    elif base is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaError(f"Field '{name}': Const value {value!r} is not a float")
    elif base is bool:
        if type(value) is not bool:
            raise SchemaError(f"Field '{name}': Const value {value!r} is not a bool")
    elif base is bytes:
        if not isinstance(value, (bytes, bytearray)):
            raise SchemaError(f"Field '{name}': Const value {value!r} is not bytes")
        if spec.fixed is None and spec.prefixed is None and spec.sized is None:
            spec.fixed = Fixed(len(value))
    elif base is str:
        if type(value) is not str:
            raise SchemaError(f"Field '{name}': Const value {value!r} is not a str")
        if (
            spec.fixed is None
            and spec.prefixed is None
            and spec.null_terminated is None
            and spec.sized is None
        ):
            spec.fixed = Fixed(len(value.encode("utf-8")))
    elif isinstance(base, type) and issubclass(base, enum.Enum):
        if not isinstance(value, base):
            raise SchemaError(
                f"Field '{name}': Const value {value!r} is not a {base.__name__}"
            )
    else:
        raise SchemaError(f"Field '{name}': Const is not supported for type {base!r}")
    spec.is_derived = True


def effective_byte_order(spec: FieldSpec, model_byte_order: str) -> str:
    """The byte order a field is read/written with.

    A ByteOrder marker wins, then an IntegerCodec(byte_order=...)
    override, then the model's byte order.
    """
    if spec.byte_order is not None:
        return spec.byte_order
    if spec.int_spec is not None and spec.int_spec.byte_order:
        return spec.int_spec.byte_order
    return model_byte_order


def _validate_byte_order(spec: FieldSpec, name: str) -> None:
    """A ByteOrder marker only applies to int, float, enum, and model fields."""
    if spec.byte_order is not None:
        if spec.byte_order not in ("big", "little"):
            raise SchemaError(
                f"Field '{name}': byte_order must be 'big' or 'little', "
                f"got {spec.byte_order!r}"
            )
        if spec.kind not in ("int", "float", "enum", "model"):
            raise SchemaError(
                f"Field '{name}': ByteOrder only applies to int, float, "
                f"enum, and nested-model fields, not {spec.kind or 'this type'}"
            )
    if spec.element_spec is not None:
        _validate_byte_order(spec.element_spec, name)
    if spec.codec_storage_spec is not None:
        _validate_byte_order(spec.codec_storage_spec, name)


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
        elif isinstance(meta, Const):
            spec.const = meta
        elif isinstance(meta, ByteOrder):
            spec.byte_order = meta.order
        elif isinstance(meta, Offset):
            spec.offset = meta
        elif isinstance(meta, Terminated):
            spec.terminated = meta
        elif isinstance(meta, Greedy):
            spec.greedy = meta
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
    _validate_markers(spec, base)

    # Custom codec: the codec's storage satisfies the type requirement,
    # so this is checked before the primitive-type branches below. A
    # codec on an int/str/float field is valid; a codec without storage
    # is a schema error, not an encode-time surprise.
    for meta in metadata:
        if isinstance(meta, Codec) or (
            isinstance(meta, type) and issubclass(meta, Codec)
        ):
            spec.codec = meta
            storage = getattr(cast(Any, meta), "storage", None)
            if storage is None:
                raise SchemaError(f"Field '{name}': codec has no storage type")
            spec.codec_storage_spec = _compile_storage(storage, name, parent=spec)
            spec.kind = "codec"
            return spec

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
        if spec.int_spec is None:
            raise SchemaError(
                f"Field '{name}': Checksum field needs an integer type (e.g. UInt32)"
            )
        spec.fixed_size = _int_fixed_size(spec)
        return spec
    if spec.length_of is not None or spec.count_of is not None:
        spec.kind = "derived"
        spec.is_derived = True
        if spec.int_spec is None:
            raise SchemaError(
                f"Field '{name}': LengthOf/CountOf field needs an integer "
                "type (e.g. UInt16)"
            )
        spec.fixed_size = _int_fixed_size(spec)
        return spec
    if spec.offset is not None:
        # An offset is an integer whose value is the target field's byte
        # position; it is derived, so it takes no constructor argument.
        spec.kind = "offset"
        spec.is_derived = True
        if spec.offset.base not in ("start", "self"):
            raise SchemaError(
                f"Field '{name}': Offset base must be 'start' or 'self', "
                f"got {spec.offset.base!r}"
            )
        if spec.int_spec is None:
            raise SchemaError(
                f"Field '{name}': Offset field needs an integer type (e.g. UInt16)"
            )
        spec.fixed_size = _int_fixed_size(spec)
        return spec

    if spec.const is not None:
        _apply_const(spec, name, base)

    # Union / Optional.
    origin = get_origin(base)
    if origin is UnionType or origin is typing.Union:
        args = get_args(base)
        non_none = tuple(a for a in args if a is not type(None))
        if len(non_none) == 1 and len(args) == 2:
            # Optional[X] -- an absent value has no wire representation,
            # so it is only meaningful behind a When guard. Without one,
            # encode would silently write nothing and decode would fail.
            if spec.when is None:
                raise SchemaError(
                    f"Field '{name}': Optional field needs a When guard, "
                    'e.g. Annotated[X | None, When("flag", equals=True)]'
                )
            if spec.tagged_union is not None:
                raise SchemaError(
                    f"Field '{name}': TaggedUnion requires a union-typed "
                    "field, not Optional"
                )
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
        if spec.tagged_union is None:
            raise SchemaError(
                f"Field '{name}': union field needs TaggedUnion metadata, "
                'e.g. Annotated[A | B, TaggedUnion(discriminator="kind", '
                "variants={...})]"
            )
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
        if spec.array is None and spec.terminated is None and spec.greedy is None:
            raise SchemaError(
                f"Field '{name}': list fields need Array(...), "
                "Terminated(...), or Greedy() metadata, e.g. "
                "Annotated[list[Float32], Array(count_prefix=UInt16)]"
            )
        if spec.sized is not None:
            raise SchemaError(
                f"Field '{name}': Sized does not apply to list fields; "
                "Array(count=...) or Array(count_prefix=...) sizes the list"
            )
        if spec.array is not None:
            if spec.array.count is not None and spec.array.count_prefix is not None:
                raise SchemaError(
                    f"Field '{name}': Array cannot specify both count and "
                    "count_prefix; pick one"
                )
            if isinstance(spec.array.count, int):
                elem_bits = _field_fixed_bits(spec.element_spec)
                if elem_bits is not None and elem_bits % 8 == 0:
                    spec.fixed_size = spec.array.count * (elem_bits // 8)
        return spec

    # Nested model.
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel

            if issubclass(base, (BinaryModel, BitModel)):
                spec.kind = "model"
                spec.nested = base
                spec.fixed_size = base.fixed_size()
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

    raise SchemaError(f"Field '{name}': unsupported type {ann!r}")


def _validate_dependencies(cls: Any, specs: list[FieldSpec]) -> None:
    specs_by_name = {s.name: s for s in specs}
    order = {s.name: i for i, s in enumerate(specs)}
    # References that must point at an *earlier* field, because decode
    # reads fields in declaration order and the value is needed when the
    # referencing field is read.
    ordered_refs: list[tuple[str, str]] = []
    # References with no ordering requirement (the referenced field is
    # self-delimiting, or is verified after the whole model is read).
    unordered_refs: list[tuple[str, str]] = []
    for spec in specs:
        if spec.when is not None and spec.when.field is not None:
            ordered_refs.append((spec.name, spec.when.field))
        if spec.sized is not None:
            ordered_refs.append((spec.name, spec.sized.field))
        if spec.array is not None and isinstance(spec.array.count, str):
            ordered_refs.append((spec.name, spec.array.count))
        if spec.tagged_union is not None:
            ordered_refs.append((spec.name, spec.tagged_union.discriminator))
        if spec.length_of is not None:
            unordered_refs.append((spec.name, spec.length_of.field))
        if spec.count_of is not None:
            unordered_refs.append((spec.name, spec.count_of.field))
        if spec.checksum is not None:
            # A checksum is verified when it is read, so the fields it
            # covers must already have been read: they must be earlier.
            for ref in spec.checksum.fields:
                ordered_refs.append((spec.name, ref))

    for referrer, ref in ordered_refs + unordered_refs:
        if ref not in specs_by_name:
            raise SchemaError(
                f"Field '{referrer}': references unknown field '{ref}' in {cls.__name__}"
            )
        if ref == referrer:
            raise SchemaError(f"Field '{referrer}': cannot reference itself")
    for referrer, ref in ordered_refs:
        if order[ref] >= order[referrer]:
            raise SchemaError(
                f"Field '{referrer}': references '{ref}', which is declared "
                "after it; references must point at earlier fields"
            )

    # Dependency cycles among *derived* values (e.g. two LengthOf fields
    # deriving from each other) would silently compute zeros; reject
    # them. Sizing references (Sized, array counts) point the other way
    # -- a LengthOf over a Sized field is the normal length-prefix
    # pattern, not a cycle -- so they are not derivation edges.
    graph: dict[str, list[str]] = {name: [] for name in specs_by_name}
    for spec in specs:
        if spec.length_of is not None:
            graph[spec.name].append(spec.length_of.field)
        if spec.count_of is not None:
            graph[spec.name].append(spec.count_of.field)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(node: str, path: list[str]) -> None:
        if node in visited:
            return
        if node in visiting:
            cycle = " -> ".join([*path, node])
            raise SchemaError(f"Circular field dependency in {cls.__name__}: {cycle}")
        visiting.add(node)
        path.append(node)
        for nxt in graph[node]:
            _visit(nxt, path)
        path.pop()
        visiting.discard(node)
        visited.add(node)

    for name in graph:
        _visit(name, [])

    # A TaggedUnion marker only makes sense on a union-typed field, and
    # its variants must be models.
    for spec in specs:
        if spec.tagged_union is not None and spec.kind != "union":
            raise SchemaError(
                f"Field '{spec.name}': TaggedUnion requires a union-typed field"
            )
        if spec.kind == "union" and spec.tagged_union is not None:
            from ..model import BinaryModel, BitModel  # local import

            # Forward references: a variant may be named as a string
            # ("Branch") so a recursive union can name a class that is
            # still being defined. Resolve it against the model's module.
            for key, variant in list(spec.tagged_union.variants.items()):
                if isinstance(variant, str):
                    module = sys.modules.get(cls.__module__)
                    resolved = getattr(module, variant, None) if module else None
                    if resolved is None:
                        raise SchemaError(
                            f"Field '{spec.name}': TaggedUnion variant "
                            f"{variant!r} is not defined in {cls.__module__}"
                        )
                    spec.tagged_union.variants[key] = resolved
            for variant in spec.tagged_union.variants.values():
                if not (
                    isinstance(variant, type)
                    and issubclass(variant, (BinaryModel, BitModel))
                ):
                    raise SchemaError(
                        f"Field '{spec.name}': TaggedUnion variant "
                        f"{variant!r} is not a BinaryModel"
                    )
            for arg in spec.union_types:
                if arg is type(None):
                    continue
                arg_base, _ = split_annotated(arg)
                if not (
                    isinstance(arg_base, type)
                    and issubclass(arg_base, (BinaryModel, BitModel))
                ):
                    raise SchemaError(
                        f"Field '{spec.name}': union member {arg!r} is not "
                        "a BinaryModel"
                    )

    # Checksum rules: a checksum cannot cover another checksum (the
    # encoder would digest placeholder zeros), and it cannot cover a
    # conditional field unless the checksum itself is conditional on
    # the identical condition (so both are present or both absent).
    for spec in specs:
        if spec.checksum is None:
            continue
        if not spec.checksum.fields:
            raise SchemaError(f"Field '{spec.name}': Checksum needs at least one field")
        for ref in spec.checksum.fields:
            target = specs_by_name[ref]
            if target.checksum is not None:
                raise SchemaError(
                    f"Field '{spec.name}': Checksum cannot cover another "
                    f"checksum field '{ref}'"
                )
            if target.when is not None:
                same_condition = same_when(spec.when, target.when)
                if not same_condition:
                    raise SchemaError(
                        f"Field '{spec.name}': Checksum cannot cover "
                        f"conditional field '{ref}' unless the checksum "
                        "has the same When condition"
                    )

    # A field whose size comes from a conditional length/count field:
    # when the length field is present the size comes from it; when it
    # is absent (its When condition is false) the field reads to the
    # end of the input instead. That fallback is only well-defined if
    # the field shares the length field's condition (both present or
    # both absent) or is the last field (so "to the end" is its own
    # data, not the following fields' bytes).
    for i, spec in enumerate(specs):
        sized_ref = spec.sized.field if spec.sized is not None else None
        count_ref = (
            spec.array.count
            if spec.array is not None and isinstance(spec.array.count, str)
            else None
        )
        for ref in (sized_ref, count_ref):
            if ref is None:
                continue
            target = specs_by_name[ref]
            if target.when is not None:
                same_condition = same_when(spec.when, target.when)
                if not same_condition and i != len(specs) - 1:
                    raise SchemaError(
                        f"Field '{spec.name}': size depends on conditional "
                        f"field '{ref}' but does not share its When "
                        "condition, so it must be the last field (when "
                        f"'{ref}' is absent, '{spec.name}' reads to the "
                        "end of the input)"
                    )

    # A greedy bytes field (no length mechanism) reads to the end of the
    # input, so it must be the last field or every field after it would
    # starve.
    for i, spec in enumerate(specs):
        if (
            spec.kind == "bytes"
            and spec.fixed is None
            and spec.prefixed is None
            and spec.sized is None
            and i != len(specs) - 1
        ):
            raise SchemaError(
                f"Field '{spec.name}': a bytes field without Fixed, "
                "Prefixed, or Sized reads to the end of the input and "
                "must be the last field"
            )
        if spec.kind == "list" and spec.greedy is not None and i != len(specs) - 1:
            raise SchemaError(
                f"Field '{spec.name}': a Greedy list reads to the end of "
                "the input and must be the last field"
            )


def _field_fixed_bits(spec: FieldSpec) -> int | None:
    """Fixed size of a field in bits, or None if it is dynamic."""
    if spec.kind == "bit":
        return spec.bits.width if spec.bits else 1
    if spec.kind == "int" and spec.int_spec is not None:
        return spec.int_spec.bits
    if spec.kind == "varint":
        return None
    if spec.kind == "float" and spec.float_spec is not None:
        return spec.float_spec.bits
    if spec.kind == "bool":
        return 8
    if spec.kind in ("bytes", "str"):
        if spec.fixed is not None:
            return spec.fixed.length * 8
        return None
    if spec.kind == "list":
        if spec.array is not None and isinstance(spec.array.count, int):
            if spec.element_spec is None:
                return None
            elem_bits = _field_fixed_bits(spec.element_spec)
            if elem_bits is None:
                return None
            return spec.array.count * elem_bits
        return None
    if spec.kind == "model" and spec.nested is not None:
        nested_size = spec.nested.fixed_size()
        return None if nested_size is None else nested_size * 8
    if spec.kind == "enum" and spec.int_spec is not None:
        return spec.int_spec.bits
    if spec.kind == "codec" and spec.codec_storage_spec is not None:
        return _field_fixed_bits(spec.codec_storage_spec)
    if spec.kind == "magic" and spec.magic is not None:
        return len(spec.magic.value) * 8
    if spec.kind == "padding" and spec.padding is not None:
        return spec.padding.length * 8
    if spec.fixed_size is not None:
        return spec.fixed_size * 8
    return None


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def compute_fixed_size(specs: list[FieldSpec]) -> int | None:
    """Total fixed size in bytes, or None if any field is dynamic.

    Simulates the writer: bit fields accumulate, byte-aligned fields
    flush pending bits, and Align rounds the position up.
    """
    pos_bits = 0
    for spec in specs:
        if spec.when is not None:
            return None
        if spec.align is not None:
            pos_bits = _round_up(pos_bits, 8)
            pos_bits = _round_up(pos_bits, spec.align.alignment * 8)
        size_bits = _field_fixed_bits(spec)
        if size_bits is None:
            return None
        if spec.kind != "bit":
            pos_bits = _round_up(pos_bits, 8)
        pos_bits += size_bits
    return (pos_bits + 7) // 8


def compute_field_layout(
    specs: list[FieldSpec],
) -> list[tuple[int | None, int | None]]:
    """Byte offset and byte size per field, or None where not statically known.

    Bit fields report the byte offset of their first bit and a size of
    None (they share bytes with their neighbours). Once a field is
    dynamic or conditional, every later offset is unknown.
    """
    layout: list[tuple[int | None, int | None]] = []
    pos_bits = 0
    dynamic = False
    for spec in specs:
        if dynamic or spec.when is not None:
            layout.append((None, _field_size_bytes(spec)))
            dynamic = True
            continue
        if spec.align is not None:
            pos_bits = _round_up(pos_bits, 8)
            pos_bits = _round_up(pos_bits, spec.align.alignment * 8)
        if spec.kind == "bit":
            offset = pos_bits // 8
        else:
            offset = (pos_bits + 7) // 8
        layout.append((offset, _field_size_bytes(spec)))
        size_bits = _field_fixed_bits(spec)
        if size_bits is None:
            dynamic = True
            continue
        if spec.kind != "bit":
            pos_bits = _round_up(pos_bits, 8)
        pos_bits += size_bits
    return layout


def _field_size_bytes(spec: FieldSpec) -> int | None:
    """Fixed size of a field in whole bytes, or None if not byte-sized."""
    if spec.kind == "bit":
        return None
    bits = _field_fixed_bits(spec)
    if bits is None or bits % 8 != 0:
        return None
    return bits // 8


__all__ = [
    "FieldSpec",
    "compile_fields",
    "compute_field_layout",
    "compute_fixed_size",
    "prefix_spec",
]
