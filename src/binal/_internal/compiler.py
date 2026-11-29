"""Annotation resolution and schema compilation.

Compilation turns a model's annotations into :class:`FieldSpec` objects
and validates the schema up front, so a bad model fails at class
definition time (or at first use, when a forward reference cannot be
resolved yet) instead of producing undecodable bytes.

There is one binary-type compiler, :func:`compile_binary_type`: a
field, a list element, and a codec storage are all compiled by the
same function, called recursively, so a type that compiles in one
position compiles in all three. :func:`_compile_one` is the thin
field-level wrapper around it: it splits ``Annotated``, collects the
field-role markers (``When``, ``Const``, ``LengthOf``, ...) that are
not part of the wire type, and attaches them to the ``FieldSpec``.
"""

from __future__ import annotations

import builtins
import enum
import inspect
import sys
import types
import typing
from collections.abc import Sequence
from dataclasses import Field as DataclassField
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from types import UnionType as TypesUnionType
from typing import TYPE_CHECKING, Annotated, Any, get_args, get_origin

from ..checksum import Checksum
from ..codecs import Codec
from ..constraints import Custom, MaxLength, MinLength, Pattern, Range
from ..context import Context
from ..errors import SchemaError
from ..fields import (
    Align,
    Args,
    Array,
    Bits,
    ByteOrder,
    ByteOrderMark,
    Const,
    CountOf,
    EnumField,
    Greedy,
    LengthOf,
    NullTerminated,
    Offset,
    Padded,
    Padding,
    Prefixed,
    Ref,
    Sized,
    Space,
    TaggedUnion,
    Terminated,
    When,
)
from ..types import BoolCodec, ByteOrderName, Float, Integer, VarInt
from .btype import (
    BinaryType,
    BitType,
    BoolType,
    BytesType,
    CodecType,
    ConstrainedType,
    ContextType,
    CountComputed,
    CountFixed,
    CountGreedy,
    CountPrefix,
    CountRef,
    CountTerminated,
    EnumType,
    FixedFrame,
    FloatType,
    Frame,
    IntType,
    ListType,
    ModelType,
    PrefixedFrame,
    RefType,
    StrType,
    TerminatedFrame,
    UnionType,
    VarIntType,
    callable_dependencies,
    fixed_bits,
    kind_name,
    referenced_fields,
    size_references,
    unwrap,
)
from .expr import depends_on
from .generated import BoundedListCodec, TupleCodec
from .spec import (
    COMPILING,
    MISSING,
    Constraint,
    DerivedField,
    FieldSpec,
    ModelConfig,
    config_of,
)

if TYPE_CHECKING:
    from ..model import BinaryModel


def _flatten_metadata(metadata: tuple[Any, ...]) -> tuple[Any, ...]:
    flat: list[Any] = []
    for meta in metadata:
        if get_origin(meta) is Annotated:
            # Nested Annotated alias, e.g. Annotated[int, Integer(24)].
            flat.extend(_flatten_metadata(get_args(meta)[1:]))
        else:
            flat.append(meta)
    return tuple(flat)


def split_annotated(ann: Any) -> tuple[Any, tuple[Any, ...]]:
    # Only Annotated[...] carries metadata. Every other generic (a
    # union, list[...], ...) is returned whole: splitting on
    # get_args()[0] would collapse `Circle | Square` to `Circle` and
    # hide the union from the caller.
    if get_origin(ann) is Annotated:
        base, *metadata = get_args(ann)
        return base, _flatten_metadata(tuple(metadata))
    return ann, ()


def prefix_spec(prefix_type: Any) -> Integer | VarInt:
    """Resolve a ``Prefixed``/``Array`` count-prefix type to its codec.

    The prefix type must carry an integer or varint codec; anything else
    (a bare ``int``, a varint used where an integer is expected, ...) is
    a schema error instead of silently defaulting to UInt16. An already
    resolved codec is returned as-is, so compiled frames can be passed
    back through here.
    """
    if isinstance(prefix_type, (Integer, VarInt)):
        return prefix_type
    _base, meta = split_annotated(prefix_type)
    for m in meta:
        if isinstance(m, (Integer, VarInt)):
            return m
    raise SchemaError(
        f"Prefix type {prefix_type!r} needs an integer or varint type "
        "(e.g. UInt16, ULEB128)"
    )


@dataclass
class _Markers:
    """The markers found in one annotation's metadata.

    Role markers (``When``, ``Const``, ...) belong to the field;
    representation and framing markers belong to the wire type.
    ``_collect_markers`` is the single scan both sides use.
    """

    prefixed: Prefixed | None = None
    padded: Padded | None = None
    null_terminated: NullTerminated | None = None
    array: Array | None = None
    enum_field: EnumField | None = None
    when: When | None = None
    length_of: LengthOf | None = None
    count_of: CountOf | None = None
    sized: Sized | None = None
    const: Const | None = None
    byte_order: ByteOrderName | None = None
    byte_order_mark: ByteOrderMark | None = None
    offset: Offset | None = None
    terminated: Terminated | None = None
    greedy: Greedy | None = None
    padding: Padding | None = None
    checksum: Checksum | None = None
    align: Align | None = None
    tagged_union: TaggedUnion | None = None
    context: Context | None = None
    codec: Codec[Any, Any] | None = None
    ref: Ref | None = None
    space: Space | None = None
    args: Args | None = None
    raw: tuple[Any, ...] = ()
    constraints: list[Constraint] = dataclass_field(default_factory=list[Constraint])


def _collect_markers(metadata: tuple[Any, ...]) -> _Markers:
    markers = _Markers(raw=metadata)
    for meta in metadata:
        if isinstance(meta, Prefixed):
            markers.prefixed = meta
        elif isinstance(meta, Padded):
            markers.padded = meta
        elif isinstance(meta, NullTerminated):
            markers.null_terminated = meta
        elif isinstance(meta, Array):
            markers.array = meta
        elif isinstance(meta, EnumField):
            markers.enum_field = meta
        elif isinstance(meta, When):
            markers.when = meta
        elif isinstance(meta, LengthOf):
            markers.length_of = meta
        elif isinstance(meta, CountOf):
            markers.count_of = meta
        elif isinstance(meta, Sized):
            markers.sized = meta
        elif isinstance(meta, Const):
            markers.const = meta
        elif isinstance(meta, ByteOrder):
            markers.byte_order = meta.order
        elif isinstance(meta, ByteOrderMark):
            # Also a constraint: only a value the mark names is valid.
            markers.byte_order_mark = meta
            markers.constraints.append(meta)
        elif isinstance(meta, Offset):
            markers.offset = meta
        elif isinstance(meta, Terminated):
            markers.terminated = meta
        elif isinstance(meta, Greedy):
            markers.greedy = meta
        elif isinstance(meta, Padding):
            markers.padding = meta
        elif isinstance(meta, Checksum):
            markers.checksum = meta
        elif isinstance(meta, Align):
            markers.align = meta
        elif isinstance(meta, TaggedUnion):
            markers.tagged_union = meta
        elif isinstance(meta, Context):
            markers.context = meta
        elif isinstance(meta, Codec):
            markers.codec = meta
        elif isinstance(meta, Ref):
            markers.ref = meta
        elif isinstance(meta, Space):
            markers.space = meta
        elif isinstance(meta, Args):
            markers.args = meta
        elif isinstance(meta, type) and issubclass(meta, Codec):
            raise SchemaError(
                f"Codec {meta.__name__} must be used as an instance: {meta.__name__}()"
            )
        elif isinstance(meta, (Range, MaxLength, MinLength, Pattern, Custom)):
            markers.constraints.append(meta)
    return markers


def _frame_from_markers(markers: _Markers) -> Frame | None:
    """The framing a set of markers declares, or None.

    At most one framing marker may be present (checked by
    :func:`_validate_framing`).
    """
    if markers.prefixed is not None:
        return PrefixedFrame(
            prefix_spec(markers.prefixed.prefix_type),
            markers.prefixed.encoding,
        )
    if markers.sized is not None:
        return FixedFrame(markers.sized.length, markers.sized.encoding, exact=True)
    if markers.padded is not None:
        return FixedFrame(
            markers.padded.length,
            markers.padded.encoding,
            exact=False,
            pad=markers.padded.pad,
            strip=markers.padded.strip,
        )
    if markers.null_terminated is not None:
        encoding = markers.null_terminated.encoding
        return TerminatedFrame(
            b"\0" * markers.null_terminated.unit, markers.null_terminated.unit, encoding
        )
    return None


def _delimiter_frame(markers: _Markers, base: Any, name: str) -> TerminatedFrame | None:
    """The frame a ``Terminated`` marker declares on a bytes/str field."""
    terminated = markers.terminated
    if terminated is None:
        return None
    sentinel = terminated.sentinel
    if terminated.include or callable(sentinel):
        raise SchemaError(
            f"Field '{name}': Terminated on {base.__name__} takes a delimiter "
            "and no include=True; the delimiter is never part of the value"
        )
    encoding = terminated.encoding or "utf-8"
    if base is bytes:
        if terminated.encoding is not None:
            raise SchemaError(
                f"Field '{name}': Terminated encoding only applies to str"
            )
        if not isinstance(sentinel, bytes) or not sentinel:
            raise SchemaError(
                f"Field '{name}': Terminated on bytes needs a non-empty bytes "
                f"delimiter, got {sentinel!r}"
            )
        return TerminatedFrame(sentinel)
    if isinstance(sentinel, str):
        delimiter = sentinel.encode(encoding)
    elif isinstance(sentinel, bytes):
        delimiter = sentinel
    else:
        raise SchemaError(
            f"Field '{name}': Terminated on str needs a str or bytes "
            f"delimiter, got {sentinel!r}"
        )
    unit = len("\0".encode(encoding))
    if unit not in (1, 2, 4):
        raise SchemaError(
            f"Field '{name}': Terminated does not support encoding {encoding!r}"
        )
    if not delimiter or len(delimiter) % unit:
        raise SchemaError(
            f"Field '{name}': Terminated delimiter {delimiter!r} is not a whole "
            f"number of {encoding} code units"
        )
    return TerminatedFrame(delimiter, unit, encoding)


def _validate_framing(markers: _Markers, base: Any, name: str) -> None:
    """Reject contradictory framing markers."""
    mechanisms = [
        label
        for label, marker in (
            ("Sized", markers.sized),
            ("Padded", markers.padded),
            ("Prefixed", markers.prefixed),
            ("NullTerminated", markers.null_terminated),
            ("Terminated", markers.terminated if base in (bytes, str) else None),
            ("Greedy", markers.greedy if base in (bytes, str) else None),
        )
        if marker is not None
    ]
    if len(mechanisms) > 1:
        raise SchemaError(
            f"Field '{name}': conflicting length markers "
            f"{', '.join(mechanisms)}; a field can have only one"
        )
    if markers.null_terminated is not None and base not in (bytes, str):
        raise SchemaError(
            f"Field '{name}': NullTerminated only applies to bytes and str fields"
        )
    is_list = base is list or get_origin(base) is list
    for label, marker in (
        ("Terminated", markers.terminated),
        ("Greedy", markers.greedy),
    ):
        if (
            marker is not None
            and markers.codec is None
            and base not in (bytes, str)
            and not is_list
        ):
            raise SchemaError(
                f"Field '{name}': {label} only applies to list, bytes, and str fields"
            )
    if markers.padded is not None and base not in (bytes, str):
        raise SchemaError(
            f"Field '{name}': Padded only applies to bytes and str fields; "
            "use Sized for a nested model of fixed size"
        )


def _validate_markers(markers: _Markers, name: str) -> None:
    """Reject contradictory or degenerate role-marker combinations."""
    # Role markers: a field has at most one role.
    roles = [
        label
        for label, marker in (
            ("Const", markers.const),
            ("Offset", markers.offset),
            ("Padding", markers.padding),
            ("Checksum", markers.checksum),
            ("LengthOf", markers.length_of),
            ("CountOf", markers.count_of),
            ("Context", markers.context),
        )
        if marker is not None
    ]
    if markers.codec is not None:
        roles.append("Codec")
    if len(roles) > 1:
        raise SchemaError(
            f"Field '{name}': conflicting markers {', '.join(roles)}; "
            "a field can have only one role"
        )
    if markers.context is not None:
        # A context field takes no bytes: no wire representation,
        # no framing, no condition, no byte order.
        wire_markers = [
            label
            for label, marker in (
                ("Prefixed", markers.prefixed),
                ("Padded", markers.padded),
                ("NullTerminated", markers.null_terminated),
                ("Sized", markers.sized),
                ("Array", markers.array),
                ("Terminated", markers.terminated),
                ("Greedy", markers.greedy),
                ("EnumField", markers.enum_field),
                ("TaggedUnion", markers.tagged_union),
                ("Align", markers.align),
                ("When", markers.when),
            )
            if marker is not None
        ]
        if wire_markers:
            raise SchemaError(
                f"Field '{name}': a Context field takes no bytes, so "
                f"it cannot also have {', '.join(wire_markers)}"
            )
        if markers.byte_order is not None:
            raise SchemaError(
                f"Field '{name}': a Context field takes no bytes, so "
                "it cannot have a ByteOrder"
            )
    # A list has one count mechanism: Array, Terminated, or Greedy.
    mechanisms = [
        label
        for label, marker in (
            ("Array", markers.array),
            ("Terminated", markers.terminated),
            ("Greedy", markers.greedy),
        )
        if marker is not None
    ]
    if len(mechanisms) > 1:
        raise SchemaError(
            f"Field '{name}': {', '.join(mechanisms)} conflict; a list has "
            "one count mechanism"
        )
    if markers.padding is not None and markers.padding.length < 0:
        raise SchemaError(
            f"Field '{name}': Padding length must be at least 0, "
            f"got {markers.padding.length}"
        )
    if (
        markers.align is not None
        and isinstance(markers.align.alignment, int)
        and markers.align.alignment < 1
    ):
        raise SchemaError(
            f"Field '{name}': Align alignment must be at least 1, "
            f"got {markers.align.alignment}"
        )
    if markers.prefixed is not None:
        prefix_spec(markers.prefixed.prefix_type)
    if markers.array is not None and markers.array.count_prefix is not None:
        prefix_spec(markers.array.count_prefix)
    if markers.byte_order is not None and markers.byte_order not in ("big", "little"):
        raise SchemaError(
            f"Field '{name}': byte_order must be 'big' or 'little', "
            f"got {markers.byte_order!r}"
        )
    # A ByteOrder marker on a role field (padding, checksum, derived,
    # offset) is rejected, as before: those roles are not int, float,
    # enum, or nested-model fields.
    role_kind = (
        "padding"
        if markers.padding is not None
        else "checksum"
        if markers.checksum is not None
        else "derived"
        if markers.length_of is not None or markers.count_of is not None
        else "offset"
        if markers.offset is not None
        else None
    )
    if role_kind is not None and markers.byte_order is not None:
        raise SchemaError(
            f"Field '{name}': ByteOrder only applies to int, float, "
            f"enum, and nested-model fields, not {role_kind}"
        )


def _role_int_btype(
    metadata: tuple[Any, ...], markers: _Markers, name: str, label: str
) -> IntType:
    """The integer type of a derived/checksum/offset field.

    Only a plain integer codec counts: a varint or bit width is not
    an integer field of a known byte size.
    """
    for meta in metadata:
        if isinstance(meta, Integer):
            return IntType(
                meta.bits,
                meta.signed,
                markers.byte_order or meta.byte_order,
            )
    example = "UInt32" if label == "Checksum" else "UInt16"
    raise SchemaError(
        f"Field '{name}': {label} field needs an integer type (e.g. {example})"
    )


def _codec_storage_type_arg(codec: Codec[Any, Any]) -> Any:
    """The ``StorageT`` of a ``Codec[PyT, StorageT]``, if declared."""
    for klass in type(codec).__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            if get_origin(base) is Codec:
                args = get_args(base)
                if len(args) == 2:
                    return args[1]
    return None


def _check_codec_storage_type(
    codec: Codec[Any, Any], storage_ann: Any, name: str
) -> None:
    """Check a codec's storage annotation against its ``StorageT``.

    Only when both sides resolve to concrete types: a codec that
    leaves ``StorageT`` undeclared (or declares it as ``Any``) is
    not checked.
    """
    expected = _codec_storage_type_arg(codec)
    if expected is None or expected is Any:
        return
    expected_base, _ = split_annotated(expected)
    storage_base, _ = split_annotated(storage_ann)
    expected_origin = get_origin(expected_base) or expected_base
    storage_origin = get_origin(storage_base) or storage_base
    if (
        isinstance(storage_origin, type)
        and isinstance(expected_origin, type)
        and storage_origin is not expected_origin
    ):
        raise SchemaError(
            f"Field '{name}': codec storage {storage_ann!r} does not "
            f"match Codec StorageT {expected!r}"
        )


def _no_count_mechanism(name: str, role: str) -> SchemaError:
    if role == "storage":
        return SchemaError(
            f"Field '{name}': list storage needs Array(...), "
            "Terminated(...), or Greedy() metadata"
        )
    return SchemaError(
        f"Field '{name}': list fields need Array(...), "
        "Terminated(...), or Greedy() metadata, e.g. "
        "Annotated[list[Float32], Array(count_prefix=UInt16)]"
    )


def _list_count(markers: _Markers, name: str, role: str) -> Any:
    """The count mechanism of a list, from its Array/Terminated/Greedy."""
    if markers.terminated is not None:
        return CountTerminated(markers.terminated.sentinel, markers.terminated.include)
    if markers.greedy is not None:
        return CountGreedy()
    array = markers.array
    if array is not None:
        if array.count is not None and array.count_prefix is not None:
            raise SchemaError(
                f"Field '{name}': Array cannot specify both count and "
                "count_prefix; pick one"
            )
        if isinstance(array.count, int):
            return CountFixed(array.count)
        if isinstance(array.count, str):
            return CountRef(array.count)
        if array.count_prefix is not None:
            return CountPrefix(prefix_spec(array.count_prefix))
        if array.count is None:
            # Array() with neither count nor count_prefix.
            raise _no_count_mechanism(name, role)
        if callable(array.count):
            return CountComputed(array.count)
        raise SchemaError(
            f"Field '{name}': Array count must be an int, a field name, "
            f"a callable, or None, got {array.count!r}"
        )
    raise _no_count_mechanism(name, role)


def _finish(
    btype: BinaryType, markers: _Markers, name: str, wrap_constraints: bool
) -> BinaryType:
    """Validate a compiled type's byte order and wrap its constraints."""
    # The markers of a reference to a value describe the value.
    described: BinaryType
    match unwrap(btype):
        case RefType(target=target) if not isinstance(target, ModelType):
            described = target
        case _:
            described = btype
    if markers.byte_order is not None:
        if markers.byte_order not in ("big", "little"):
            raise SchemaError(
                f"Field '{name}': byte_order must be 'big' or 'little', "
                f"got {markers.byte_order!r}"
            )
        if kind_name(described) not in ("int", "float", "enum", "model"):
            raise SchemaError(
                f"Field '{name}': ByteOrder only applies to int, float, "
                f"enum, and nested-model fields, not {kind_name(described)}"
            )
    # A dangling Sized/Array marker -- one that no framing or count
    # mechanism consumes -- is a schema error, not a silent no-op.
    if markers.array is not None and not isinstance(
        unwrap(described), (ListType, CodecType)
    ):
        raise SchemaError(
            f"Field '{name}': Array only applies to list fields, not "
            f"{kind_name(described)} fields"
        )
    if markers.sized is not None and not isinstance(
        unwrap(described), (BytesType, StrType, ModelType, CodecType)
    ):
        raise SchemaError(
            f"Field '{name}': Sized only applies to bytes, str, or "
            f"nested-model fields, not {kind_name(described)} fields"
        )
    if wrap_constraints and markers.constraints:
        return ConstrainedType(btype, tuple(markers.constraints))
    return btype


def compile_binary_type(
    ann: Any,
    name: str,
    *,
    role: str = "field",
    default_frame: Frame | None = None,
    default_repr: tuple[Any, ...] = (),
    wrap_constraints: bool = True,
    extra_metadata: tuple[Any, ...] = (),
    owner: type[BinaryModel] | None = None,
) -> BinaryType:
    """Compile one binary type: a field, an element, or a codec storage.

    The same function, called recursively, for all three positions --
    so a type that compiles in one position compiles in all three,
    and an unsupported combination is a ``SchemaError`` at class
    definition time in all three, never an ``EncodeError``/
    ``DecodeError`` at use time. ``role`` only selects the error
    wording. ``default_frame``/``default_repr`` are a codec field's
    framing and representation, inherited by a storage annotation
    that does not carry its own (e.g. ``storage = bytes`` under a
    ``Prefixed`` field, or ``storage = int`` under a ``UInt8``
    field). ``wrap_constraints`` wraps ``Range``/... markers into a
    ``ConstrainedType``; a field's own constraints live on its
    ``FieldSpec`` instead. ``owner`` is the model being compiled; a
    tuple type takes its byte order, bit order, and limits.
    """
    base, metadata = split_annotated(ann)
    metadata = metadata + extra_metadata
    markers = _collect_markers(metadata)
    _validate_framing(markers, base, name)

    # A field has at most one binary representation; e.g. Integer(8)
    # and Bits(3) together are contradictory, not a precedence rule.
    int_spec: Integer | None = None
    float_spec: Float | None = None
    varint_spec: VarInt | None = None
    bits: Bits | None = None
    representations: list[str] = []
    for meta in metadata:
        if isinstance(meta, Integer):
            representations.append("Integer")
            int_spec = meta
        elif isinstance(meta, Float):
            representations.append("Float")
            float_spec = meta
        elif isinstance(meta, BoolCodec):
            representations.append("BoolCodec")
        elif isinstance(meta, VarInt):
            representations.append("VarInt")
            varint_spec = meta
        elif isinstance(meta, Bits):
            representations.append("Bits")
            if isinstance(meta.width, int) and meta.width < 1:
                raise SchemaError(
                    f"Field '{name}': bit width must be at least 1, got {meta.width}"
                )
            bits = meta
    if len(representations) > 1:
        raise SchemaError(
            f"Field '{name}': conflicting binary representations "
            f"{', '.join(sorted(set(representations)))}; a field has one"
        )

    # Custom codec: the codec's storage satisfies the type requirement.
    # The field's own framing/representation are the storage's
    # defaults when the storage annotation does not carry its own.
    if markers.codec is not None:
        codec = markers.codec
        storage_ann = getattr(codec, "storage", None)
        if storage_ann is None:
            raise SchemaError(f"Field '{name}': codec has no storage type")
        _check_codec_storage_type(codec, storage_ann, name)
        own_frame = _frame_from_markers(markers)
        own_repr = tuple(m for m in metadata if isinstance(m, (Integer, Float, VarInt)))
        storage = _compile_storage(
            storage_ann,
            name,
            owner=owner,
            default_frame=own_frame if own_frame is not None else default_frame,
            default_repr=own_repr if own_repr else default_repr,
        )
        # A codec field's own framing/count markers only mean
        # something when the storage can carry them.
        if markers.array is not None:
            raise SchemaError(
                f"Field '{name}': Array only applies to list fields; a "
                "codec field's storage list needs its own Array metadata"
            )
        if markers.sized is not None and not isinstance(
            unwrap(storage), (BytesType, StrType, ModelType)
        ):
            raise SchemaError(
                f"Field '{name}': Sized only applies to bytes, str, or "
                "nested-model fields, not codec storage of this type"
            )
        return _finish(CodecType(codec, storage), markers, name, wrap_constraints)

    if markers.ref is not None:
        return _finish(_ref_type(base, markers, name), markers, name, wrap_constraints)
    if markers.args is not None and not _is_model_class(base):
        raise SchemaError(
            f"Field '{name}': Args applies to a nested model or a Ref, not {base!r}"
        )
    if markers.space is not None:
        from ..model import BinaryModel

        if not (isinstance(base, type) and issubclass(base, BinaryModel)):
            raise SchemaError(
                f"Field '{name}': Space applies to a nested BinaryModel, not {base!r}"
            )

    # Unions are handled by _compile_one (TaggedUnion/Optional); an
    # element or a storage cannot be a union.
    origin = get_origin(base)
    if origin is TypesUnionType or origin is typing.Union:
        if role == "element":
            raise SchemaError(f"Field '{name}': union list elements are not supported")
        if role == "storage":
            raise SchemaError(f"Field '{name}': unsupported codec storage type {ann!r}")
        raise SchemaError(
            f"Field '{name}': union field needs TaggedUnion metadata, "
            'e.g. Annotated[A | B, TaggedUnion(discriminator="kind", '
            "variants={...})]"
        )

    if origin is tuple:
        return _finish(
            _tuple_type(base, markers, name, owner), markers, name, wrap_constraints
        )

    # List / collections. The element is compiled first, as before,
    # so an invalid element is reported before a missing count.
    if origin is list or base is list:
        args = get_args(base)
        elem_ann = args[0] if args else Any
        elem_base, _ = split_annotated(elem_ann)
        if elem_base is list or get_origin(elem_base) is list:
            raise SchemaError(f"Field '{name}': nested lists are not supported")
        if markers.sized is not None or markers.prefixed is not None:
            return _finish(
                _bounded_list_type(elem_ann, markers, name, owner),
                markers,
                name,
                wrap_constraints,
            )
        element = _compile_element(elem_ann, name, owner)
        count = _list_count(markers, name, role)
        return _finish(ListType(element, count), markers, name, wrap_constraints)

    # Nested model.
    if isinstance(base, type):
        try:
            from ..model import BinaryModel, BitModel

            if issubclass(base, (BinaryModel, BitModel)):
                frame = _frame_from_markers(markers)
                if isinstance(frame, TerminatedFrame):
                    raise SchemaError(
                        f"Field '{name}': NullTerminated only applies to bytes and str fields"
                    )
                return _finish(
                    ModelType(
                        base,
                        frame,
                        markers.byte_order,
                        markers.space,
                        _model_args(base, markers.args, name),
                    ),
                    markers,
                    name,
                    wrap_constraints,
                )
        except (ImportError, TypeError):
            pass
        if issubclass(base, enum.Enum):
            # An enum is a value type; Bits/Integer is the
            # representation. Bits gives a bit field carrying the
            # enum (D1: never silently widen to 8 bits); an
            # Integer gives the underlying integer type;
            # EnumField gives the underlying type plus on_unknown.
            if bits is not None:
                if markers.enum_field is not None:
                    raise SchemaError(
                        f"Field '{name}': Bits and EnumField conflict; "
                        "a field has one representation"
                    )
                return _finish(
                    BitType(
                        bits.width,
                        bits.signed,
                        enum_cls=base,
                        on_unknown=bits.on_unknown,
                    ),
                    markers,
                    name,
                    wrap_constraints,
                )
            if markers.enum_field is not None:
                _ef_base, ef_meta = split_annotated(markers.enum_field.underlying)
                underlying_codec: Integer | None = None
                for m in ef_meta:
                    if isinstance(m, Integer):
                        underlying_codec = m
                if underlying_codec is None:
                    underlying_codec = Integer(bits=8, signed=False)
                on_unknown = markers.enum_field.on_unknown
            elif int_spec is not None:
                underlying_codec = int_spec
                on_unknown = "raise"
            else:
                underlying_codec = Integer(bits=8, signed=False)
                on_unknown = "raise"
            underlying = IntType(
                underlying_codec.bits,
                underlying_codec.signed,
                markers.byte_order or underlying_codec.byte_order,
            )
            return _finish(
                EnumType(base, underlying, on_unknown),
                markers,
                name,
                wrap_constraints,
            )

    # Primitive types.
    if base is int:
        if bits is not None:
            if bits.on_unknown != "raise":
                raise SchemaError(
                    f"Field '{name}': Bits on_unknown only applies to enum bit fields"
                )
            btype: BinaryType = BitType(bits.width, bits.signed)
        elif varint_spec is not None:
            btype = VarIntType(varint_spec.kind, varint_spec.zigzag, varint_spec.bits)
        elif int_spec is not None:
            btype = IntType(
                int_spec.bits,
                int_spec.signed,
                markers.byte_order or int_spec.byte_order,
            )
        else:
            inherited: BinaryType | None = None
            for rep in default_repr:
                if isinstance(rep, Integer):
                    inherited = IntType(
                        rep.bits,
                        rep.signed,
                        markers.byte_order or rep.byte_order,
                    )
                    break
                if isinstance(rep, VarInt):
                    inherited = VarIntType(rep.kind, rep.zigzag, rep.bits)
                    break
            if inherited is None:
                if role == "element":
                    raise SchemaError(
                        f"Field '{name}': bare int in collection needs a "
                        "binary type (e.g. UInt8)"
                    )
                if role == "storage":
                    raise SchemaError(
                        f"Field '{name}': codec storage needs an integer "
                        "type (e.g. UInt64, ULEB128)"
                    )
                raise SchemaError(
                    f"Field '{name}': bare int needs a binary type "
                    "(e.g. UInt8, Int32, ULEB128, or Annotated[int, Bits(3)])"
                )
            btype = inherited
        return _finish(btype, markers, name, wrap_constraints)
    if base is float:
        if float_spec is not None:
            btype = FloatType(
                float_spec.format, markers.byte_order or float_spec.byte_order
            )
        else:
            inherited_float: BinaryType | None = None
            for rep in default_repr:
                if isinstance(rep, Float):
                    inherited_float = FloatType(
                        rep.format, markers.byte_order or rep.byte_order
                    )
                    break
            if inherited_float is None:
                if role == "element":
                    raise SchemaError(
                        f"Field '{name}': bare float in collection needs a "
                        "binary type (e.g. Float32)"
                    )
                if role == "storage":
                    raise SchemaError(
                        f"Field '{name}': codec storage needs a float "
                        "type (e.g. Float32)"
                    )
                raise SchemaError(
                    f"Field '{name}': bare float needs a binary type (e.g. Float32)"
                )
            btype = inherited_float
        return _finish(btype, markers, name, wrap_constraints)
    if base is bool:
        if bits is not None:
            if bits.on_unknown != "raise":
                raise SchemaError(
                    f"Field '{name}': Bits on_unknown only applies to enum bit fields"
                )
            btype = BitType(bits.width, bits.signed, is_bool=True)
        else:
            btype = BoolType()
        return _finish(btype, markers, name, wrap_constraints)
    if base is bytes:
        frame = (
            _frame_from_markers(markers)
            or _delimiter_frame(markers, base, name)
            or default_frame
        )
        if frame is None:
            if role == "element":
                raise SchemaError(
                    f"Field '{name}': bytes list elements need Sized, "
                    "Padded, or Prefixed framing, e.g. "
                    "Annotated[bytes, Sized(4)]"
                )
            if role == "storage":
                raise SchemaError(
                    f"Field '{name}': codec storage for bytes needs Sized, "
                    "Padded, or Prefixed metadata"
                )
        return _finish(BytesType(frame), markers, name, wrap_constraints)
    if base is str:
        frame = (
            _frame_from_markers(markers)
            or _delimiter_frame(markers, base, name)
            or default_frame
        )
        if frame is None and markers.greedy is not None and role == "field":
            return _finish(
                StrType(None, markers.greedy.encoding or "utf-8"),
                markers,
                name,
                wrap_constraints,
            )
        if frame is None:
            if role == "element":
                raise SchemaError(
                    f"Field '{name}': str list elements need Sized, "
                    "Padded, Prefixed, NullTerminated, or Terminated framing"
                )
            if role == "storage":
                raise SchemaError(
                    f"Field '{name}': codec storage for str needs Sized, "
                    "Padded, Prefixed, NullTerminated, or Terminated metadata"
                )
            raise SchemaError(
                f"Field '{name}': str needs Sized, Padded, Prefixed, "
                "NullTerminated, Terminated, or Greedy metadata"
            )
        encoding = frame.encoding or "utf-8"
        if isinstance(frame, FixedFrame) and not frame.exact and frame.pad != b"\x00":
            # A non-NUL pad on a str field strips trailing pad
            # *characters* after decoding, so the pad must decode to
            # exactly one character in the field's encoding.
            try:
                pad_text = frame.pad.decode(encoding)
            except (UnicodeDecodeError, LookupError) as exc:
                raise SchemaError(
                    f"Field '{name}': Padded pad {frame.pad!r} does not "
                    f"decode as {encoding}"
                ) from exc
            if len(pad_text) != 1:
                raise SchemaError(
                    f"Field '{name}': Padded pad {frame.pad!r} must decode "
                    f"to exactly one {encoding} character, got {pad_text!r}"
                )
        return _finish(StrType(frame, encoding), markers, name, wrap_constraints)

    if role == "element":
        raise SchemaError(f"Field '{name}': unsupported list element type {ann!r}")
    if role == "storage":
        raise SchemaError(f"Field '{name}': unsupported codec storage type {ann!r}")
    raise SchemaError(f"Field '{name}': unsupported type {ann!r}")


def _generated_model(
    owner: type[BinaryModel] | None,
    field_name: str,
    class_name: str,
    annotations: dict[str, Any],
) -> type[BinaryModel]:
    """A model of ``annotations`` sharing the owner's orders and limits.

    Tuples and byte-bounded lists compile to one, so they pack exactly
    like the same fields written out and reuse the model machinery.
    """
    from ..model import BinaryModel

    config = config_of(owner) if owner is not None else ModelConfig()
    namespace = {
        "__annotations__": annotations,
        "__module__": owner.__module__ if owner is not None else __name__,
        "__qualname__": (
            f"{owner.__qualname__ if owner else ''}.{field_name}.{class_name}"
        ),
    }
    return types.new_class(
        class_name,
        (BinaryModel,),
        {
            "byte_order": config.byte_order,
            "bit_order": config.bit_order,
            "limits": config.limits,
        },
        lambda ns: ns.update(namespace),
    )


def _ref_type(base: Any, markers: _Markers, name: str) -> RefType:
    """``Annotated[Model | None, Ref(...)]``: an address and its object."""
    from ..model import BinaryModel

    ref = markers.ref
    assert ref is not None
    optional = False
    target = base
    origin = get_origin(base)
    if origin is TypesUnionType or origin is typing.Union:
        args = get_args(base)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1 or len(args) != 2:
            raise SchemaError(
                f"Field '{name}': a Ref points to one model type, or that type | None"
            )
        if ref.null is None and markers.when is None:
            raise SchemaError(
                f"Field '{name}': a Ref that may be None needs the address that "
                "means none, e.g. Ref(UInt32, null=0), or a When guard"
            )
        # None is the null address; behind a When, also the absent field.
        optional, target = ref.null is not None, non_none[0]
    elif ref.null is not None:
        raise SchemaError(
            f"Field '{name}': Ref(null=...) needs the field to be "
            f"{getattr(base, '__name__', base)} | None"
        )
    storage = prefix_spec(ref.storage)
    if not isinstance(storage, Integer) or storage.bits % 8 or storage.bits > 64:
        raise SchemaError(
            f"Field '{name}': a Ref is stored as a whole-byte integer of at most "
            "64 bits, e.g. Ref(UInt32)"
        )
    storage_type = IntType(storage.bits, storage.signed, storage.byte_order)
    if not (isinstance(target, type) and issubclass(target, BinaryModel)):
        # A value: the field's other markers describe the object.
        if markers.args is not None:
            raise SchemaError(f"Field '{name}': Args applies to a Ref to a model")
        own = (Ref, When, Range, MaxLength, MinLength, Pattern, Custom)
        value = compile_binary_type(
            Annotated[(target, *(m for m in markers.raw if not isinstance(m, own)))],
            name,
            wrap_constraints=False,
        )
        if _computed_sizes(value):
            raise SchemaError(
                f"Field '{name}': the size of a referenced value is a field name "
                "or a literal, not a callable"
            )
        return RefType(
            target=value,
            storage=storage_type,
            base=ref.base,
            unit=ref.unit,
            null=ref.null,
            align=ref.align,
            intern=ref.intern,
            optional=optional,
        )
    for label, marker in (
        ("Sized", markers.sized),
        ("Prefixed", markers.prefixed),
        ("Padded", markers.padded),
        ("Space", markers.space),
        ("Array", markers.array),
    ):
        if marker is not None:
            raise SchemaError(
                f"Field '{name}': {label} does not apply to a Ref field; "
                "put it on a field of the target model"
            )
    return RefType(
        target=ModelType(
            target,
            None,
            markers.byte_order,
            args=_model_args(target, markers.args, name),
        ),
        storage=storage_type,
        base=ref.base,
        unit=ref.unit,
        null=ref.null,
        align=ref.align,
        intern=ref.intern,
        optional=optional,
    )


def _computed_sizes(btype: BinaryType) -> bool:
    """True if a size inside ``btype`` is computed by a callable."""
    match unwrap(btype):
        case (
            BytesType(frame=FixedFrame(length=length))
            | StrType(frame=FixedFrame(length=length))
        ):
            return callable(length)
        case BitType(width=width):
            return callable(width)
        case ListType(count=CountComputed()):
            return True
        case ListType(element=element):
            return _computed_sizes(element)
        case CodecType(storage=storage):
            return _computed_sizes(storage)
        case _:
            return False


def _is_model_class(base: Any) -> bool:
    from ..model import BinaryModel

    return isinstance(base, type) and issubclass(base, BinaryModel)


def _model_args(
    cls: type[BinaryModel], args: Args | None, name: str
) -> tuple[tuple[str, Any], ...]:
    """``Args`` for ``cls``'s parameters, in parameter order: one for
    each, and a literal of the parameter's type."""
    params = config_of(cls).params
    given = dict(args.values) if args is not None else {}
    missing = [p for p, _ in params if p not in given]
    if missing:
        raise SchemaError(
            f"Field '{name}': {cls.__name__} takes the parameters "
            f"{', '.join(missing)}; pass them with Args(...)"
        )
    unknown = sorted(set(given) - {p for p, _ in params})
    if unknown:
        raise SchemaError(
            f"Field '{name}': {cls.__name__} has no parameter {', '.join(unknown)}"
        )
    for param, kind in params:
        value = given[param]
        if isinstance(value, str) or callable(value):
            continue
        if type(value) is not kind:
            raise SchemaError(
                f"Field '{name}': the argument {param}={value!r} is not of type "
                f"{kind.__name__}"
            )
    return tuple((p, given[p]) for p, _ in params)


def _tuple_type(
    base: Any, markers: _Markers, name: str, owner: type[BinaryModel] | None
) -> CodecType:
    """``tuple[A, B, ...]``: the items in order, each with its own type."""
    args = get_args(base)
    if not args or Ellipsis in args:
        raise SchemaError(
            f"Field '{name}': a tuple needs one type per item, e.g. "
            "tuple[UInt8, Float32]; a homogeneous sequence is a list with Array"
        )
    model = _generated_model(
        owner, name, "TupleItems", {f"item{i}": arg for i, arg in enumerate(args)}
    )
    return CodecType(
        TupleCodec(model, len(args)),
        ModelType(model, _frame_from_markers(markers), markers.byte_order),
    )


def _bounded_list_type(
    elem_ann: Any, markers: _Markers, name: str, owner: type[BinaryModel] | None
) -> CodecType:
    """A list framed by a byte length (``Sized``/``Prefixed``).

    The elements are read until the frame is used up, so the frame
    must end on an element boundary.
    """
    if markers.array is not None or markers.terminated is not None:
        raise SchemaError(
            f"Field '{name}': a byte-bounded list (Sized/Prefixed) takes no "
            "Array or Terminated; its elements fill the frame"
        )
    model = _generated_model(
        owner, name, "BoundedItems", {"items": Annotated[list[elem_ann], Greedy()]}
    )
    return CodecType(
        BoundedListCodec(model),
        ModelType(model, _frame_from_markers(markers), markers.byte_order),
    )


def _compile_element(
    ann: Any, name: str, owner: type[BinaryModel] | None = None
) -> BinaryType:
    """Compile a list element annotation into a BinaryType.

    A thin wrapper over :func:`compile_binary_type`: an element is a
    field in a different position, compiled by the same function.
    """
    return compile_binary_type(ann, name, role="element", owner=owner)


def _compile_storage(
    ann: Any,
    name: str,
    *,
    default_frame: Frame | None = None,
    default_repr: tuple[Any, ...] = (),
    owner: type[BinaryModel] | None = None,
) -> BinaryType:
    """Compile a codec's ``storage`` annotation into a BinaryType.

    A thin wrapper over :func:`compile_binary_type`. Storage must be
    self-delimiting; a codec whose storage is missing or unsupported
    is a schema error at class definition time, not an encode-time
    surprise. Framing/representation the storage annotation does not
    carry are inherited from the field (``default_frame`` /
    ``default_repr``).
    """
    return compile_binary_type(
        ann,
        name,
        role="storage",
        default_frame=default_frame,
        default_repr=default_repr,
        owner=owner,
    )


def _validate_dataclass_field_values(cls: Any, specs: list[FieldSpec]) -> None:
    """A ``dataclasses.field(...)`` value only marks a derived field.

    On an init field it would disagree with the type checker: the
    synthesized constructor treats ``field(...)`` as a field specifier
    (``field(default=...)`` makes the parameter optional,
    ``field(init=False)`` removes it), while the runtime constructor
    only understands plain default values. Reject it instead of
    silently building a model whose static and runtime constructors
    differ.
    """
    for spec in specs:
        if spec.is_derived:
            continue
        for klass in cls.__mro__:
            if spec.name in klass.__dict__:
                if isinstance(klass.__dict__[spec.name], DataclassField):
                    raise SchemaError(
                        f"Field '{spec.name}': dataclasses.field(...) is only "
                        "for derived fields (Const, LengthOf, CountOf, "
                        "Checksum, Offset, Padding); use a plain default "
                        "value for other fields"
                    )
                break


def _validate_constructor(cls: Any, specs: list[FieldSpec]) -> None:
    """Keep the runtime constructor identical to the static one.

    Type checkers derive the constructor from the class body (PEP 681):
    a derived field must be declared ``= field(init=False)`` to leave
    it, a field without a default may not follow one with a default,
    and a conditional field is ``None`` when absent, so its annotation
    must allow ``None``. An enum field that keeps unknown values
    decodes them as ``int``, so its annotation must allow ``int``.
    """
    seen_default: str | None = None
    for spec in specs:
        t = unwrap(spec.btype)
        keeps_ints = (
            isinstance(t, (EnumType, BitType))
            and t.enum_cls is not None
            and t.on_unknown == "keep"
        )
        if keeps_ints and int not in get_args(split_annotated(spec.annotation)[0]):
            raise SchemaError(
                f"Field '{spec.name}': on_unknown=\"keep\" decodes unknown "
                "values as int, so annotate the field as Enum | int"
            )
        if spec.is_derived:
            declared = next(
                (k.__dict__[spec.name] for k in cls.__mro__ if spec.name in k.__dict__),
                None,
            )
            if not isinstance(declared, DerivedField) and not (
                isinstance(declared, DataclassField) and not declared.init
            ):
                raise SchemaError(
                    f"Field '{spec.name}': a derived field takes no constructor "
                    "argument; declare it with = field(init=False)"
                )
            continue
        if spec.when is not None and not _allows_none(spec.annotation):
            raise SchemaError(
                f"Field '{spec.name}': a When field is None when absent, so "
                "its annotation must allow None, e.g. Annotated[X | None, When(...)]"
            )
        if spec.has_default:
            seen_default = spec.name
        elif seen_default is not None:
            raise SchemaError(
                f"Field '{spec.name}': a field without a default cannot "
                f"follow '{seen_default}', which has one"
            )


def _allows_none(ann: Any) -> bool:
    base, _ = split_annotated(ann)
    origin = get_origin(base)
    return (origin is TypesUnionType or origin is typing.Union) and type(
        None
    ) in get_args(base)


def resolve_offset_target(spec: FieldSpec, specs: Sequence[FieldSpec]) -> str:
    """The field an Offset field points at.

    A string target names it; an int or callable target (a computed
    position) points at the field declared immediately after the
    offset field.
    """
    assert spec.offset is not None
    target = spec.offset.target
    if isinstance(target, str):
        return target
    index = specs.index(spec)
    if index + 1 >= len(specs):
        raise SchemaError(
            f"Field '{spec.name}': a computed Offset needs a field after it to point at"
        )
    return specs[index + 1].name


def _validate_offsets(cls: Any, specs: list[FieldSpec]) -> None:
    """An Offset's target must exist, come after the offset field, and
    be a byte-aligned, unconditional field (offsets are byte positions).
    The offset field itself is unconditional, so its value is always
    available when the target is decoded. A computed (int/callable)
    target points at the next field and is measured from the start
    of the model.
    """
    by_name = {s.name: s for s in specs}
    for i, spec in enumerate(specs):
        if spec.offset is None:
            continue
        if spec.when is not None:
            raise SchemaError(
                f"Field '{spec.name}': Offset field cannot be conditional"
            )
        target_name = resolve_offset_target(spec, specs)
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
        if isinstance(unwrap(target.btype), BitType):
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} is a bit "
                "field; offsets are byte positions"
            )
        if target.when is not None:
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} is "
                "conditional; offsets need an unconditional target"
            )
        if target.is_context:
            raise SchemaError(
                f"Field '{spec.name}': Offset target {target_name!r} is a "
                "context field; offsets need a field on the wire"
            )
        if not isinstance(spec.offset.target, str) and spec.offset.base != "start":
            raise SchemaError(
                f"Field '{spec.name}': a computed Offset is measured "
                "from the start of the model; base must be 'start'"
            )


def _contains_forward_ref(value: Any) -> bool:
    """True if a forward reference is nested anywhere in ``value``.

    A reference may be a ``ForwardRef`` (``typing`` generics) or a
    plain string (builtin generics keep ``list["Node"]`` as a string).
    A string inside a ``Literal`` is a value, not a reference.
    """
    if isinstance(value, (typing.ForwardRef, str)):
        return True
    if typing.get_origin(value) is typing.Literal:
        return False
    return any(_contains_forward_ref(arg) for arg in typing.get_args(value))


def _resolve_nested_forward_refs(
    value: Any, globalns: dict[str, Any], localns: dict[str, Any]
) -> Any:
    """Resolve ``ForwardRef``s nested inside an evaluated annotation.

    ``inspect.get_annotations(..., eval_str=True)`` only evaluates
    top-level strings, so ``list["Node"]`` still holds a ForwardRef.
    Resolving it through ``get_type_hints`` on a function -- which
    has no namespace swap -- finishes the job with the same
    namespaces. A callable embedded in the annotation is already a
    real object (not a string), so it is left untouched.
    """
    if not _contains_forward_ref(value):
        return value

    def holder() -> None: ...

    holder.__annotations__ = {"x": value}
    return typing.get_type_hints(
        holder, globalns=globalns, localns=localns, include_extras=True
    )["x"]


def resolve_type_hints(cls: Any) -> dict[str, Any]:
    """Resolve a model's annotations, one base class at a time.

    ``typing.get_type_hints`` on a class swaps the eval namespaces
    (the class namespace becomes the globals), so a callable embedded
    in an annotation -- a ``When`` predicate, a computed expression --
    is created with the class namespace as its globals and cannot see
    module-level names (an enum member in a predicate, say) when the
    file uses ``from __future__ import annotations``. Resolving each
    base's own annotations with that base's module globals as the
    eval globals gives the callable the module globals it was written
    against. Each base resolves against its own module, so a model
    inheriting from a model in another module keeps working.
    """
    hints: dict[str, Any] = {}
    bases: tuple[type, ...] = cls.__mro__
    for base in reversed(bases):
        if base is object:
            continue
        module = sys.modules.get(getattr(base, "__module__", "") or "")
        globalns: dict[str, Any] = module.__dict__ if module is not None else {}
        localns: dict[str, Any] = dict(vars(base))
        # A recursive model defined in a function body is not reachable
        # from module globals; its own name resolves to itself. Only in
        # its own annotations, and never shadowing a global or builtin.
        own = cls.__name__
        if base is cls and own not in globalns and not hasattr(builtins, own):
            localns.setdefault(own, cls)
        for name, value in inspect.get_annotations(
            base, globals=globalns, locals=localns, eval_str=True
        ).items():
            if value is None:
                value = type(None)
            hints[name] = _resolve_nested_forward_refs(value, globalns, localns)
    return hints


def compile_fields(
    cls: type[BinaryModel], hints: dict[str, Any] | None = None
) -> tuple[FieldSpec, ...]:
    """Compile a model class's annotations and store the field specs.

    ``hints`` may carry pre-resolved annotations (from ``__init_subclass__``
    eager compilation); when omitted they are resolved here. While
    compiling, the class is marked so that ``fixed_size()`` of a model
    that contains itself answers ``None`` instead of recursing.
    """
    if hints is None:
        try:
            hints = resolve_type_hints(cls)
        except Exception as exc:
            raise SchemaError(
                f"Cannot resolve annotations for {cls.__name__}: {exc}"
            ) from exc
    cls.__binal_specs__ = COMPILING
    try:
        specs = tuple(_compile_fields_inner(cls, hints))
    except BaseException:
        cls.__binal_specs__ = None
        raise
    cls.__binal_specs__ = specs
    return specs


def _compile_fields_inner(cls: Any, hints: dict[str, Any]) -> list[FieldSpec]:
    # ``hints`` lists base-class fields first, in declaration order, so
    # an inherited layout keeps its fields ahead of the subclass's.
    specs = [
        _compile_one(cls, name, ann)
        for name, ann in hints.items()
        if not name.startswith("_")
    ]

    specs = _mark_pieces(cls, specs)
    _validate_dataclass_field_values(cls, specs)
    _validate_constructor(cls, specs)
    _validate_dependencies(cls, specs)
    _validate_offsets(cls, specs)
    _validate_bit_storage(cls, specs)
    return specs


def _gathered(spec: FieldSpec) -> ModelType | None:
    """The field's type when it is a gathered space."""
    btype = unwrap(spec.btype)
    if isinstance(btype, ModelType) and btype.space is not None and btype.space.gather:
        return btype
    return None


def _mark_pieces(cls: Any, specs: list[FieldSpec]) -> list[FieldSpec]:
    """The fields a gathered space's pieces are in become derived:
    encoding fills them from the space's model."""
    by_name = {s.name: i for i, s in enumerate(specs)}
    for i, spec in enumerate(specs):
        gathered = _gathered(spec)
        if gathered is None:
            continue
        assert gathered.space is not None
        if spec.when is not None or spec.align is not None or spec.offset is not None:
            raise SchemaError(
                f"Field '{spec.name}': a gathered Space occupies no bytes, so it "
                "takes no When, Align, or Offset"
            )
        if gathered.frame is not None:
            raise SchemaError(
                f"Field '{spec.name}': a gathered Space occupies no bytes, so it "
                "takes no Sized, Prefixed, or Padded"
            )
        for piece in gathered.space.pieces:
            j = by_name.get(piece)
            if j is None or j >= i:
                raise SchemaError(
                    f"Field '{spec.name}': the gather piece '{piece}' must be an "
                    f"earlier field of {cls.__name__}"
                )
            if specs[j].piece_of is not None:
                raise SchemaError(
                    f"Field '{spec.name}': '{piece}' is already a piece of "
                    f"'{specs[j].piece_of}'"
                )
            specs[j] = replace(specs[j], is_derived=True, piece_of=spec.name)
    return specs


def _validate_bit_storage(cls: Any, specs: list[FieldSpec]) -> None:
    """A ``BitModel`` with storage must be exactly its storage width.

    The sum of the fields' bit widths must equal the storage width;
    every field must have a known fixed bit width, be unconditional,
    and carry no ``Align`` (an alignment gap is not bits of the
    model). Trailing padding is never implicit: it must be an
    explicitly named field (e.g. a ``Const(0)`` bit field), so a
    model whose fields sum to fewer bits than its storage is a
    schema error, not a silently zero-padded one.
    """
    storage_bits = config_of(cls).storage_bits
    if storage_bits is None:
        return
    for spec in specs:
        if spec.when is not None:
            raise SchemaError(
                f"Field '{spec.name}': a BitModel with storage cannot have "
                "conditional fields (the storage width is exact)"
            )
        if spec.align is not None:
            raise SchemaError(
                f"Field '{spec.name}': a BitModel with storage cannot use Align"
            )
        if fixed_bits(spec.btype) is None:
            raise SchemaError(
                f"Field '{spec.name}': a BitModel with storage needs every "
                "field to have a fixed bit width"
            )
    # The total is the simulated wire footprint (compute_fixed_bits),
    # not the sum of the fields' logical widths: a nested model with
    # a different bit order, or a list of them, consumes alignment
    # padding inside the storage too.
    from .sizes import compute_fixed_bits

    total = compute_fixed_bits(specs, bit_order=config_of(cls).bit_order)
    if total is None:
        raise SchemaError(
            f"BitModel {cls.__name__}: bit fields have no fixed total width"
        )
    if total != storage_bits:
        raise SchemaError(
            f"BitModel {cls.__name__}: bit fields total {total} bits, "
            f"but storage is {storage_bits} bits; the widths must be equal"
        )


def _spec_fixed_size(btype: BinaryType) -> int | None:
    """Whole-byte fixed size of a field's type, or None if dynamic.

    Mirrors the old per-kind assignments: bit and varint fields have
    no byte fixed size, and a list is byte-sized only when its
    elements are.
    """
    unwrapped = unwrap(btype)
    if isinstance(unwrapped, (BitType, VarIntType)):
        return None
    if isinstance(unwrapped, ListType):
        elem_bits = fixed_bits(unwrapped.element)
        if elem_bits is None or elem_bits % 8 != 0:
            return None
    bits = fixed_bits(btype)
    if bits is None or bits % 8 != 0:
        return None
    return bits // 8


def _make_spec(
    name: str,
    btype: BinaryType,
    ann: Any,
    base: Any,
    metadata: tuple[Any, ...],
    default: Any,
    has_default: bool,
    markers: _Markers,
    is_derived: bool = False,
    is_context: bool = False,
) -> FieldSpec:
    return FieldSpec(
        name=name,
        btype=btype,
        annotation=ann,
        origin=base,
        metadata=metadata,
        default=default,
        has_default=has_default,
        when=markers.when,
        length_of=markers.length_of,
        count_of=markers.count_of,
        const=markers.const,
        offset=markers.offset,
        padding=markers.padding,
        checksum=markers.checksum,
        align=markers.align,
        byte_order_mark=markers.byte_order_mark,
        constraints=tuple(markers.constraints),
        fixed_size=_spec_fixed_size(btype),
        is_derived=is_derived,
        is_context=is_context,
    )


def _apply_const_btype(
    btype: BinaryType, base: Any, const: Const, name: str
) -> BinaryType:
    """Validate a Const marker against the field's type.

    The constant's type must match the field, and an integer constant
    must fit its width. For bytes/str without a length mechanism, the
    length is inferred from the constant.
    """
    value = const.value
    unwrapped = unwrap(btype)
    if base is int:
        if type(value) is not int:
            raise SchemaError(f"Field '{name}': Const value {value!r} is not an int")
        if isinstance(unwrapped, IntType):
            bits = unwrapped.bits
            signed = unwrapped.signed
            lo = -(1 << (bits - 1)) if signed else 0
            hi = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
            if not (lo <= value <= hi):
                raise SchemaError(
                    f"Field '{name}': Const value {value} does not fit "
                    f"in {bits}-bit {'signed' if signed else 'unsigned'} int"
                )
        elif (
            isinstance(unwrapped, VarIntType)
            and unwrapped.kind == "uleb128"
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
        if isinstance(unwrapped, BytesType) and unwrapped.frame is None:
            # A constant is exact data: its trailing bytes are part of
            # the value, so it infers Sized, not Padded (D2: a
            # Const(b"\x01\x00") used to fail its own decode because
            # the old Fixed inference stripped the trailing NUL
            # before the constant comparison).
            return BytesType(FixedFrame(len(value), exact=True))
    elif base is str:
        if type(value) is not str:
            raise SchemaError(f"Field '{name}': Const value {value!r} is not a str")
        if isinstance(unwrapped, StrType) and unwrapped.frame is None:
            return StrType(
                FixedFrame(len(value.encode("utf-8")), exact=True),
                unwrapped.encoding,
            )
    elif isinstance(base, type) and issubclass(base, enum.Enum):
        if isinstance(unwrapped, EnumType) and not isinstance(value, base):
            raise SchemaError(
                f"Field '{name}': Const value {value!r} is not a {base.__name__}"
            )
    else:
        raise SchemaError(f"Field '{name}': Const is not supported for type {base!r}")
    return btype


def _compile_context_field(
    name: str,
    ann: Any,
    base: Any,
    metadata: tuple[Any, ...],
    default: Any,
    has_default: bool,
    markers: _Markers,
) -> FieldSpec:
    """Compile a ``Context()``-marked field.

    It has no wire representation, so no representation or framing
    marker may be attached. Like any field it is required unless it
    has a class-level default.
    """
    for meta in metadata:
        if isinstance(meta, (Integer, Float, VarInt, BoolCodec, Bits)):
            raise SchemaError(
                f"Field '{name}': a Context field takes no bytes, so "
                f"it cannot have {meta!r}"
            )
    origin = get_origin(base)
    allows_none = (origin is TypesUnionType or origin is typing.Union) and type(
        None
    ) in get_args(base)
    return _make_spec(
        name,
        ContextType(py_type=base, allows_none=allows_none),
        ann,
        base,
        metadata,
        default,
        has_default,
        markers,
        is_context=True,
    )


def _compile_one(
    cls: Any, name: str, ann: Any, extra_metadata: tuple[Any, ...] = ()
) -> FieldSpec:
    base, metadata = split_annotated(ann)
    metadata = metadata + extra_metadata
    markers = _collect_markers(metadata)

    # Class-level default. A ``dataclasses.field(...)`` value is a
    # static-typing aid, not a default: derived fields are declared
    # ``= field(init=False)`` so the synthesized constructor excludes
    # them, and the marker in the annotation still carries the schema.
    default: Any = MISSING
    has_default = False
    if name in getattr(cls, "__dict__", {}):
        class_default = cls.__dict__[name]
        if not isinstance(class_default, DataclassField):
            default = class_default
            has_default = True

    _validate_markers(markers, name)
    _validate_framing(markers, base, name)

    # A dangling Sized/Array marker on a derived role field (padding,
    # checksum, length/count, offset) is a schema error: those fields
    # have no wire value for a size or count mechanism to govern.
    if (
        markers.padding is not None
        or markers.checksum is not None
        or markers.length_of is not None
        or markers.count_of is not None
        or markers.offset is not None
    ) and (markers.sized is not None or markers.array is not None):
        raise SchemaError(
            f"Field '{name}': Sized/Array only apply to bytes, str, "
            "nested-model, and list fields, not derived fields"
        )

    # Derived role fields: their wire type is the integer they are
    # written as (padding is zero bytes of its length). They take no
    # constructor argument.
    if markers.padding is not None:
        return _make_spec(
            name,
            BytesType(FixedFrame(markers.padding.length)),
            ann,
            base,
            metadata,
            default,
            has_default,
            markers,
            is_derived=True,
        )
    if markers.checksum is not None:
        return _make_spec(
            name,
            _role_int_btype(metadata, markers, name, "Checksum"),
            ann,
            base,
            metadata,
            default,
            has_default,
            markers,
            is_derived=True,
        )
    if markers.length_of is not None or markers.count_of is not None:
        return _make_spec(
            name,
            _role_int_btype(metadata, markers, name, "LengthOf/CountOf"),
            ann,
            base,
            metadata,
            default,
            has_default,
            markers,
            is_derived=True,
        )
    if markers.offset is not None:
        if markers.offset.base not in ("start", "self"):
            raise SchemaError(
                f"Field '{name}': Offset base must be 'start' or 'self', "
                f"got {markers.offset.base!r}"
            )
        return _make_spec(
            name,
            _role_int_btype(metadata, markers, name, "Offset"),
            ann,
            base,
            metadata,
            default,
            has_default,
            markers,
            is_derived=True,
        )

    # Context fields: declared with the Context() marker, they take a
    # constructor argument, occupy zero bytes on the wire, and are not
    # derived. Their value comes from the caller-supplied context
    # (or a default), never from the wire.
    if markers.context is not None:
        return _compile_context_field(
            name, ann, base, metadata, default, has_default, markers
        )

    # A codec wins over union handling, as before: the codec branch
    # ran before the union branches.
    origin = get_origin(base)
    if (
        markers.tagged_union is not None
        and origin is not TypesUnionType
        and origin is not typing.Union
    ):
        raise SchemaError(f"Field '{name}': TaggedUnion requires a union-typed field")
    if markers.codec is not None:
        btype = compile_binary_type(
            ann, name, role="field", wrap_constraints=False, owner=cls
        )
        return _make_spec(
            name, btype, ann, base, metadata, default, has_default, markers
        )

    # Union / Optional. A nullable Ref is neither: its None is an address.
    if (origin is TypesUnionType or origin is typing.Union) and markers.ref is None:
        if markers.const is not None:
            raise SchemaError(
                f"Field '{name}': Const is not supported for type {base!r}"
            )
        args = get_args(base)
        non_none = tuple(a for a in args if a is not type(None))
        keep_enum = _keep_enum_member(non_none, markers, name)
        if keep_enum is not None:
            inner = _compile_one(cls, name, keep_enum, extra_metadata=metadata)
            if type(None) in args and markers.when is None:
                raise SchemaError(f"Field '{name}': Optional field needs a When guard")
            return replace(
                inner, annotation=ann, default=default, has_default=has_default
            )
        if len(non_none) == 1 and len(args) == 2:
            # Optional[X] -- an absent value has no wire representation,
            # so it is only meaningful behind a When guard. Without one,
            # encode would silently write nothing and decode would fail.
            if markers.when is None:
                raise SchemaError(
                    f"Field '{name}': Optional field needs a When guard, "
                    'e.g. Annotated[X | None, When("flag", equals=True)]'
                )
            if markers.tagged_union is not None:
                raise SchemaError(
                    f"Field '{name}': TaggedUnion requires a union-typed "
                    "field, not Optional"
                )
            # Framing markers on the outer annotation (Sized, Prefixed,
            # Padded, Array, ...) govern the inner type's wire
            # representation, so they are re-attached when the inner
            # type is compiled; without this they were silently dropped
            # and the field read greedily (a Sized payload became an
            # unbounded read). When and constraints stay with the outer
            # spec (merged below).
            framing = tuple(
                meta
                for meta in metadata
                if isinstance(
                    meta,
                    (
                        Prefixed,
                        Padded,
                        NullTerminated,
                        Sized,
                        Array,
                        Terminated,
                        Greedy,
                        EnumField,
                        Align,
                        ByteOrder,
                        Args,
                    ),
                )
            )
            inner = _compile_one(cls, name, non_none[0], extra_metadata=framing)
            return replace(
                inner,
                annotation=ann,
                metadata=metadata,
                when=markers.when or inner.when,
                constraints=tuple(markers.constraints) + inner.constraints,
                default=default,
                has_default=has_default,
            )
        if markers.sized is not None or markers.array is not None:
            raise SchemaError(
                f"Field '{name}': Sized/Array only apply to bytes, str, "
                "nested-model, and list fields, not union fields"
            )
        if markers.tagged_union is not None:
            _check_union_variants(args, markers.tagged_union, name)
        for member in non_none:
            if _is_model_class(member) and config_of(member).params:
                raise SchemaError(
                    f"Field '{name}': union member {member.__name__} takes "
                    "parameters; a union cannot pass them"
                )
        return _make_spec(
            name,
            UnionType(args, markers.tagged_union),
            ann,
            base,
            metadata,
            default,
            has_default,
            markers,
        )

    # A bytes/str Const with no length mechanism takes its length from
    # the constant itself, as before: the frame must exist before the
    # wire type compiles, since a bare str/bytes has no frame. The
    # inferred frame is Sized (see _apply_const_btype).
    default_frame: Frame | None = None
    if markers.const is not None and _frame_from_markers(markers) is None:
        const_value = markers.const.value
        if isinstance(const_value, (bytes, bytearray)):
            default_frame = FixedFrame(len(const_value), exact=True)
        elif type(const_value) is str:
            default_frame = FixedFrame(
                len(const_value.encode("utf-8")), encoding="utf-8", exact=True
            )
    btype = compile_binary_type(
        ann,
        name,
        role="field",
        default_frame=default_frame,
        wrap_constraints=False,
        extra_metadata=extra_metadata,
        owner=cls,
    )
    is_derived = False
    if markers.const is not None:
        btype = _apply_const_btype(btype, base, markers.const, name)
        is_derived = True
    return _make_spec(
        name,
        btype,
        ann,
        base,
        metadata,
        default,
        has_default,
        markers,
        is_derived=is_derived,
    )


def _keep_enum_member(
    members: tuple[Any, ...], markers: _Markers, name: str
) -> type[enum.Enum] | None:
    """The enum of an ``E | int`` field that keeps unknown values, if any."""
    if len(members) != 2 or int not in members:
        return None
    (other,) = (m for m in members if m is not int)
    if not (isinstance(other, type) and issubclass(other, enum.Enum)):
        return None
    on_unknown = (
        markers.enum_field.on_unknown
        if markers.enum_field is not None
        else next((m.on_unknown for m in _bits_markers(markers)), "raise")
    )
    if on_unknown != "keep":
        raise SchemaError(
            f"Field '{name}': a {other.__name__} | int field must decode unknown "
            'values as int: use on_unknown="keep"'
        )
    return other


def _bits_markers(markers: _Markers) -> list[Bits]:
    return [m for m in markers.raw if isinstance(m, Bits)]


def _check_union_variants(
    members: tuple[Any, ...], tagged_union: TaggedUnion, name: str
) -> None:
    """Every union member is exactly one variant, and nothing else is."""
    variants = list(tagged_union.variants.values())
    missing = [m for m in members if m not in variants]
    extra = [v for v in variants if v not in members]
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append("no variant for " + ", ".join(map(repr, missing)))
        if extra:
            details.append("variants not in the union: " + ", ".join(map(repr, extra)))
        raise SchemaError(f"Field '{name}': TaggedUnion {'; '.join(details)}")
    if len(set(variants)) != len(variants):
        raise SchemaError(f"Field '{name}': TaggedUnion maps a model to two tags")


def _same_when(a: When | None, b: When | None) -> bool:
    """True if two When conditions are the same condition.

    Field-reference conditions match by (field, equals); predicate
    conditions match only by identity (the same callable object).
    """
    if a is None or b is None:
        return False
    if a.predicate is not None or b.predicate is not None:
        return a.predicate is not None and a.predicate is b.predicate
    return a.field == b.field and a.equals == b.equals


def _checked_depends_on(expr: Any, spec_name: str) -> list[str]:
    """The ``depends_on`` names a callable declares, validated.

    Each name must be a string; a malformed hint is a schema error
    at class definition, not a runtime surprise.
    """
    try:
        names: list[object] = list(depends_on(expr))
    except TypeError as exc:
        raise SchemaError(
            f"Field '{spec_name}': depends_on must be a field name or "
            f"a tuple of field names, got {getattr(expr, 'depends_on', None)!r}"
        ) from exc
    checked: list[str] = []
    for name in names:
        if not isinstance(name, str):
            raise SchemaError(
                f"Field '{spec_name}': depends_on names must be field "
                f"names, got {name!r}"
            )
        checked.append(name)
    return checked


def _check_byte_order_mark(spec: FieldSpec) -> None:
    """A mark is an unconditional int, enum, bytes, or str field whose
    keys are values of that field."""
    mark = spec.byte_order_mark
    assert mark is not None
    name = spec.name
    if spec.when is not None or spec.is_context:
        raise SchemaError(
            f"Field '{name}': a ByteOrderMark field must always be read "
            "from the input, not conditional or context"
        )
    btype = unwrap(spec.btype)
    expected: type[Any]
    match btype:
        case EnumType(enum_cls=enum_cls):
            expected = enum_cls
        case IntType():
            expected = int
        case BytesType():
            expected = bytes
        case StrType():
            expected = str
        case _:
            raise SchemaError(
                f"Field '{name}': ByteOrderMark applies to int, enum, bytes, "
                "or str fields"
            )
    for key in mark.orders:
        if type(key) is not expected:
            raise SchemaError(
                f"Field '{name}': ByteOrderMark key {key!r} is not a value of the field"
            )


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
        if spec.when is not None and isinstance(spec.when.field, str):
            ordered_refs.append((spec.name, spec.when.field))
        if spec.when is not None and spec.when.predicate is not None:
            for ref in _checked_depends_on(spec.when.predicate, spec.name):
                ordered_refs.append((spec.name, ref))
        for ref in referenced_fields(spec.btype):
            ordered_refs.append((spec.name, ref))
        for ref in callable_dependencies(spec.btype):
            ordered_refs.append((spec.name, ref))
        if spec.align is not None:
            alignment = spec.align.alignment
            if isinstance(alignment, str):
                ordered_refs.append((spec.name, alignment))
            elif callable(alignment):
                for ref in _checked_depends_on(alignment, spec.name):
                    ordered_refs.append((spec.name, ref))
        if spec.offset is not None and callable(spec.offset.target):
            for ref in _checked_depends_on(spec.offset.target, spec.name):
                ordered_refs.append((spec.name, ref))
        if spec.length_of is not None:
            unordered_refs.append((spec.name, spec.length_of.field))
        if spec.count_of is not None:
            unordered_refs.append((spec.name, spec.count_of.field))
        if spec.checksum is not None:
            # A checksum is verified when it is read, so the fields it
            # covers must already have been read: they must be earlier.
            for ref in spec.checksum.fields:
                ordered_refs.append((spec.name, ref))

    params = {p for p, _ in config_of(cls).params}
    clash = sorted(params & set(specs_by_name))
    if clash:
        raise SchemaError(
            f"{cls.__name__}: {', '.join(clash)} is both a parameter and a field"
        )
    # A parameter is known before any field is read.
    ordered_refs = [(a, b) for a, b in ordered_refs if b not in params]
    unordered_refs = [(a, b) for a, b in unordered_refs if b not in params]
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
    # pattern, not a cycle -- so they are not derivation edges. The
    # graph covers every *value* derivation: LengthOf/CountOf targets,
    # Offset targets (an offset's value is its target's position, or
    # the fields its computed position reads), and Checksum coverage
    # (a checksum's value is computed from the fields it covers).
    graph: dict[str, list[str]] = {name: [] for name in specs_by_name}
    for spec in specs:
        if spec.length_of is not None:
            graph[spec.name].append(spec.length_of.field)
        if spec.count_of is not None:
            graph[spec.name].append(spec.count_of.field)
        if spec.offset is not None:
            target = spec.offset.target
            if isinstance(target, str):
                # A missing target is _validate_offsets' error (it
                # runs after this function); only graph edges that
                # exist, so the DFS never KeyErrors on a bad name.
                if target in specs_by_name:
                    graph[spec.name].append(target)
            elif callable(target):
                graph[spec.name].extend(_checked_depends_on(target, spec.name))
        if spec.checksum is not None:
            graph[spec.name].extend(spec.checksum.fields)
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

    for spec in specs:
        if spec.byte_order_mark is not None:
            _check_byte_order_mark(spec)

    # A TaggedUnion marker only makes sense on a union-typed field, and
    # its variants must be models.
    for spec in specs:
        btype = unwrap(spec.btype)
        if not isinstance(btype, UnionType):
            continue
        from ..model import BinaryModel, BitModel  # local import

        variants = btype.tagged_union.variants.values() if btype.tagged_union else ()
        for variant in variants:
            if not issubclass(variant, (BinaryModel, BitModel)):
                raise SchemaError(
                    f"Field '{spec.name}': TaggedUnion variant "
                    f"{variant!r} is not a BinaryModel"
                )
        for arg in btype.members:
            if arg is type(None):
                continue
            arg_base, _ = split_annotated(arg)
            if not (
                isinstance(arg_base, type)
                and issubclass(arg_base, (BinaryModel, BitModel))
            ):
                raise SchemaError(
                    f"Field '{spec.name}': union member {arg!r} is not a BinaryModel"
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
            target_spec = specs_by_name[ref]
            if target_spec.checksum is not None:
                raise SchemaError(
                    f"Field '{spec.name}': Checksum cannot cover another "
                    f"checksum field '{ref}'"
                )
            if target_spec.is_context:
                raise SchemaError(
                    f"Field '{spec.name}': Checksum cannot cover context "
                    f"field '{ref}' (it takes no bytes)"
                )
            if target_spec.when is not None:
                same_condition = _same_when(spec.when, target_spec.when)
                if not same_condition:
                    raise SchemaError(
                        f"Field '{spec.name}': Checksum cannot cover "
                        f"conditional field '{ref}' unless the checksum "
                        "has the same When condition"
                    )

    # A field whose size comes from a conditional length/count field
    # has no size when that field is absent, so it must share the
    # field's condition (both present or both absent).
    for spec in specs:
        for ref in size_references(spec.btype) - params:
            target_spec = specs_by_name[ref]
            if target_spec.when is not None and not _same_when(
                spec.when, target_spec.when
            ):
                raise SchemaError(
                    f"Field '{spec.name}': size depends on conditional "
                    f"field '{ref}', so it needs the same When condition"
                )

    # A greedy bytes field (no length mechanism) reads to the end of the
    # input, so it must be the last field or every field after it would
    # starve.
    for i, spec in enumerate(specs):
        unwrapped = unwrap(spec.btype)
        if (
            isinstance(unwrapped, BytesType)
            and unwrapped.frame is None
            and i != len(specs) - 1
        ):
            raise SchemaError(
                f"Field '{spec.name}': a bytes field without Sized, "
                "Padded, or Prefixed reads to the end of the input and "
                "must be the last field"
            )
        if (
            isinstance(unwrapped, ListType)
            and isinstance(unwrapped.count, CountGreedy)
            and i != len(specs) - 1
        ):
            raise SchemaError(
                f"Field '{spec.name}': a Greedy list reads to the end of "
                "the input and must be the last field"
            )


__all__ = [
    "compile_binary_type",
    "compile_fields",
    "prefix_spec",
    "resolve_offset_target",
]
