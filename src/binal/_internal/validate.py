"""One validation function for construction, encoding, and decoding.

Every path that produces or consumes a model runs the same checks,
in the same order, through :func:`validate_model`:

1. **Per field, in declaration order:**
   a. *Type* -- the value has the field's Python type and fits its
      numeric range (``_check_type``). A codec field is checked
      against the codec's Python domain (``isinstance`` against
      ``PyT`` when ``PyT`` is a concrete type) and, when the codec
      can encode the value, the storage value is checked against
      the storage type as well.
   b. *Field constraints* -- the ``Range``/``MaxLength``/``Pattern``/
      ``Custom`` markers on the field itself.
   c. *Element and storage constraints* -- constraints on list
      elements (in index order) and on codec storages, recursively.
   d. *Nested models, depth-first* -- a nested model (or a model
      inside a list element, a union variant, or a codec storage)
      is validated when its field is reached, before the next
      field of the enclosing model.
2. **Derived-field consistency** -- a stored ``LengthOf``/``CountOf``
   value must equal the value computed from the current target, and
   a stored ``Const`` value must equal its constant. ``Checksum``
   and ``Offset`` fields are *not* equality-checked here: their
   stored values are placeholders (0) until encoding computes them,
   and the decoder verifies checksums itself (see below).
3. **Model-level ``__binal_validate__``, last** -- so the hook can
   assume every field is valid.

On decode, checksum verification happens in the decoder *before*
``validate_model`` is called, so a corrupt wire raises
``DecodeError`` before any semantic error. Derived lengths/counts
are likewise verified by the decoder first; step 2 re-checks them
as defence in depth.

On encode, derived ``LengthOf``/``CountOf`` values are *not*
silently recomputed past a mismatch: if the stored derived value
disagrees with the value computed from the current fields (e.g.
the target list was mutated after construction), encoding raises
``ValidationError`` instead of writing a length the instance does
not claim. The encoder still computes checksums and offsets
during encoding, since those have no meaningful stored value.

A field whose ``When`` condition is false is absent on the wire;
its stored value is not validated on any path. A failed validation
is fail-fast: the first error wins, with the full dotted path
(``Outer.inner.x``, ``LE.xs[0]``) and the byte offset where it is
known (the writer/reader position of the failing field on encode
and decode; ``None`` on construction, where there is no wire
position, and ``None`` past a dynamic field whose size is unknown).

Codec participation has one deliberate limit: the storage value is
only validated when ``codec.encode`` succeeds. If encoding the
value raises (a codec that rejects it), storage validation is
skipped here and left to the encode/decode dispatch, which wraps
the codec failure as ``EncodeError``/``DecodeError``. That keeps
construction of a model with a raising codec succeeding (the
codec failure is an encode-time error, not a construction-time
one) while still closing the old early-return that skipped codec
fields entirely.

Three historical leniencies are preserved, because the encoder
owns those errors (and existing tests pin them):

- A ``None`` value is not validated on any path: construction
  stores it, and encoding rejects it with ``EncodeError``
  (``Field ... is None``); decoding never produces ``None`` for a
  present field.
- Union membership is not checked here: a foreign body or a body
  of the wrong variant is rejected by the encoder with
  ``EncodeError``. The validator only recurses into the value as
  a model when it is one.
- At construction, derived fields are not type-checked: their
  values are computed by ``__init__`` itself and may transiently
  exceed their width (a ``LengthOf`` of 300 in a ``UInt8`` field
  constructs fine and fails at encode). Derived *consistency*
  (stored vs computed) is still checked on all three paths.

Validation is iterative, not recursive over models: an explicit
stack of frames walks nested models depth-first, so validating a
model nested hundreds deep cannot exhaust the Python stack.

One performance note: at construction, a nested model that was
already validated (it carries a ``_binal_validated`` marker, set
when a frame completes without error) is not walked again -- it
was checked by its own construction, and re-walking it from every
ancestor would make constructing a deeply nested model quadratic.
The marker is only trusted at construction: ``encode()`` and
decoding always walk the full tree, so a nested model mutated
after construction is still caught at encode time. The marker is
therefore a construction-time optimisation, not a proof of
validity; nothing else reads it.
"""

from __future__ import annotations

import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

from ..codecs import Codec, encode_with_context
from ..context import check_context_value
from ..errors import ValidationError
from ..types import IntegerCodec
from .btype import (
    BinaryType,
    BitType,
    BoolType,
    BytesType,
    CodecType,
    ConstrainedType,
    ContextType,
    CountPrefix,
    EnumType,
    FloatType,
    IntType,
    ListType,
    ModelType,
    StrType,
    UnionType,
    VarIntType,
    fixed_bits,
    unwrap,
)
from .expr import EvalScope, Phase
from .ranges import (
    check_bit_range,
    check_float_range,
    check_int_range,
    check_varint_range,
    int_range,
)
from .sizes import derived_length

if TYPE_CHECKING:
    from .spec import FieldSpec

__all__ = ["validate_model", "validate_value"]


# -- Codec helpers -----------------------------------------------------------


def _codec_python_type(codec: Codec[Any, Any] | type[Codec[Any, Any]]) -> Any:
    """The ``PyT`` of a ``Codec[PyT, StorageT]``, if declared."""
    cls = codec if isinstance(codec, type) else type(codec)
    for klass in cls.__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            if get_origin(base) is Codec:
                args = get_args(base)
                if len(args) == 2:
                    return args[0]
    return None


def _concrete_types(pyt: Any) -> tuple[type[Any], ...] | None:
    """The concrete types a codec's ``PyT`` accepts, or None.

    Returns None when ``PyT`` is ``Any``, a type variable, or
    otherwise not checkable with ``isinstance``.
    """
    if pyt is None or pyt is Any:
        return None
    if isinstance(pyt, TypeVar):
        return None
    origin = get_origin(pyt)
    if origin is Annotated:
        args = get_args(pyt)
        return _concrete_types(args[0]) if args else None
    if origin is Union or origin is types.UnionType:
        members: list[type[Any]] = []
        for arg in get_args(pyt):
            sub = _concrete_types(arg)
            if sub is None:
                return None
            members.extend(sub)
        return tuple(members)
    if isinstance(pyt, type):
        return (pyt,)
    return None


def _try_codec_encode(
    codec: Codec[Any, Any] | type[Codec[Any, Any]],
    value: Any,
    context: Mapping[str, Any] | None = None,
) -> tuple[Any, bool]:
    """Encode a value with a codec, or report that it cannot encode.

    A codec that raises is not a validation failure here: the
    encode/decode dispatch owns that error (see the module
    docstring). The second element says whether the first is a
    storage value.
    """
    codec_obj = codec if not isinstance(codec, type) else codec()
    try:
        return encode_with_context(codec_obj, value, context), True
    except Exception:  # noqa: BLE001 - a codec may raise anything
        return None, False


def _btype_has_constraints(btype: BinaryType) -> bool:
    """True if a type (or anything inside it) carries constraints."""
    if isinstance(btype, ConstrainedType):
        return bool(btype.constraints) or _btype_has_constraints(btype.inner)
    match unwrap(btype):
        case ListType(element=element):
            return _btype_has_constraints(element)
        case CodecType(storage=storage):
            return _btype_has_constraints(storage)
        case _:
            return False


def _btype_has_model(btype: BinaryType) -> bool:
    """True if a type (or anything inside it) holds a nested model."""
    if isinstance(btype, ConstrainedType):
        return _btype_has_model(btype.inner)
    match unwrap(btype):
        case ModelType():
            return True
        case UnionType():
            return True
        case ListType(element=element):
            return _btype_has_model(element)
        case CodecType(storage=storage):
            return _btype_has_model(storage)
        case _:
            return False


# -- Type checks ---------------------------------------------------------------


def _check_type(
    btype: BinaryType,
    value: Any,
    path: str,
    offset: int | None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Strictly validate one value against its binary type.

    No implicit conversions: an int field takes an ``int`` (not a
    bool, float, or str), a bool field takes a ``bool``, and so on.
    Numeric ranges are checked for every numeric kind, including
    bit fields and varints. Nested models are only
    ``isinstance``-checked here; their own validation happens in
    :func:`validate_model` (step 1d).
    """
    try:
        _check_type_inner(btype, value, path, offset, context)
    except ValidationError as exc:
        if exc.offset is None:
            exc.offset = offset
        raise


def _check_type_inner(
    btype: BinaryType,
    value: Any,
    path: str,
    offset: int | None,
    context: Mapping[str, Any] | None = None,
) -> None:
    if isinstance(btype, ConstrainedType):
        _check_type(btype.inner, value, path, offset, context)
        return
    if isinstance(btype, ContextType):
        # A context field has no wire type; its value is checked
        # against its declared Python type by the field loop (see
        # _check_context_value in validate_model).
        return
    match btype:
        case IntType() as t:
            if type(value) is not int:
                raise ValidationError(
                    "",
                    path=path,
                    expected="an integer",
                    received=value,
                    offset=offset,
                )
            check_int_range(t, value, path)
        case VarIntType() as t:
            if type(value) is not int:
                raise ValidationError(
                    "",
                    path=path,
                    expected="an integer",
                    received=value,
                    offset=offset,
                )
            check_varint_range(t, value, path)
        case FloatType() as t:
            if type(value) is bool or not isinstance(value, (int, float)):
                raise ValidationError(
                    "",
                    path=path,
                    expected="a float",
                    received=value,
                    offset=offset,
                )
            check_float_range(t, value, path)
        case BoolType():
            if type(value) is not bool:
                raise ValidationError(
                    "",
                    path=path,
                    expected="a bool",
                    received=value,
                    offset=offset,
                )
        case BitType() as t:
            if t.is_bool:
                if type(value) is not bool:
                    raise ValidationError(
                        "",
                        path=path,
                        expected="a bool",
                        received=value,
                        offset=offset,
                    )
            elif t.enum_cls is not None:
                if isinstance(value, t.enum_cls):
                    return
                if type(value) is int:
                    if type(t.width) is int:
                        check_bit_range(t, value, path)
                    return
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"a {t.enum_cls.__name__} member or integer",
                    received=value,
                    offset=offset,
                )
            else:
                if type(value) is not int:
                    raise ValidationError(
                        "",
                        path=path,
                        expected="an integer",
                        received=value,
                        offset=offset,
                    )
                # A computed width is evaluated at encode/decode
                # time; the range check happens there, against the
                # resolved width.
                if type(t.width) is int:
                    check_bit_range(t, value, path)
        case BytesType():
            if not isinstance(value, (bytes, bytearray)):
                raise ValidationError(
                    "",
                    path=path,
                    expected="bytes",
                    received=value,
                    offset=offset,
                )
        case StrType():
            if type(value) is not str:
                raise ValidationError(
                    "",
                    path=path,
                    expected="a str",
                    received=value,
                    offset=offset,
                )
        case ListType(element=element) as t:
            if not isinstance(value, (list, tuple)):
                raise ValidationError(
                    "",
                    path=path,
                    expected="a list",
                    received=value,
                    offset=offset,
                )
            sequence: list[Any] = cast(list[Any], value)
            element_offsets = _element_offsets(t, offset, len(sequence))
            for i, item in enumerate(sequence):
                item_offset = (
                    element_offsets[i] if element_offsets is not None else None
                )
                _check_type(element, item, f"{path}[{i}]", item_offset, context)
        case ModelType(cls=cls):
            if not isinstance(value, cls):
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"a {cls.__name__}",
                    received=value,
                    offset=offset,
                )
        case EnumType() as t:
            if isinstance(value, t.enum_cls):
                return
            if type(value) is int:
                lo, hi = int_range(t.underlying)
                if not (lo <= value <= hi):
                    raise ValidationError(
                        "",
                        path=path,
                        expected=f"integer between {lo} and {hi}",
                        received=value,
                        offset=offset,
                    )
                return
            raise ValidationError(
                "",
                path=path,
                expected=f"a {t.enum_cls.__name__} member or integer",
                received=value,
                offset=offset,
            )
        case CodecType(codec=codec, storage=storage):
            # The Python value against the codec's Python domain.
            python_types = _concrete_types(_codec_python_type(codec))
            if python_types is not None and not isinstance(value, python_types):
                names = ", ".join(t.__name__ for t in python_types)
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"a {names}",
                    received=value,
                    offset=offset,
                )
            # The storage value against the storage type's constraints.
            storage_value, ok = _try_codec_encode(codec, value, context)
            if ok:
                _check_type(storage, storage_value, path, offset, context)
                _check_constraints_on_btype(
                    storage, storage_value, path, offset, context
                )
        case UnionType():
            # A union value is validated by the variant's own checks
            # on encode/decode: the encoder rejects a foreign body or
            # a body of the wrong variant with EncodeError, and the
            # decoder only ever produces a selected variant. Checking
            # membership here would turn those encode-time errors
            # into construction-time ValidationErrors.
            return


# -- Constraint checks ---------------------------------------------------------


def _check_one_constraint(
    constraint: Any, value: Any, path: str, offset: int | None
) -> None:
    try:
        ok = constraint.check(value)
    except Exception as exc:
        # A buggy validator is a validation failure, with the original
        # error chained so the bug is not hidden.
        raise ValidationError(
            "",
            path=path,
            expected=constraint.describe(),
            received=value,
            offset=offset,
        ) from exc
    if not ok:
        raise ValidationError(
            "",
            path=path,
            expected=constraint.describe(),
            received=value,
            offset=offset,
        )


def _check_field_constraints(
    constraints: tuple[Any, ...], value: Any, path: str, offset: int | None
) -> None:
    for constraint in constraints:
        _check_one_constraint(constraint, value, path, offset)


def _check_constraints_on_btype(
    btype: BinaryType,
    value: Any,
    path: str,
    offset: int | None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Check the constraints carried inside a type: list elements and
    codec storages, which have no ``FieldSpec`` of their own."""
    if isinstance(btype, ConstrainedType):
        for constraint in btype.constraints:
            _check_one_constraint(constraint, value, path, offset)
        _check_constraints_on_btype(btype.inner, value, path, offset, context)
        return
    match unwrap(btype):
        case ListType(element=element) as t:
            if isinstance(value, (list, tuple)):
                sequence: list[Any] = cast(list[Any], value)
                element_offsets = _element_offsets(t, offset, len(sequence))
                for i, item in enumerate(sequence):
                    item_offset = (
                        element_offsets[i] if element_offsets is not None else None
                    )
                    _check_constraints_on_btype(
                        element, item, f"{path}[{i}]", item_offset, context
                    )
        case CodecType(codec=codec, storage=storage):
            if _btype_has_constraints(storage):
                storage_value, ok = _try_codec_encode(codec, value, context)
                if ok:
                    _check_constraints_on_btype(
                        storage, storage_value, path, offset, context
                    )
        case _:
            return


def _element_offsets(
    btype: ListType, field_offset: int | None, count: int
) -> list[int] | None:
    """Byte offset of each list element, or None if not computable.

    Computable when the field offset is known, the count is not
    prefixed by a variable-length integer, and the element has a
    fixed byte size.
    """
    if field_offset is None:
        return None
    match btype.count:
        case CountPrefix(prefix=prefix):
            if isinstance(prefix, IntegerCodec):
                prefix_bytes = prefix.bits // 8
            else:
                return None
        case _:
            prefix_bytes = 0
    elem_bits = fixed_bits(btype.element)
    if elem_bits is None or elem_bits % 8 != 0:
        return None
    elem_bytes = elem_bits // 8
    return [field_offset + prefix_bytes + i * elem_bytes for i in range(count)]


# -- Offsets -------------------------------------------------------------------


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _byte_aligned(btype: BinaryType, size_bits: int | None) -> bool:
    """True if a field of this type starts on a byte boundary.

    The writer flushes pending bits before a byte-oriented field,
    so such a field starts at the next whole byte. Bit fields and
    sub-byte integers (a 12-bit ``int``, an enum over one) pack
    contiguously with whatever bits precede them, as do lists and
    codecs whose elements/storage do, and context fields occupy no
    bytes at all. A dynamic (unknown-size) bytes/str/model field
    is byte-oriented: it flushes pending bits before writing.
    """
    unwrapped = unwrap(btype)
    if isinstance(unwrapped, (BitType, ContextType)):
        return False
    match unwrapped:
        case IntType(bits=bits):
            return bits % 8 == 0
        case EnumType(underlying=underlying):
            return underlying.bits % 8 == 0
        case CodecType(storage=storage):
            return _byte_aligned(storage, fixed_bits(storage))
        case ListType(element=element):
            return _byte_aligned(element, fixed_bits(element))
        case _:
            return size_bits is None or size_bits % 8 == 0


def _field_offsets(
    specs: list[FieldSpec],
    values: dict[str, Any],
    base_offset: int | None,
    context: Mapping[str, Any] | None = None,
    phase: Phase = "decode",
) -> list[int | None]:
    """Best-effort byte offset of each field from a base offset.

    Walks the fields in order, accumulating fixed sizes (bit fields
    accumulate bits, byte fields flush to a byte boundary, ``Align``
    rounds up). Once a field is dynamic, or the field is absent by
    its ``When`` condition (zero bytes), later offsets are unknown
    (``None``) or, for the absent field itself, unchanged. A
    computed alignment makes the position unknowable from here on.
    """
    offsets: list[int | None] = []
    pos_bits: int | None = 0
    scope = EvalScope(values, context if context is not None else {})
    for spec in specs:
        if pos_bits is not None and spec.align is not None:
            if isinstance(spec.align.alignment, int):
                pos_bits = _round_up(_round_up(pos_bits, 8), spec.align.alignment * 8)
            else:
                pos_bits = None
        size_bits = fixed_bits(spec.btype) if pos_bits is not None else None
        # A byte-aligned field starts at the next whole byte: round
        # up *before* recording its offset (a byte field after a
        # 4-bit field starts at byte 1, not byte 0), and advance
        # from the rounded position. A bit-packed field starts
        # wherever the bits are.
        start_bits = pos_bits
        if start_bits is not None and _byte_aligned(spec.btype, size_bits):
            start_bits = _round_up(start_bits, 8)
        if start_bits is None or base_offset is None:
            offsets.append(None)
        else:
            offsets.append(base_offset + start_bits // 8)
        if pos_bits is None:
            continue
        if spec.when is not None and not spec.when.matches(scope, phase=phase):
            continue
        if size_bits is None:
            pos_bits = None
            continue
        pos_bits = start_bits + size_bits if start_bits is not None else None
    return offsets


# -- Nested models ---------------------------------------------------------------


def _collect_nested(
    btype: BinaryType,
    value: Any,
    path: str,
    offset: int | None,
    skip_marked: bool = False,
    context: Mapping[str, Any] | None = None,
) -> list[tuple[Any, str, int | None]]:
    """Nested model instances inside a value, in validation order.

    When ``skip_marked`` is set (construction only), a nested model
    that already carries a ``_binal_validated`` marker is not
    collected: it was validated by its own construction.
    """
    if isinstance(btype, ConstrainedType):
        return _collect_nested(btype.inner, value, path, offset, skip_marked, context)
    match unwrap(btype):
        case ModelType():
            if skip_marked and getattr(value, "_binal_validated", False):
                return []
            return [(value, path, offset)]
        case ListType(element=element) as t:
            items: list[tuple[Any, str, int | None]] = []
            if isinstance(value, (list, tuple)):
                sequence: list[Any] = cast(list[Any], value)
                element_offsets = _element_offsets(t, offset, len(sequence))
                for i, item in enumerate(sequence):
                    item_offset = (
                        element_offsets[i] if element_offsets is not None else None
                    )
                    items.extend(
                        _collect_nested(
                            element,
                            item,
                            f"{path}[{i}]",
                            item_offset,
                            skip_marked,
                            context,
                        )
                    )
            return items
        case CodecType(codec=codec, storage=storage):
            if _btype_has_model(storage):
                storage_value, ok = _try_codec_encode(codec, value, context)
                if ok:
                    return _collect_nested(
                        storage, storage_value, path, offset, skip_marked, context
                    )
            return []
        case UnionType():
            # Only recurse when the value is a model at all; a
            # foreign body (or None) is the encoder's error, not
            # this function's.
            if getattr(value, "_binal_specs", None) is not None:
                if skip_marked and getattr(value, "_binal_validated", False):
                    return []
                return [(value, path, offset)]
            return []
        case _:
            return []


# -- The validation walk ---------------------------------------------------------


@dataclass
class _Frame:
    """One model being validated on the explicit stack."""

    instance: Any
    specs: list[FieldSpec]
    values: dict[str, Any]
    scope: EvalScope
    path: str
    phase: Literal["construct", "encode", "decode"]
    offsets: list[int | None]
    base_offset: int | None
    index: int = 0
    stage: Literal["fields", "derived", "hook"] = "fields"


def _make_frame(
    instance: Any,
    path: str,
    phase: Literal["construct", "encode", "decode"],
    offset: int | None,
    field_offsets: dict[str, tuple[int, int]] | None,
    context: Mapping[str, Any] | None = None,
) -> _Frame:
    getter = getattr(instance, "_binal_specs", None)
    if getter is None:
        raise TypeError(
            f"validate_model: {type(instance).__name__} is not a BinaryModel"
        )
    specs: list[FieldSpec] = getter()
    values: dict[str, Any] = {
        spec.name: getattr(instance, spec.name, None) for spec in specs
    }
    scope = EvalScope(values, context if context is not None else {})
    # A wrong-typed context value must fail here, with the type error,
    # before any When predicate that reads it is evaluated: offset
    # computation below evaluates those predicates.
    for spec in specs:
        if not spec.is_context:
            continue
        value = values.get(spec.name)
        if value is None:
            continue
        field_path = f"{path}.{spec.name}" if path else spec.name
        unwrapped = unwrap(spec.btype)
        check_context_value(
            unwrapped.py_type
            if isinstance(unwrapped, ContextType)
            else spec.annotation,
            value,
            field_path,
        )
    if field_offsets is not None:
        offsets: list[int | None] = [
            field_offsets.get(spec.name, (None, None))[0] for spec in specs
        ]
    else:
        offsets = _field_offsets(specs, values, offset, context, phase)
    starts = [o for o in offsets if o is not None]
    base_offset = min(starts) if starts else offset
    return _Frame(instance, specs, values, scope, path, phase, offsets, base_offset)


def _check_derived(frame: _Frame) -> None:
    """Derived-field consistency: stored vs computed values."""
    specs_by_name = {spec.name: spec for spec in frame.specs}
    for i, spec in enumerate(frame.specs):
        if spec.when is not None and not spec.when.matches(
            frame.scope, phase=frame.phase
        ):
            continue
        field_path = f"{frame.path}.{spec.name}" if frame.path else spec.name
        field_offset = frame.offsets[i]
        if spec.length_of is not None:
            target = frame.values.get(spec.length_of.field)
            target_spec = specs_by_name.get(spec.length_of.field)
            expected = derived_length(
                target, target_spec.btype if target_spec is not None else None
            )
            stored = frame.values.get(spec.name)
            if stored != expected:
                raise ValidationError(
                    "",
                    path=field_path,
                    expected=f"length {expected}",
                    received=stored,
                    offset=field_offset,
                )
        elif spec.count_of is not None:
            target = frame.values.get(spec.count_of.field)
            expected = len(target) if target is not None else 0
            stored = frame.values.get(spec.name)
            if stored != expected:
                raise ValidationError(
                    "",
                    path=field_path,
                    expected=f"count {expected}",
                    received=stored,
                    offset=field_offset,
                )
        elif spec.const is not None:
            stored = frame.values.get(spec.name)
            if stored != spec.const.value:
                raise ValidationError(
                    "",
                    path=field_path,
                    expected=f"the constant {spec.const.value!r}",
                    received=stored,
                    offset=field_offset,
                )


def _run_hook(frame: _Frame) -> None:
    """Run a model's ``__binal_validate__`` hook, if it defines one."""
    hook = getattr(frame.instance, "__binal_validate__", None)
    if hook is None:
        return
    try:
        hook()
    except ValidationError as exc:
        if exc.offset is None:
            exc.offset = frame.base_offset
        raise
    except Exception as exc:
        raise ValidationError(
            f"Model validation failed for {type(frame.instance).__name__}: {exc}",
            path=frame.path or type(frame.instance).__name__,
            offset=frame.base_offset,
        ) from exc


def validate_model(
    instance: Any,
    *,
    path: str,
    phase: Literal["construct", "encode", "decode"],
    offset: int | None = None,
    field_offsets: dict[str, tuple[int, int]] | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Validate a model instance: types, constraints, nested models,
    derived-field consistency, then ``__binal_validate__``.

    ``path`` is the dotted path of this model (its class name at the
    top level). ``phase`` is which path is validating: ``"construct"``
    (``__init__``), ``"encode"`` (start of ``encode_into``, before
    any byte is written), or ``"decode"`` (end of decoding, after
    checksum verification). ``offset`` is the model's byte offset in
    the wire when known (the writer/reader position at the start of
    the model); ``field_offsets`` is the decoder's per-field
    ``(start, end)`` map, which gives exact field offsets on decode.
    ``context`` is the external context supplied to the entry point,
    visible to ``When`` predicates and codecs during validation.
    """
    stack: list[_Frame] = [
        _make_frame(instance, path, phase, offset, field_offsets, context)
    ]
    while stack:
        frame = stack[-1]
        if frame.stage == "fields":
            if frame.index < len(frame.specs):
                spec = frame.specs[frame.index]
                frame.index += 1
                field_path = f"{frame.path}.{spec.name}" if frame.path else spec.name
                field_offset = frame.offsets[frame.index - 1]
                value = frame.values.get(spec.name)
                if value is None:
                    # A None value is not validated (see the module
                    # docstring): construction stores it, encoding
                    # rejects it with EncodeError.
                    continue
                if spec.when is not None and not spec.when.matches(
                    frame.scope, phase=frame.phase
                ):
                    # Absent on the wire: not validated.
                    continue
                if frame.phase == "construct" and spec.is_derived:
                    # Derived values are computed by __init__ itself
                    # and may transiently exceed their width (a
                    # LengthOf of 300 in a UInt8 field); the encoder
                    # checks them. Their consistency is still checked
                    # in the derived stage below.
                    continue
                try:
                    if spec.is_context:
                        unwrapped = unwrap(spec.btype)
                        check_context_value(
                            unwrapped.py_type
                            if isinstance(unwrapped, ContextType)
                            else spec.annotation,
                            value,
                            field_path,
                        )
                    else:
                        _check_type(
                            spec.btype,
                            value,
                            field_path,
                            field_offset,
                            frame.scope.context,
                        )
                    _check_field_constraints(
                        spec.constraints, value, field_path, field_offset
                    )
                    _check_constraints_on_btype(
                        spec.btype,
                        value,
                        field_path,
                        field_offset,
                        frame.scope.context,
                    )
                except ValidationError as exc:
                    if exc.offset is None:
                        exc.offset = field_offset
                    raise
                nested = _collect_nested(
                    spec.btype,
                    value,
                    field_path,
                    field_offset,
                    skip_marked=frame.phase == "construct",
                    context=frame.scope.context,
                )
                for nested_instance, nested_path, nested_offset in reversed(nested):
                    stack.append(
                        _make_frame(
                            nested_instance,
                            nested_path,
                            frame.phase,
                            nested_offset,
                            None,
                            frame.scope.context,
                        )
                    )
            else:
                frame.stage = "derived"
        elif frame.stage == "derived":
            _check_derived(frame)
            frame.stage = "hook"
        else:
            stack.pop()
            _run_hook(frame)
            # This model (and everything below it that was walked)
            # passed validation. Mark it so a later construction does
            # not walk it again; encode/decode never trust the mark.
            object.__setattr__(frame.instance, "_binal_validated", True)


def validate_value(
    btype: BinaryType,
    value: Any,
    path: str,
    *,
    offset: int | None = None,
    context: Mapping[str, Any] | None = None,
) -> None:
    """Validate one decoded/encoded value against its binary type:
    its type (including a codec's Python domain and storage type)
    and the constraints carried inside the type (list elements,
    codec storages). Nested models are only ``isinstance``-checked;
    their own validation is :func:`validate_model`'s job."""
    _check_type(btype, value, path, offset, context)
    _check_constraints_on_btype(btype, value, path, offset, context)
