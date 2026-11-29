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

Validation is compiled per model class: each field gets one
predicate, built once from its binary type, that is True exactly
when the diagnostic checks (``_check_type`` and the constraint
checks) would pass. A valid value therefore costs one call and no
path, offset, or error construction. When a predicate fails, the
diagnostic checks run for that field and raise the exact error;
field offsets are computed only then. Constraint and ``When``
callables are expected to be pure: one may be called again to
produce the diagnostic.

On decode, a field whose value the decoder guarantees (an integer,
bool, bytes, str, enum, bit field, or model of the declared type,
or a list of those) skips the type predicate; constraints, floats,
varints, and codec values are still checked.

A nested model that was already validated carries a
``_binal_validated`` marker, set when its frame completes without
error, and is not walked again at construction or decode: at
construction it was checked by its own construction, and on decode
every nested model was produced and validated by the same decode.
Re-walking it from every ancestor would make a deeply nested model
quadratic. ``encode()`` never trusts the marker and walks the full
tree, so a nested model mutated after construction is still caught.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Mapping, Sequence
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

from ..codecs import Codec
from ..errors import ValidationError
from ..types import Integer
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
    RefType,
    StrType,
    UnionType,
    VarIntType,
    fixed_bits,
    unwrap,
)
from .context import check_context_value, context_py_type, matches_type
from .expr import EvalScope, Phase
from .floats import FLOAT_MAX, NO_INFINITY
from .ranges import (
    check_bit_range,
    check_float_range,
    check_int_range,
    check_varint_range,
    int_range,
    ints_in_range,
)
from .sizes import derived_length
from .spec import FieldSpec, class_info, is_model, specs_of

__all__ = ["validate_model", "validate_value"]

if TYPE_CHECKING:
    from ..model import BinaryModel


# -- Codec helpers -----------------------------------------------------------


def _codec_python_type(codec: Codec[Any, Any]) -> Any:
    """The ``PyT`` of a ``Codec[PyT, StorageT]``, if declared."""
    for klass in type(codec).__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            if get_origin(base) is Codec:
                args = get_args(base)
                if len(args) == 2:
                    return args[0]
    return None


def _enum_expectation(enum_cls: type[Any], on_unknown: str) -> str:
    if on_unknown == "keep":
        return f"a {enum_cls.__name__} member or integer"
    return f"a {enum_cls.__name__} member"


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


def _btype_has_model(btype: BinaryType) -> bool:
    """True if a type (or anything inside it) holds a nested model."""
    if isinstance(btype, ConstrainedType):
        return _btype_has_model(btype.inner)
    match unwrap(btype):
        case ModelType() | RefType(target=ModelType()):
            return True
        case RefType(target=target):
            return _btype_has_model(target)
        case UnionType():
            return True
        case ListType(element=element):
            return _btype_has_model(element)
        case CodecType(storage=storage):
            return _btype_has_model(storage)
        case _:
            return False


def _model_classes(btype: BinaryType) -> list[type[BinaryModel]]:
    """The model classes a type holds directly: in lists and references,
    not inside those models."""
    if isinstance(btype, ConstrainedType):
        return _model_classes(btype.inner)
    match unwrap(btype):
        case ModelType(cls=cls):
            return [cls]
        case RefType(target=target) | ListType(element=target):
            return _model_classes(target)
        case _:
            return []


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
                if type(value) is int and t.on_unknown == "keep":
                    if type(t.width) is int:
                        check_bit_range(t, value, path)
                    return
                raise ValidationError(
                    "",
                    path=path,
                    expected=_enum_expectation(t.enum_cls, t.on_unknown),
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
        case RefType(target=ModelType(cls=cls), optional=optional):
            if not (isinstance(value, cls) or (optional and value is None)):
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"a {cls.__name__}" + (" or None" if optional else ""),
                    received=value,
                    offset=offset,
                )
        case RefType(target=target, optional=optional):
            if not (optional and value is None):
                _check_type(target, value, path, offset, context)
        case EnumType() as t:
            if isinstance(value, t.enum_cls):
                return
            if type(value) is int and t.on_unknown == "keep":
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
                expected=_enum_expectation(t.enum_cls, t.on_unknown),
                received=value,
                offset=offset,
            )
        case CodecType(codec=codec):
            # The Python value against the codec's Python domain; the
            # storage value is validated where it exists (after encode,
            # before decode).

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
            if isinstance(prefix, Integer):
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
    specs: Sequence[FieldSpec],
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


# -- Compiled checks -------------------------------------------------------------
#
# A check is a predicate compiled once per field from its binary type:
# True means the value passes every type, range, and constraint test
# the diagnostic functions above would run. It builds no paths,
# offsets, or errors, so the common case -- a valid value -- costs one
# call. When a check fails (or raises), the diagnostic functions run
# for that field and raise the exact error with its path and offset.

type Check = Callable[[Any], bool]


def _all(checks: Sequence[Check]) -> Check | None:
    match len(checks):
        case 0:
            return None
        case 1:
            return checks[0]
        case _:
            return lambda value: all(check(value) for check in checks)


def _constraints_check(constraints: Sequence[Any]) -> Check | None:
    if not constraints:
        return None
    return lambda value: all(c.check(value) for c in constraints)


def _int_check(lo: int, hi: int) -> Check:
    return lambda value: type(value) is int and lo <= value <= hi


def _bit_bounds(t: BitType) -> tuple[int, int] | None:
    width = t.width
    if not isinstance(width, int):
        return None
    if t.signed:
        return -(1 << (width - 1)), (1 << (width - 1)) - 1
    return 0, (1 << width) - 1


def _float_check(t: FloatType) -> Check:
    limit = FLOAT_MAX[t.format]
    no_infinity = t.format in NO_INFINITY

    def check(value: Any) -> bool:
        if type(value) is bool or not isinstance(value, (int, float)):
            return False
        as_float = float(value)
        if math.isinf(as_float):
            return not no_infinity
        return limit is None or math.isnan(as_float) or abs(as_float) <= limit

    return check


def _list_check(t: ListType) -> Check:
    element = t.element
    if type(element) is IntType:
        lo, hi = int_range(element)

        def int_items(value: Any) -> bool:
            return isinstance(value, (list, tuple)) and ints_in_range(
                cast(Sequence[Any], value), lo, hi
            )

        return int_items
    item = _compile_check(element)
    if item is None:
        return lambda value: isinstance(value, (list, tuple))

    def items(value: Any) -> bool:
        return isinstance(value, (list, tuple)) and all(
            map(item, cast(Sequence[Any], value))
        )

    return items


def _compile_check(btype: BinaryType) -> Check | None:
    """The check for a value of ``btype``; None when nothing can fail.

    Mirrors :func:`_check_type` plus :func:`_check_constraints_on_btype`:
    ``True`` exactly when neither would raise.
    """
    if isinstance(btype, ConstrainedType):
        return _all(
            [
                c
                for c in (
                    _compile_check(btype.inner),
                    _constraints_check(btype.constraints),
                )
                if c is not None
            ]
        )
    match btype:
        case IntType():
            return _int_check(*int_range(btype))
        case VarIntType(zigzag=True, bits=int() as bits):
            return _int_check(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        case VarIntType(kind="uleb128", zigzag=False):
            return lambda value: type(value) is int and value >= 0
        case VarIntType():
            return lambda value: type(value) is int
        case FloatType():
            return _float_check(btype)
        case BoolType():
            return lambda value: type(value) is bool
        case BitType(is_bool=True):
            return lambda value: type(value) is bool
        case BitType(enum_cls=None):
            bounds = _bit_bounds(btype)
            if bounds is None:
                return lambda value: type(value) is int
            return _int_check(*bounds)
        case BitType(enum_cls=type() as enum_cls, on_unknown=on_unknown):
            bounds = _bit_bounds(btype)
            keep = on_unknown == "keep"
            return lambda value: (
                isinstance(value, enum_cls)
                or (
                    keep
                    and type(value) is int
                    and (bounds is None or bounds[0] <= value <= bounds[1])
                )
            )
        case BytesType():
            return lambda value: isinstance(value, (bytes, bytearray))
        case StrType():
            return lambda value: type(value) is str
        case ListType():
            return _list_check(btype)
        case ModelType(cls=cls):
            return lambda value: isinstance(value, cls)
        case RefType(target=ModelType(cls=cls), optional=optional):
            return lambda value: isinstance(value, cls) or (optional and value is None)
        case RefType(target=target, optional=optional):
            inner = _compile_check(target)
            if inner is None:
                return None
            return lambda value: (optional and value is None) or inner(value)
        case EnumType(enum_cls=enum_cls, on_unknown=on_unknown):
            lo, hi = int_range(btype.underlying)
            keep = on_unknown == "keep"
            return lambda value: (
                isinstance(value, enum_cls)
                or (keep and type(value) is int and lo <= value <= hi)
            )
        case CodecType(codec=codec):
            python_types = _concrete_types(_codec_python_type(codec))
            if python_types is None:
                return None
            return lambda value: isinstance(value, python_types)
        case _:
            # A union is checked by the encoder and the decoder; a
            # context field by its declared Python type (below).
            return None


def _field_check(spec: FieldSpec) -> Check | None:
    """The check for one field: its type, then its own constraints."""
    if spec.is_context:
        py_type = context_py_type(spec)
        checks: list[Check | None] = [
            lambda value: matches_type(py_type, value),
            _constraints_check(spec.constraints),
            _compile_check(spec.btype),
        ]
    else:
        checks = [_compile_check(spec.btype), _constraints_check(spec.constraints)]
    return _all([c for c in checks if c is not None])


def _decoder_guarantees(btype: BinaryType) -> bool:
    """True if every value the decoder produces for ``btype`` passes its
    type check: the reader returns an in-range ``int``, a ``bool``,
    ``bytes``, a ``str``, an enum member (or, with ``keep``, an
    integer of the underlying width), or an instance of the model
    class. Floats, varints, and codec values are still checked: a
    bounded varint can be over-long, and a codec returns whatever its
    ``decode`` does.
    """
    match btype:
        case IntType() | BoolType() | BitType() | BytesType() | StrType():
            return True
        case EnumType() | ModelType() | RefType():
            return True
        case ListType(element=element):
            return _decoder_guarantees(element)
        case _:
            return False


@dataclass(frozen=True, slots=True)
class _FieldPlan:
    index: int
    spec: FieldSpec
    check: Check | None
    decode_check: Check | None
    nested: bool
    allows_none: bool


@dataclass(frozen=True, slots=True)
class _ModelPlan:
    """What validating one model class needs, compiled once."""

    specs: tuple[FieldSpec, ...]
    value_names: tuple[str, ...]
    fields: tuple[_FieldPlan, ...]
    context_fields: tuple[tuple[FieldSpec, Any], ...]
    derived: tuple[tuple[int, FieldSpec], ...]
    # For a model whose validation is only its fields' own checks (no
    # conditions, derived fields, context, nested models, or hook): the
    # fields and their checks, run without the walk. None otherwise.
    flat: tuple[tuple[str, Check | None, Check | None], ...] | None


def _flat_checks(
    cls: type[BinaryModel], fields: list[_FieldPlan]
) -> tuple[tuple[str, Check | None, Check | None], ...] | None:
    if getattr(cls, "__binal_validate__", None) is not None:
        return None
    for fp in fields:
        spec = fp.spec
        if (
            spec.when is not None
            or spec.is_context
            or spec.is_derived
            or spec.length_of is not None
            or spec.count_of is not None
            or spec.const is not None
            or fp.nested
            or fp.allows_none
        ):
            return None
    return tuple((fp.spec.name, fp.check, fp.decode_check) for fp in fields)


_PLANS: dict[type[Any], _ModelPlan] = {}


def _plan_of(cls: type[BinaryModel]) -> _ModelPlan:
    specs = specs_of(cls)
    plan = _PLANS.get(cls)
    if plan is None or plan.specs is not specs:
        fields: list[_FieldPlan] = []
        for i, spec in enumerate(specs):
            if (
                spec.checksum is not None
                or spec.offset is not None
                or spec.piece_of is not None
            ):
                # Only exist as the result of encoding (see stored_values).
                continue
            unwrapped = unwrap(spec.btype)
            check = _field_check(spec)
            decoded = (
                not spec.is_context
                and not spec.constraints
                and _decoder_guarantees(spec.btype)
            )
            fields.append(
                _FieldPlan(
                    i,
                    spec,
                    check,
                    None if decoded else check,
                    _btype_has_model(spec.btype),
                    (isinstance(unwrapped, ContextType) and unwrapped.allows_none)
                    or (isinstance(unwrapped, RefType) and unwrapped.optional),
                )
            )
        has_derived = any(
            spec.length_of is not None
            or spec.count_of is not None
            or spec.const is not None
            for spec in specs
        )
        plan = _PLANS[cls] = _ModelPlan(
            specs=specs,
            value_names=class_info(cls).value_names,
            fields=tuple(fields),
            context_fields=tuple(
                (spec, context_py_type(spec)) for spec in specs if spec.is_context
            ),
            derived=tuple(
                (i, spec)
                for i, spec in enumerate(specs)
                if spec.length_of is not None
                or spec.count_of is not None
                or spec.const is not None
            ),
            flat=None if has_derived else _flat_checks(cls, fields),
        )
    return plan


_DECODE_TRUSTED: dict[type[Any], tuple[tuple[FieldSpec, ...], bool]] = {}


def _decode_trusted(cls: type[BinaryModel]) -> bool:
    """Whether everything validation checks of a decoded ``cls`` the
    decoder has already enforced: every field's type is one the decoder
    guarantees and has no Python-only constraint, there is no context
    field or ``__binal_validate__`` hook, and the same holds for every
    model it nests. Derived fields and conditions need no check: the
    decoder verified them against the bytes."""
    specs = specs_of(cls)
    cached = _DECODE_TRUSTED.get(cls)
    if cached is not None and cached[0] is specs:
        return cached[1]
    # A model that contains itself is trusted unless something else in
    # it is not.
    _DECODE_TRUSTED[cls] = (specs, True)
    plan = _plan_of(cls)
    trusted = (
        getattr(cls, "__binal_validate__", None) is None
        and not plan.context_fields
        and all(
            fp.decode_check is None
            and all(_decode_trusted(c) for c in _model_classes(fp.spec.btype))
            for fp in plan.fields
        )
    )
    _DECODE_TRUSTED[cls] = (specs, trusted)
    return trusted


def _flat_valid(
    instance: BinaryModel,
    flat: tuple[tuple[str, Check | None, Check | None], ...],
    decode: bool,
) -> bool:
    """Whether every field passes its check; False sends the model to
    the full walk, which raises the exact error."""
    for name, check, decode_check in flat:
        value = getattr(instance, name)
        if value is None:
            return False
        run = decode_check if decode else check
        if run is None:
            continue
        try:
            if not run(value):
                return False
        except Exception:  # noqa: BLE001 - diagnosed by the full walk
            return False
    return True


def _flat_passes(
    instance: BinaryModel, phase: Literal["construct", "encode", "decode"]
) -> bool:
    """Whether a model whose validation is only its fields' own checks
    passes them; it is then marked validated without a walk."""
    flat = _plan_of(type(instance)).flat
    if flat is None or not _flat_valid(instance, flat, decode=phase == "decode"):
        return False
    object.__setattr__(instance, "_binal_validated", True)
    return True


# -- The validation walk ---------------------------------------------------------


def _nested_models(
    btype: BinaryType, value: Any, indices: tuple[int, ...], trust_marked: bool
) -> list[tuple[Any, tuple[int, ...]]]:
    """Nested model instances inside a value, in validation order, with
    the list indices that lead to each.

    When ``trust_marked`` is set, a nested model that already carries
    a ``_binal_validated`` marker is not collected.
    """
    while isinstance(btype, ConstrainedType):
        btype = btype.inner
    match btype:
        case ModelType() | RefType(target=ModelType()):
            if value is None or (
                trust_marked and getattr(value, "_binal_validated", False)
            ):
                return []
            return [(value, indices)]
        case ListType(element=element):
            items: list[tuple[Any, tuple[int, ...]]] = []
            if isinstance(value, (list, tuple)):
                for i, item in enumerate(cast(list[Any], value)):
                    items.extend(
                        _nested_models(element, item, (*indices, i), trust_marked)
                    )
            return items
        case UnionType():
            # Only recurse when the value is a model at all; a
            # foreign body (or None) is the encoder's error, not
            # this function's.
            if not is_model(value):
                return []
            if trust_marked and getattr(value, "_binal_validated", False):
                return []
            return [(value, indices)]
        case _:
            return []


def _element_offset(btype: ListType, field_offset: int | None, i: int) -> int | None:
    """Byte offset of element ``i`` of a list (see :func:`_element_offsets`)."""
    offsets = _element_offsets(btype, field_offset, i + 1)
    return None if offsets is None else offsets[i]


@dataclass(slots=True)
class _Frame:
    """One model being validated on the explicit stack.

    Offsets are only needed for error diagnostics, so they are
    resolved on first use: the frame's own offset from its parent's
    field offset (and the list indices leading to it), its field
    offsets from the decoder's map or by walking the fixed sizes.
    """

    instance: Any
    plan: _ModelPlan
    values: dict[str, Any]
    scope: EvalScope
    path: str
    phase: Literal["construct", "encode", "decode"]
    origin: int | None = None
    field_map: dict[str, tuple[int, int]] | None = None
    parent: _Frame | None = None
    parent_index: int = 0
    indices: tuple[int, ...] = ()
    index: int = 0
    _offsets: list[int | None] | None = None

    def own_offset(self) -> int | None:
        parent = self.parent
        if parent is None:
            return self.origin
        offset = parent.offsets()[self.parent_index]
        btype = parent.plan.specs[self.parent_index].btype
        for i in self.indices:
            while isinstance(btype, ConstrainedType):
                btype = btype.inner
            assert isinstance(btype, ListType)
            offset = _element_offset(btype, offset, i)
            btype = btype.element
        return offset

    def offsets(self) -> list[int | None]:
        if self._offsets is None:
            specs = self.plan.specs
            if self.field_map is not None:
                field_map = self.field_map
                self._offsets = [
                    field_map.get(spec.name, (None, None))[0] for spec in specs
                ]
            else:
                self._offsets = _field_offsets(
                    specs,
                    self.values,
                    self.own_offset(),
                    self.scope.context,
                    self.phase,
                )
        return self._offsets

    def base_offset(self) -> int | None:
        starts = [o for o in self.offsets() if o is not None]
        return min(starts) if starts else self.own_offset()

    def field_path(self, spec: FieldSpec) -> str:
        return f"{self.path}.{spec.name}" if self.path else spec.name


def _make_frame(
    instance: BinaryModel,
    path: str,
    phase: Literal["construct", "encode", "decode"],
    context: Mapping[str, Any],
    **where: Any,
) -> _Frame:
    plan = _plan_of(type(instance))
    values = {name: getattr(instance, name) for name in plan.value_names}
    frame = _Frame(
        instance, plan, values, EvalScope(values, context), path, phase, **where
    )
    # A wrong-typed context value must fail here, with the type error,
    # before any When predicate that reads it is evaluated.
    for spec, py_type in plan.context_fields:
        value = values.get(spec.name)
        if value is not None:
            check_context_value(py_type, value, frame.field_path(spec))
    return frame


def _diagnose_field(frame: _Frame, spec: FieldSpec, offset: int | None) -> None:
    """Raise the exact error for a field whose compiled check failed."""
    value = frame.values.get(spec.name)
    field_path = frame.field_path(spec)
    try:
        if spec.is_context:
            check_context_value(context_py_type(spec), value, field_path)
        else:
            _check_type(spec.btype, value, field_path, offset, frame.scope.context)
        _check_field_constraints(spec.constraints, value, field_path, offset)
        _check_constraints_on_btype(
            spec.btype, value, field_path, offset, frame.scope.context
        )
    except ValidationError as exc:
        if exc.offset is None:
            exc.offset = offset
        raise


def _check_field(frame: _Frame, fp: _FieldPlan) -> bool:
    """Validate one field; True if it is present and may hold models."""
    spec = fp.spec
    value = frame.values.get(spec.name)
    if spec.when is not None and not spec.when.matches(frame.scope, phase=frame.phase):
        # Absent on the wire: the value must say so.
        if value is not None:
            raise ValidationError(
                "Field is absent (its When condition is false) but has a value",
                path=frame.field_path(spec),
                expected=None,
                received=value,
                offset=frame.offsets()[fp.index],
            )
        return False
    if value is None:
        if fp.allows_none:
            return False
        raise ValidationError(
            "Field has no value",
            path=frame.field_path(spec),
            expected="a value",
            received=None,
            offset=frame.offsets()[fp.index],
        )
    if frame.phase == "construct" and spec.is_derived:
        # Derived values are computed by __init__ itself and may
        # transiently exceed their width (a LengthOf of 300 in a UInt8
        # field); the encoder checks them. Their consistency is still
        # checked by _check_derived.
        return False
    check = fp.decode_check if frame.phase == "decode" else fp.check
    if check is not None:
        try:
            ok = check(value)
        except Exception:  # noqa: BLE001 - diagnosed below, with the exact error
            ok = False
        if not ok:
            _diagnose_field(frame, spec, frame.offsets()[fp.index])
    return fp.nested


def _check_derived(frame: _Frame) -> None:
    """Derived-field consistency: stored vs computed values."""
    values = frame.values
    for i, spec in frame.plan.derived:
        if spec.when is not None and not spec.when.matches(
            frame.scope, phase=frame.phase
        ):
            continue
        stored = values.get(spec.name)
        if spec.length_of is not None:
            target_spec = next(
                (s for s in frame.plan.specs if s.name == spec.length_of.field), None
            )
            expected: Any = derived_length(
                values.get(spec.length_of.field),
                target_spec.btype if target_spec is not None else None,
            )
            describe = f"length {expected}"
        elif spec.count_of is not None:
            target = values.get(spec.count_of.field)
            expected = len(target) if target is not None else 0
            describe = f"count {expected}"
        else:
            assert spec.const is not None
            expected = spec.const.value
            describe = f"the constant {expected!r}"
        if stored != expected:
            raise ValidationError(
                "",
                path=frame.field_path(spec),
                expected=describe,
                received=stored,
                offset=frame.offsets()[i],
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
            exc.offset = frame.base_offset()
        raise
    except Exception as exc:
        raise ValidationError(
            f"Model validation failed for {type(frame.instance).__name__}: {exc}",
            path=frame.path or type(frame.instance).__name__,
            offset=frame.base_offset(),
        ) from exc


def validate_model(
    instance: BinaryModel,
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
    ctx: Mapping[str, Any] = context if context is not None else {}
    if phase == "decode" and not ctx and _decode_trusted(type(instance)):
        object.__setattr__(instance, "_binal_validated", True)
        return
    flat = _plan_of(type(instance)).flat
    if (
        flat is not None
        and not ctx
        and _flat_valid(instance, flat, decode=phase == "decode")
    ):
        object.__setattr__(instance, "_binal_validated", True)
        return
    trust_marked = phase != "encode"
    stack: list[_Frame] = [
        _make_frame(instance, path, phase, ctx, origin=offset, field_map=field_offsets)
    ]
    # Each model instance is validated once: references can share an
    # object, and a model built in Python can refer back to itself.
    visited = {id(instance)}
    while stack:
        frame = stack[-1]
        fields = frame.plan.fields
        descended = False
        while frame.index < len(fields):
            fp = fields[frame.index]
            frame.index += 1
            if not _check_field(frame, fp):
                continue
            nested = _nested_models(
                fp.spec.btype, frame.values[fp.spec.name], (), trust_marked
            )
            if not nested:
                continue
            field_path = frame.field_path(fp.spec)
            nested = [(n, i) for n, i in nested if id(n) not in visited]
            visited.update(id(n) for n, _ in nested)
            if not ctx:
                nested = [(n, i) for n, i in nested if not _flat_passes(n, phase)]
            if not nested:
                continue
            for nested_instance, indices in reversed(nested):
                stack.append(
                    _make_frame(
                        nested_instance,
                        field_path + "".join(f"[{i}]" for i in indices),
                        phase,
                        ctx,
                        parent=frame,
                        parent_index=fp.index,
                        indices=indices,
                    )
                )
            descended = True
            break
        if descended:
            continue
        _check_derived(frame)
        stack.pop()
        _run_hook(frame)
        # This model (and everything below it that was walked) passed
        # validation. Mark it so a later construction or decode does
        # not walk it again; encode never trusts the mark.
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
