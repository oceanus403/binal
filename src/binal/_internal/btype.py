"""One internal binary-type representation.

A :class:`BinaryType` is what a field, a list element, and a codec
storage all compile to -- the same value, produced by the same
constructor, called recursively. It is the single source of truth for
"what can be on the wire": the encoder and the decoder each dispatch
on it once (``match btype:``), instead of the six parallel tables over
``FieldSpec.kind: str`` it replaces.

Shape of the hierarchy:

- *Value* types say what Python value a field holds and how wide it
  is: :class:`IntType`, :class:`FloatType`, :class:`BoolType`,
  :class:`VarIntType`, :class:`BitType`, :class:`EnumType`.
- *Framed* types say how a variable-length value is delimited:
  :class:`BytesType` / :class:`StrType` carry a :class:`Frame`
  (``Sized``/``Padded`` | ``Prefixed`` | ``NullTerminated``/``Terminated``), and :class:`ModelType` carries an optional
  frame too. A bytes field with no frame reads to the end of the
  input.
- *Composite* types recurse: :class:`ListType` (element +
  :class:`ListCount`), :class:`ModelType`, :class:`CodecType`
  (codec + storage :class:`BinaryType`), :class:`UnionType`.
- :class:`ConstrainedType` wraps any type with the constraints
  (``Range``, ...) that apply to it -- list elements and codec
  storages carry their constraints this way, since they have no
  :class:`~binal._internal.spec.FieldSpec` of their own.

Field-role metadata -- ``When``, ``Const``, ``LengthOf``, ``Offset``,
``Checksum``, ``Padding``, ``Align`` -- is *not* part of the wire
type and lives on :class:`~binal._internal.spec.FieldSpec` instead.

All variants are frozen dataclasses: a compiled type cannot be
mutated after compilation, and two equal types compare equal.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..codecs import Codec
from ..fields import Space, TaggedUnion
from ..types import ByteOrderName, FloatFormat, Integer, VarIntKind
from .floats import FLOAT_BITS
from .spec import config_of, is_compiling, specs_of

if TYPE_CHECKING:
    from ..model import BinaryModel
    from .expr import EvalScope


# -- Frames: how a variable-length value is delimited -----------------------
@dataclass(frozen=True)
class FixedFrame:
    """Exactly ``length`` bytes on the wire.

    ``length`` is an integer, a field name (its value is the length),
    or a callable receiving the evaluation scope. A non-literal
    length makes the field dynamic (``fixed_size()`` is ``None``).

    ``exact`` is the :class:`~binal.fields.Sized` rule: the value is
    always exactly ``length`` bytes -- decode returns them as-is and
    encode requires ``len(value) == length``. When ``exact`` is
    False, this is the :class:`~binal.fields.Padded` rule: encode
    pads a short value with the ``pad`` pattern, and decode strips
    trailing pad bytes when ``strip`` is True. Nested-model frames
    and ``Padding`` fields always consume exactly ``length`` bytes,
    so ``exact``/``pad``/``strip`` do not change their behaviour.
    """

    length: int | str | Callable[[EvalScope], int]
    encoding: str | None = None
    exact: bool = False
    pad: bytes = b"\x00"
    strip: bool = True


@dataclass(frozen=True)
class PrefixedFrame:
    """A length prefix of the given integer/varint type, then the data.

    ``prefix`` is the resolved codec (``Integer``/``VarInt``),
    not the annotation it was resolved from.
    """

    prefix: Any
    encoding: str | None = None


@dataclass(frozen=True)
class TerminatedFrame:
    """The value, then ``terminator``; the value may not contain it.

    ``unit`` is the alignment the terminator is searched at: one code
    unit of the string encoding (2 bytes in UTF-16, 4 in UTF-32), so
    bytes inside a character never end the value; 1 for bytes.
    """

    terminator: bytes
    unit: int = 1
    encoding: str | None = None

    def end_of(self, raw: bytes) -> int:
        """Index of the first aligned terminator in ``raw``, or -1."""
        start = raw.find(self.terminator)
        while start != -1 and start % self.unit:
            start = raw.find(self.terminator, start + 1)
        return start


Frame = FixedFrame | PrefixedFrame | TerminatedFrame


# -- List counts -------------------------------------------------------------
@dataclass(frozen=True)
class CountFixed:
    """A fixed number of elements."""

    n: int


@dataclass(frozen=True)
class CountPrefix:
    """The element count is prefixed with the given integer/varint type."""

    prefix: Any


@dataclass(frozen=True)
class CountRef:
    """The element count comes from an earlier field named ``field``."""

    field: str


@dataclass(frozen=True)
class CountComputed:
    """The element count is computed by a callable over the scope."""

    expr: Callable[[EvalScope], int]


@dataclass(frozen=True)
class CountTerminated:
    """Elements end at a sentinel value (or predicate)."""

    sentinel: Any
    include: bool = False

    def is_terminator(self, element: object) -> bool:
        if callable(self.sentinel):
            return bool(self.sentinel(element))
        return element == self.sentinel


@dataclass(frozen=True)
class CountGreedy:
    """Elements run to the end of the input."""


ListCount = (
    CountFixed | CountPrefix | CountRef | CountComputed | CountTerminated | CountGreedy
)


# -- Binary types ------------------------------------------------------------
@dataclass(frozen=True)
class IntType:
    """A fixed-width integer; ``byte_order`` overrides the model's."""

    bits: int
    signed: bool
    byte_order: ByteOrderName | None = None


@dataclass(frozen=True)
class FloatType:
    """A binary floating-point value of the given format."""

    format: FloatFormat
    byte_order: ByteOrderName | None = None

    @property
    def bits(self) -> int:
        return FLOAT_BITS[self.format]


@dataclass(frozen=True)
class BoolType:
    """A boolean as one byte, 0 or 1."""


@dataclass(frozen=True)
class VarIntType:
    """A variable-length integer (LEB128 or VLQ, optionally zigzag)."""

    kind: VarIntKind
    zigzag: bool
    bits: int | None = None


@dataclass(frozen=True)
class BitType:
    """A bit field of ``width`` bits; ``is_bool`` decodes to ``bool``.

    ``enum_cls`` carries an enum/flag payload: the field is still
    ``width`` bits on the wire -- an enum is a *value* type, ``Bits``
    is the *representation* -- converting via the enum on decode and
    via ``int(value.value)`` on encode, with ``on_unknown`` shared
    with :class:`EnumType` (``"raise"`` by default, ``"keep"`` keeps
    the raw integer). ``width`` may also be a field name or a
    callable over the evaluation scope; a non-literal width makes
    the field dynamic.
    """

    width: int | str | Callable[[EvalScope], int]
    signed: bool = False
    is_bool: bool = False
    enum_cls: type[enum.Enum] | None = None
    on_unknown: str = "raise"


@dataclass(frozen=True)
class BytesType:
    """Bytes; ``frame`` delimits them, or ``None`` reads to the end."""

    frame: Frame | None = None


@dataclass(frozen=True)
class StrType:
    """A string; ``frame`` is required (compile time enforces it)."""

    frame: Frame | None = None
    encoding: str = "utf-8"


@dataclass(frozen=True)
class ListType:
    """A list of ``element`` values, counted by ``count``."""

    element: BinaryType
    count: ListCount


@dataclass(frozen=True)
class ModelType:
    """A nested model, optionally read inside a ``frame``."""

    cls: type[BinaryModel]
    frame: Frame | None = None
    byte_order: ByteOrderName | None = None
    #: Read from its own address space (``Space`` marker).
    space: Space | None = None
    #: The arguments of the model's parameters, in parameter order
    #: (``Args`` marker).
    args: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class RefType:
    """A reference: ``storage`` holds the address of a ``target`` object
    at ``base + address * unit``; ``null`` means no object, when the
    field is ``optional``."""

    #: A model, or the type of a value (bytes, a string, a list).
    target: BinaryType
    storage: IntType
    base: Any = 0
    unit: Any = 1
    null: int | None = None
    align: int | None = None
    intern: bool = False
    optional: bool = False


@dataclass(frozen=True)
class EnumType:
    """An enum value backed by an integer ``underlying`` type."""

    enum_cls: type[enum.Enum]
    underlying: IntType
    on_unknown: str = "raise"


@dataclass(frozen=True)
class CodecType:
    """A custom codec: the Python value converts to ``storage``."""

    codec: Codec[Any, Any]
    storage: BinaryType


@dataclass(frozen=True)
class UnionType:
    """A union of model classes.

    With ``tagged_union`` an earlier field selects the variant; without
    it the members are tried in declaration order and the first that
    decodes wins (encoding picks the member the value is an instance of).
    """

    members: tuple[Any, ...]
    tagged_union: TaggedUnion | None = None

    @property
    def models(self) -> tuple[type[BinaryModel], ...]:
        """The member model classes, in declaration order."""
        return tuple(m for m in self.members if m is not type(None))


@dataclass(frozen=True)
class ContextType:
    """A context field: zero bytes on the wire.

    The value is supplied from outside the wire (see
    :mod:`binal.context`) and lives on the instance like any other
    field, but no byte is read or written for it. ``py_type`` is the
    field's declared Python type, used to check a supplied value;
    ``allows_none`` says whether ``None`` is a valid value (an
    ``Optional`` annotation, or a ``None`` default).
    """

    py_type: Any = None
    allows_none: bool = False


@dataclass(frozen=True)
class ConstrainedType:
    """A type plus the constraints that apply to its values.

    Used for list elements and codec storages, which have no
    ``FieldSpec`` of their own to hold constraints.
    """

    inner: BinaryType
    constraints: tuple[Any, ...] = ()


BinaryType = (
    IntType
    | FloatType
    | BoolType
    | VarIntType
    | BitType
    | BytesType
    | StrType
    | ListType
    | ModelType
    | RefType
    | EnumType
    | CodecType
    | UnionType
    | ContextType
    | ConstrainedType
)


def unwrap(btype: BinaryType) -> BinaryType:
    """Strip a :class:`ConstrainedType` wrapper, if present."""
    if isinstance(btype, ConstrainedType):
        return btype.inner
    return btype


def kind_name(btype: BinaryType) -> str:
    """The old ``FieldSpec.kind`` string for a type, for introspection.

    Layout output reports these names; role fields (padding,
    checksum, derived, offset) are named by the layout code itself.
    """
    match unwrap(btype):
        case IntType():
            return "int"
        case FloatType():
            return "float"
        case BoolType():
            return "bool"
        case VarIntType():
            return "varint"
        case BitType():
            return "bit"
        case BytesType():
            return "bytes"
        case StrType():
            return "str"
        case ListType():
            return "list"
        case ModelType():
            return "model"
        case RefType():
            return "ref"
        case EnumType():
            return "enum"
        case CodecType():
            return "codec"
        case ContextType():
            return "context"
        case UnionType():
            return "union"
        case ConstrainedType(inner=inner):
            return kind_name(inner)
    raise AssertionError(f"unknown BinaryType: {btype!r}")  # pragma: no cover


def _frame_fixed_bits(frame: Frame | None) -> int | None:
    """Fixed size in bits of a frame's payload, or None if dynamic."""
    match frame:
        case FixedFrame(length=length):
            return length * 8 if isinstance(length, int) else None
        case PrefixedFrame(prefix=prefix):
            # A fixed-width integer prefix adds its width; a varint
            # prefix is variable-length, so the total is dynamic.
            if isinstance(prefix, Integer):
                return prefix.bits
            return None
        case _:
            return None


# Re-entrancy guard for fixed_bits on recursive models: while a
# model's size is being computed, asking for it again (through a
# field that references the model itself) returns None instead of
# recursing forever. A recursive model has no fixed size anyway, so
# None is the correct answer; the guard only ever turns a size into
# "unknown", never into a wrong number.
_fixed_bits_active: set[Any] = set()


def _nested_fixed_bits(cls: Any) -> int | None:
    """A nested model's fixed size in bits, or None if unknown.

    An unframed no-storage model reports its *logical* bit size (the
    bit position at the end of its last field, before the final flush
    padding) -- a 4-bit model is 4 bits, not 8 -- so a parent packs
    contiguously around it; the parent's own simulation rounds up at
    the end. A storage model is whole bytes. A model being compiled,
    or one already being sized (recursive), has no known size.
    """
    if is_compiling(cls):
        return None
    if cls in _fixed_bits_active:
        return None
    from .sizes import compute_fixed_bits

    _fixed_bits_active.add(cls)
    try:
        if config_of(cls).storage_bits is not None:
            nested = cls.fixed_size()
            return None if nested is None else nested * 8
        return compute_fixed_bits(specs_of(cls), bit_order=config_of(cls).bit_order)
    finally:
        _fixed_bits_active.discard(cls)


def fixed_bits(btype: BinaryType) -> int | None:
    """Fixed size of a value in bits, or None if it is dynamic.

    The one size function: ``sizes.py``, the compiler, and the
    decoder's collection fast-fail all read sizes from here.
    """
    match unwrap(btype):
        case IntType(bits=bits):
            return bits
        case FloatType() as float_type:
            return float_type.bits
        case BoolType():
            return 8
        case VarIntType():
            return None
        case BitType(width=width):
            return width if isinstance(width, int) else None
        case BytesType(frame=frame):
            if isinstance(frame, FixedFrame):
                return frame.length * 8 if isinstance(frame.length, int) else None
            return None
        case StrType(frame=frame):
            if isinstance(frame, FixedFrame):
                return frame.length * 8 if isinstance(frame.length, int) else None
            return None
        case ListType(element=element, count=CountFixed(n=n)):
            elem_bits = fixed_bits(element)
            if elem_bits is None:
                return None
            return n * elem_bits
        case ListType():
            return None
        case ModelType(space=Space(), frame=None):
            # A space without a frame is the rest of the input.
            return None
        case RefType():
            # The objects it refers to extend the record.
            return None
        case ModelType(cls=cls, frame=frame):
            if isinstance(frame, FixedFrame):
                return frame.length * 8 if isinstance(frame.length, int) else None
            if isinstance(frame, PrefixedFrame):
                prefix_bits = _frame_fixed_bits(frame)
                nested = _nested_fixed_bits(cls)
                if prefix_bits is None or nested is None:
                    return None
                # The framed content is whole bytes (the sub-writer
                # flushes), so the nested model's logical bits round
                # up here; the unframed case below does not round.
                return prefix_bits + ((nested + 7) // 8) * 8
            if frame is not None:
                return None
            return _nested_fixed_bits(cls)
        case EnumType(underlying=underlying):
            return underlying.bits
        case CodecType(storage=storage):
            return fixed_bits(storage)
        case ContextType():
            return 0
        case UnionType():
            return None
        case ConstrainedType(inner=inner):
            return fixed_bits(inner)
    raise AssertionError(f"unknown BinaryType: {btype!r}")  # pragma: no cover


def referenced_fields(btype: BinaryType) -> frozenset[str]:
    """Field names a type refers to (``Sized``/count/discriminator).

    References inside a nested model's own fields belong to that
    model, not to this one, so :class:`ModelType` is not descended
    into; a codec storage and a list element share the enclosing
    model's namespace, so they are.
    """
    return (
        size_references(btype)
        | _discriminator_references(btype)
        | _argument_references(btype)
    )


def _argument_references(btype: BinaryType) -> frozenset[str]:
    """Names a nested model's ``Args`` read."""
    match unwrap(btype):
        case ModelType(args=args) | RefType(target=ModelType(args=args)):
            return frozenset(v for _, v in args if isinstance(v, str))
        case ListType(element=element):
            return _argument_references(element)
        case _:
            return frozenset()


def _discriminator_references(btype: BinaryType) -> frozenset[str]:
    match unwrap(btype):
        case UnionType(tagged_union=TaggedUnion(discriminator=discriminator)):
            return frozenset({discriminator})
        case _:
            return frozenset()


def size_references(btype: BinaryType) -> frozenset[str]:
    """Field names a type's *sizes* refer to (``Sized``/count refs).

    Like :func:`referenced_fields` but without the union
    discriminator: a discriminator is a value reference, not a size,
    so the conditional-size rule does not apply to it. Only string
    references are returned; a callable expression contributes
    nothing here -- its declared dependencies come from
    :func:`callable_dependencies`.
    """

    def _frame_refs(frame: Frame | None) -> frozenset[str]:
        match frame:
            case FixedFrame(length=length):
                return frozenset({length}) if isinstance(length, str) else frozenset()
            case _:
                return frozenset()

    match unwrap(btype):
        case BytesType(frame=frame) | StrType(frame=frame):
            return _frame_refs(frame)
        case ModelType(frame=frame):
            return _frame_refs(frame)
        case RefType(base=base, unit=unit, target=target):
            own = frozenset(e for e in (base, unit) if isinstance(e, str))
            # A value's sizes are read where the reference is.
            if isinstance(target, ModelType):
                return own
            return own | size_references(target)
        case BitType(width=width):
            return frozenset({width}) if isinstance(width, str) else frozenset()
        case ListType(element=element, count=CountRef(field=field)):
            return frozenset({field}) | size_references(element)
        case ListType(element=element):
            return size_references(element)
        case CodecType(storage=storage):
            return size_references(storage)
        case _:
            return frozenset()


def callable_dependencies(btype: BinaryType) -> tuple[str, ...]:
    """Field names a type's callable expressions declare they read.

    The ``depends_on`` hints of every callable inside the type
    (a ``Sized``/``Padded`` length, a bit width, a list
    count), in first-seen order, deduplicated. A callable without
    the hint declares nothing.
    """
    from .expr import depends_on

    found: list[str] = []

    def _add(expr: Any) -> None:
        for name in depends_on(expr):
            if name not in found:
                found.append(name)

    def _frame(frame: Frame | None) -> None:
        match frame:
            case FixedFrame(length=length):
                if callable(length):
                    _add(length)
            case _:
                return

    def _walk(t: BinaryType) -> None:
        match unwrap(t):
            case BytesType(frame=frame) | StrType(frame=frame):
                _frame(frame)
            case ModelType(frame=frame, args=args):
                _frame(frame)
                for _, value in args:
                    if callable(value):
                        _add(value)
            case RefType(base=base, unit=unit, target=ModelType(args=args)):
                for expr in (base, unit, *(v for _, v in args)):
                    if callable(expr):
                        _add(expr)
            case BitType(width=width):
                if callable(width):
                    _add(width)
            case ListType(element=element, count=CountComputed(expr=expr)):
                _add(expr)
                _walk(element)
            case ListType(element=element):
                _walk(element)
            case CodecType(storage=storage):
                _walk(storage)
            case _:
                return

    _walk(btype)
    return tuple(found)


def is_unbounded_greedy(
    btype: BinaryType,
    nested_specs: Callable[[type[Any]], Iterable[BinaryType]],
    _seen: frozenset[type[Any]] = frozenset(),
) -> bool:
    """True if a value of this type can run to the end of the input.

    A greedy bytes field (no frame) or a greedy list runs to the end
    of whatever reader it is decoded from. Inside a bounded frame
    (``Prefixed``/``Sized``/``Padded``) it ends at the frame instead,
    so it is not greedy to EOF. ``nested_specs`` maps a model class to
    its fields' types; recursive models are visited once -- a model
    class already on the recursion stack has its fields walked by the
    ancestor call, so skipping it cannot miss a greedy field.
    """
    match unwrap(btype):
        case BytesType(frame=None) | StrType(frame=None):
            return True
        case ListType(count=CountGreedy()):
            return True
        case ListType(element=element):
            return is_unbounded_greedy(element, nested_specs, _seen)
        case ModelType(space=Space(gather=()), frame=None):
            return True
        case ModelType(cls=cls, frame=None):
            if cls in _seen:
                return False
            seen = _seen | {cls}
            return any(
                is_unbounded_greedy(field_btype, nested_specs, seen)
                for field_btype in nested_specs(cls)
            )
        case ModelType():
            # Bounded by the frame: anything greedy inside ends there.
            return False
        case CodecType(storage=storage):
            return is_unbounded_greedy(storage, nested_specs, _seen)
        case UnionType() as union:
            return any(
                is_unbounded_greedy(ModelType(variant), nested_specs, _seen)
                for variant in union.models
            )
        case _:
            return False


__all__ = [
    "BinaryType",
    "BitType",
    "BoolType",
    "BytesType",
    "CodecType",
    "ConstrainedType",
    "ContextType",
    "CountComputed",
    "CountFixed",
    "CountGreedy",
    "CountPrefix",
    "CountRef",
    "CountTerminated",
    "EnumType",
    "FixedFrame",
    "FloatType",
    "Frame",
    "IntType",
    "ListCount",
    "ListType",
    "ModelType",
    "PrefixedFrame",
    "StrType",
    "TerminatedFrame",
    "UnionType",
    "VarIntType",
    "callable_dependencies",
    "fixed_bits",
    "is_unbounded_greedy",
    "kind_name",
    "referenced_fields",
    "size_references",
    "unwrap",
]
