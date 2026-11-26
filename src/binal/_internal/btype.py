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
  (``Exact``/``Padded`` | ``Prefixed`` | ``Sized`` |
  ``NullTerminated``), and :class:`ModelType` carries an optional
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
from typing import Any, Protocol

from ..codecs import Codec
from ..fields import TaggedUnion
from ..types import IntegerCodec


class _HasFixedSize(Protocol):
    """A model class (only its ``fixed_size`` is needed here)."""

    @classmethod
    def fixed_size(cls) -> int | None: ...


# -- Frames: how a variable-length value is delimited -----------------------
@dataclass(frozen=True)
class FixedFrame:
    """Exactly ``length`` bytes on the wire.

    ``exact`` is the :class:`~binal.fields.Exact` rule: the value is
    always exactly ``length`` bytes -- decode returns them as-is and
    encode requires ``len(value) == length``. When ``exact`` is
    False, this is the :class:`~binal.fields.Padded` rule: encode
    pads a short value with the ``pad`` pattern, and decode strips
    trailing pad bytes when ``strip`` is True. Nested-model frames
    and ``Padding`` fields always consume exactly ``length`` bytes,
    so ``exact``/``pad``/``strip`` do not change their behaviour.
    """

    length: int
    encoding: str | None = None
    exact: bool = False
    pad: bytes = b"\x00"
    strip: bool = True


@dataclass(frozen=True)
class PrefixedFrame:
    """A length prefix of the given integer/varint type, then the data.

    ``prefix`` is the resolved codec (``IntegerCodec``/``VarIntCodec``),
    not the annotation it was resolved from.
    """

    prefix: Any
    encoding: str | None = None


@dataclass(frozen=True)
class SizedFrame:
    """Length taken from an earlier field named ``field``."""

    field: str


@dataclass(frozen=True)
class NullTerminatedFrame:
    """Terminated by a NUL byte (strings only)."""

    encoding: str = "utf-8"


Frame = FixedFrame | PrefixedFrame | SizedFrame | NullTerminatedFrame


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
class CountTerminated:
    """Elements end at a sentinel value (or predicate)."""

    sentinel: Any
    include: bool = False


@dataclass(frozen=True)
class CountGreedy:
    """Elements run to the end of the input."""


ListCount = CountFixed | CountPrefix | CountRef | CountTerminated | CountGreedy


# -- Binary types ------------------------------------------------------------
@dataclass(frozen=True)
class IntType:
    """A fixed-width integer; ``byte_order`` overrides the model's."""

    bits: int
    signed: bool
    byte_order: str | None = None


@dataclass(frozen=True)
class FloatType:
    """A floating-point value of 16, 32, or 64 bits."""

    bits: int
    byte_order: str | None = None


@dataclass(frozen=True)
class BoolType:
    """A boolean as one byte, 0 or 1."""


@dataclass(frozen=True)
class VarIntType:
    """A variable-length integer (LEB128, optionally zigzag)."""

    kind: str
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
    the raw integer).
    """

    width: int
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

    cls: type[_HasFixedSize]
    frame: Frame | None = None
    byte_order: str | None = None


@dataclass(frozen=True)
class EnumType:
    """An enum value backed by an integer ``underlying`` type."""

    enum_cls: type[enum.Enum]
    underlying: IntType
    on_unknown: str = "raise"


@dataclass(frozen=True)
class CodecType:
    """A custom codec: the Python value converts to ``storage``."""

    codec: Codec[Any, Any] | type[Codec[Any, Any]]
    storage: BinaryType


@dataclass(frozen=True)
class UnionType:
    """A discriminated union of model classes."""

    members: tuple[Any, ...]
    tagged_union: TaggedUnion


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
    | EnumType
    | CodecType
    | UnionType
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
        case EnumType():
            return "enum"
        case CodecType():
            return "codec"
        case UnionType():
            return "union"
        case ConstrainedType(inner=inner):
            return kind_name(inner)
    raise AssertionError(f"unknown BinaryType: {btype!r}")  # pragma: no cover


def _frame_fixed_bits(frame: Frame | None) -> int | None:
    """Fixed size in bits of a frame's payload, or None if dynamic."""
    match frame:
        case FixedFrame(length=length):
            return length * 8
        case PrefixedFrame(prefix=prefix):
            # A fixed-width integer prefix adds its width; a varint
            # prefix is variable-length, so the total is dynamic.
            if isinstance(prefix, IntegerCodec):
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
    if getattr(cls, "_binal_compiling", False):
        return None
    if cls in _fixed_bits_active:
        return None
    from .sizes import compute_fixed_bits

    _fixed_bits_active.add(cls)
    try:
        if getattr(cls, "_binal_bit_storage_bits", None) is not None:
            nested = cls.fixed_size()
            return None if nested is None else nested * 8
        return compute_fixed_bits(
            cls._binal_specs(), bit_order=getattr(cls, "_binal_bit_order", "msb")
        )
    except Exception:  # noqa: BLE001 - any specs failure means unknown size
        return None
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
        case FloatType(bits=bits):
            return bits
        case BoolType():
            return 8
        case VarIntType():
            return None
        case BitType(width=width):
            return width
        case BytesType(frame=frame):
            return frame.length * 8 if isinstance(frame, FixedFrame) else None
        case StrType(frame=frame):
            return frame.length * 8 if isinstance(frame, FixedFrame) else None
        case ListType(element=element, count=CountFixed(n=n)):
            elem_bits = fixed_bits(element)
            if elem_bits is None:
                return None
            return n * elem_bits
        case ListType():
            return None
        case ModelType(cls=cls, frame=frame):
            if isinstance(frame, FixedFrame):
                return frame.length * 8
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
    return size_references(btype) | _discriminator_references(btype)


def _discriminator_references(btype: BinaryType) -> frozenset[str]:
    match unwrap(btype):
        case UnionType(tagged_union=tagged_union):
            return frozenset({tagged_union.discriminator})
        case _:
            return frozenset()


def size_references(btype: BinaryType) -> frozenset[str]:
    """Field names a type's *sizes* refer to (``Sized``/count refs).

    Like :func:`referenced_fields` but without the union
    discriminator: a discriminator is a value reference, not a size,
    so the conditional-size rule does not apply to it.
    """
    match unwrap(btype):
        case BytesType(frame=SizedFrame(field=field)):
            return frozenset({field})
        case StrType(frame=SizedFrame(field=field)):
            return frozenset({field})
        case ModelType(frame=SizedFrame(field=field)):
            return frozenset({field})
        case ListType(element=element, count=CountRef(field=field)):
            return frozenset({field}) | size_references(element)
        case ListType(element=element):
            return size_references(element)
        case CodecType(storage=storage):
            return size_references(storage)
        case _:
            return frozenset()


def is_unbounded_greedy(
    btype: BinaryType,
    nested_specs: Callable[[type[Any]], Iterable[BinaryType]],
    _seen: frozenset[type[Any]] = frozenset(),
) -> bool:
    """True if a value of this type can run to the end of the input.

    A greedy bytes field (no frame) or a greedy list runs to the end
    of whatever reader it is decoded from. Inside a bounded frame
    (``Prefixed``/``Sized``/``Exact``/``Padded``) it ends at the frame instead,
    so it is not greedy to EOF. ``nested_specs`` maps a model class to
    its fields' types; recursive models are visited once -- a model
    class already on the recursion stack has its fields walked by the
    ancestor call, so skipping it cannot miss a greedy field.
    """
    match unwrap(btype):
        case BytesType(frame=None):
            return True
        case ListType(count=CountGreedy()):
            return True
        case ListType(element=element):
            return is_unbounded_greedy(element, nested_specs, _seen)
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
        case UnionType(tagged_union=tagged_union):
            return any(
                isinstance(variant, type)
                and is_unbounded_greedy(ModelType(variant), nested_specs, _seen)
                for variant in tagged_union.variants.values()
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
    "NullTerminatedFrame",
    "PrefixedFrame",
    "SizedFrame",
    "StrType",
    "UnionType",
    "VarIntType",
    "fixed_bits",
    "is_unbounded_greedy",
    "kind_name",
    "referenced_fields",
    "size_references",
    "unwrap",
]
