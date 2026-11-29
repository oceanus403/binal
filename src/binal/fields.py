"""Field markers used inside ``Annotated`` type annotations.

Markers are immutable descriptions of a field's wire representation
or role. Invalid arguments are rejected when the marker is created;
combinations that depend on the annotated type are rejected when the
model class is defined.
"""

from __future__ import annotations

import codecs
import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, Literal

from ._internal.expr import EvalScope, Phase, scope_error
from .errors import BinalError, SchemaError
from .types import ByteOrderName

type IntExpr = int | str | Callable[[EvalScope], int]
type OnUnknown = Literal["raise", "keep"]


class _Missing(enum.Enum):
    MISSING = enum.auto()


_MISSING = _Missing.MISSING


def _check_on_unknown(owner: str, on_unknown: str) -> None:
    if on_unknown not in ("raise", "keep"):
        raise SchemaError(
            f"{owner} on_unknown must be 'raise' or 'keep', got {on_unknown!r}"
        )


def _check_encoding(owner: str, encoding: str | None) -> None:
    if encoding is None:
        return
    try:
        codecs.lookup(encoding)
    except LookupError:
        raise SchemaError(f"{owner}: unknown text encoding {encoding!r}") from None


def _check_length(owner: str, length: IntExpr) -> None:
    if isinstance(length, int) and length < 0:
        raise SchemaError(f"{owner} length must be at least 0, got {length}")


@dataclass(frozen=True, slots=True)
class Prefixed:
    """Length-prefixed field: ``Prefixed(UInt16)``.

    The byte length (or, for a nested model, the encoded size) is
    written with ``prefix_type`` before the data. ``encoding`` selects
    the text encoding of a ``str`` field.
    """

    prefix_type: Any
    encoding: str | None = None

    def __post_init__(self) -> None:
        _check_encoding("Prefixed", self.encoding)


@dataclass(frozen=True, slots=True)
class Sized:
    """A field of exactly ``length`` bytes.

    ``length`` is a literal (``Sized(16)``), the name of an earlier
    field (``Sized("n")``), or a callable over the evaluation scope
    (``Sized(lambda scope: scope["n"] - 4)``). The value is never
    padded or stripped: on encode a ``bytes``/``str`` value must
    encode to exactly ``length`` bytes, and a nested model must
    encode to exactly ``length`` bytes and consume all of them on
    decode. Use :class:`Padded` for padded fixed-size fields.
    """

    length: IntExpr
    encoding: str | None = None

    def __post_init__(self) -> None:
        _check_length("Sized", self.length)
        _check_encoding("Sized", self.encoding)


@dataclass(frozen=True, slots=True)
class Padded:
    """A ``bytes`` or ``str`` field padded to ``length`` bytes.

    Encode appends ``pad`` (repeated) to fill the field; a value
    longer than ``length`` is an error. Decode removes trailing pad
    bytes when ``strip`` is true and keeps them otherwise. With
    ``strip=True`` a value that itself ends with the pad byte cannot
    round-trip, so encoding one is rejected. For ``str`` with the
    default NUL pad, decode stops at the first NUL and rejects
    non-zero bytes after it.
    """

    length: IntExpr
    pad: bytes = b"\x00"
    strip: bool = True
    encoding: str | None = None

    def __post_init__(self) -> None:
        _check_length("Padded", self.length)
        if len(self.pad) != 1:
            raise SchemaError(f"Padded pad must be exactly one byte, got {self.pad!r}")
        _check_encoding("Padded", self.encoding)


@dataclass(frozen=True, slots=True)
class NullTerminated:
    """A ``str`` or ``bytes`` field ended by a NUL.

    On a string the terminator is one NUL code unit of the encoding:
    one zero byte for single-byte encodings and UTF-8, two for UTF-16,
    four for UTF-32. Encodings whose NUL is not a run of zero bytes
    (BOM-prefixed ``"utf-16"``/``"utf-32"``, UTF-7, ...) are
    rejected. On bytes the terminator is one zero byte. The value
    itself may not contain the terminator.
    """

    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        _check_encoding("NullTerminated", self.encoding)
        nul = "\0".encode(self.encoding)
        if len(nul) not in (1, 2, 4) or any(nul):
            raise SchemaError(
                f"NullTerminated does not support encoding {self.encoding!r}: "
                "its NUL character is not a run of zero bytes"
            )

    @property
    def unit(self) -> int:
        """Size in bytes of the terminator (one NUL code unit)."""
        return len("\0".encode(self.encoding))


@dataclass(frozen=True, slots=True)
class Array:
    """Collection field with an element count.

    Exactly one of ``count`` and ``count_prefix`` is given:
    ``Array(count=16)`` is a fixed count, ``Array(count="n")`` reads
    the count from an earlier field, ``Array(count=lambda scope: ...)``
    computes it, and ``Array(count_prefix=UInt16)`` writes the count
    before the elements.
    """

    count: IntExpr | None = None
    count_prefix: Any = None

    def __post_init__(self) -> None:
        if (self.count is None) == (self.count_prefix is None):
            raise SchemaError("Array needs exactly one of count and count_prefix")
        if isinstance(self.count, int) and self.count < 0:
            raise SchemaError(f"Array count must be at least 0, got {self.count}")


@dataclass(frozen=True, slots=True)
class Bits:
    """Bit field of ``width`` bits, for use in :class:`BitModel`.

    ``int`` bit fields are unsigned unless ``signed=True``
    (two's complement). On an enum field the enum is the value and
    ``Bits`` the representation; ``on_unknown`` decides what decoding
    an unknown value does: ``"raise"`` or ``"keep"`` (annotate the
    field ``MyEnum | int`` to keep raw integers). ``width`` may also
    be a field name or a callable over the evaluation scope.
    """

    width: IntExpr
    signed: bool = False
    on_unknown: OnUnknown = "raise"

    def __post_init__(self) -> None:
        _check_on_unknown("Bits", self.on_unknown)
        if isinstance(self.width, int) and self.width < 1:
            raise SchemaError(f"Bits width must be at least 1, got {self.width}")


Bit = Annotated[int, Bits(1)]
Bool1 = Annotated[bool, Bits(1)]


@dataclass(frozen=True, slots=True)
class EnumField:
    """Enumeration field backed by an integer type.

    ``on_unknown="keep"`` decodes values outside the enum as plain
    integers; such a field must be annotated ``MyEnum | int`` so its
    type covers every decoded value.
    """

    underlying: Any
    on_unknown: OnUnknown = "raise"

    def __post_init__(self) -> None:
        _check_on_unknown("EnumField", self.on_unknown)


@dataclass(frozen=True, slots=True)
class When:
    """Conditional field presence.

    ``When("kind", equals=2)`` makes the field present when the earlier
    field ``kind`` equals ``2``. ``When(predicate)`` takes a callable
    receiving the evaluation scope (earlier fields and context fields);
    the field is present when its result is truthy. A conditional field is
    annotated ``X | None``: it is ``None`` exactly when absent, and a
    value supplied while the condition is false is an error.
    """

    field: str | Callable[[EvalScope], object]
    equals: object = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.field, str):
            if self.equals is not _MISSING:
                raise SchemaError("When(predicate) takes no equals= argument")
        elif self.equals is _MISSING:
            raise SchemaError(
                f"When({self.field!r}) needs equals=...; "
                "pass a predicate for other conditions"
            )

    def matches(self, scope: EvalScope, *, phase: Phase = "decode") -> bool:
        """True if the field is present given the scope so far."""
        condition = self.field
        if isinstance(condition, str):
            if condition not in scope:
                raise scope_error(
                    phase,
                    f"When condition reads missing field '{condition}'",
                    path="",
                    expected=f"a value for field '{condition}'",
                    received=None,
                    reason="Missing dependency",
                )
            return scope[condition] == self.equals
        try:
            return bool(condition(scope))
        except KeyError as exc:
            missing = exc.args[0] if exc.args else "?"
            raise scope_error(
                phase,
                f"When condition reads missing field '{missing}'",
                path="",
                expected=f"a value for field '{missing}'",
                received=None,
                reason="Missing dependency",
            ) from exc
        except BinalError:
            raise
        except Exception as exc:
            raise scope_error(
                phase,
                f"When condition failed: {exc}",
                path="",
                expected="a computable condition",
                received=None,
                reason="When condition failed",
            ) from exc

    @property
    def predicate(self) -> Callable[[EvalScope], object] | None:
        return None if isinstance(self.field, str) else self.field


@dataclass(frozen=True, slots=True)
class LengthOf:
    """Derived field: the encoded byte length of another field."""

    field: str


@dataclass(frozen=True, slots=True)
class CountOf:
    """Derived field: the number of elements of another field."""

    field: str


@dataclass(frozen=True, slots=True)
class Const:
    """A constant field value, written on encode and verified on decode.

    Works for int, float, bool, bytes, str, and enum fields. A
    ``bytes``/``str`` constant without a length marker takes its
    length from the constant.
    """

    value: object


@dataclass(frozen=True, slots=True)
class ByteOrder:
    """Per-field byte order, overriding the model's byte order."""

    order: ByteOrderName

    def __post_init__(self) -> None:
        if self.order not in ("big", "little"):
            raise SchemaError(
                f"ByteOrder must be 'big' or 'little', got {self.order!r}"
            )


@dataclass(frozen=True, slots=True, eq=False)
class ByteOrderMark:
    """The field's value chooses the byte order of the fields after it.

    ``Annotated[bytes, Sized(2), ByteOrderMark({b"II": "little", b"MM":
    "big"})]`` reads two bytes and continues in the byte order they
    name, as TIFF does. The keys are values of the field: ints, enum
    members, bytes, or strings. Nested models and referenced objects
    after the mark are read in its byte order too, unless a
    ``ByteOrder`` marker overrides it. A value the mapping does not
    name is a decode error and fails validation.
    """

    orders: Mapping[Any, ByteOrderName]

    def __post_init__(self) -> None:
        if not self.orders:
            raise SchemaError("ByteOrderMark needs at least one value")
        for key, order in self.orders.items():
            if order not in ("big", "little"):
                raise SchemaError(
                    f"ByteOrderMark order for {key!r} must be 'big' or 'little', "
                    f"got {order!r}"
                )
        object.__setattr__(self, "orders", MappingProxyType(dict(self.orders)))

    def __repr__(self) -> str:
        return f"ByteOrderMark({dict(self.orders)!r})"

    def describe(self) -> str:
        return "one of " + ", ".join(repr(k) for k in self.orders)

    def check(self, value: Any) -> bool:
        try:
            return value in self.orders
        except TypeError:  # an unhashable value names no order
            return False


@dataclass(frozen=True, slots=True)
class Offset:
    """Derived field holding the byte position of another field.

    ``Offset("payload")`` stores where the ``payload`` field starts,
    measured from the start of the model (``base="start"``) or from the
    offset field itself (``base="self"``); the target must be declared
    after the offset field. On decode the target is read at the stored
    position, so formats with gaps or out-of-order sections decode.

    ``Offset(16)`` or ``Offset(lambda scope: ...)`` positions the
    field declared immediately after the offset field at a fixed or
    computed position (``base`` must be ``"start"``); the stored value
    and the actual position are verified against each other.
    """

    target: str | int | Callable[[EvalScope], int]
    base: Literal["start", "self"] = "start"

    def __post_init__(self) -> None:
        if self.base not in ("start", "self"):
            raise SchemaError(
                f"Offset base must be 'start' or 'self', got {self.base!r}"
            )
        if self.base == "self" and not isinstance(self.target, str):
            raise SchemaError("Offset base='self' needs a target field name")


@dataclass(frozen=True, slots=True)
class Terminated:
    """A list ended by a sentinel element, or bytes/str ended by a delimiter.

    On a list, a value sentinel with ``include=False`` (the default)
    keeps the terminator out of the list: the list may not contain
    the sentinel, encode appends it, and decode drops it. With
    ``include=True`` the list carries the terminator as its last
    element and nowhere else. A callable sentinel is a predicate:
    decoding stops after the first element it accepts. The encoder
    cannot invent such an element, so a predicate requires
    ``include=True``.

    On ``bytes`` the sentinel is a non-empty ``bytes`` delimiter; on
    ``str`` it is a ``str`` (encoded with ``encoding``, default UTF-8)
    or ``bytes`` delimiter. The value may not contain the delimiter,
    encode appends it, and decode drops it.
    """

    sentinel: Any
    include: bool = False
    encoding: str | None = None

    def __post_init__(self) -> None:
        if callable(self.sentinel) and not self.include:
            raise SchemaError("Terminated(predicate) requires include=True")
        if self.encoding is not None:
            _check_encoding("Terminated", self.encoding)

    def is_terminator(self, element: object) -> bool:
        if callable(self.sentinel):
            return bool(self.sentinel(element))
        return element == self.sentinel


@dataclass(frozen=True, slots=True)
class Greedy:
    """A list, bytes, or str read until the end of the input.

    It must be the last field. ``encoding`` applies to a ``str``
    field (default UTF-8).
    """

    encoding: str | None = None

    def __post_init__(self) -> None:
        if self.encoding is not None:
            _check_encoding("Greedy", self.encoding)


@dataclass(frozen=True, slots=True)
class Padding:
    """Reserved zero bytes: written as zeros, verified as zeros."""

    length: int

    def __post_init__(self) -> None:
        if type(self.length) is not int or self.length < 1:
            raise SchemaError(
                f"Padding length must be a positive int, got {self.length!r}"
            )


@dataclass(frozen=True, slots=True)
class Align:
    """Align the next field to a multiple of ``alignment`` bytes."""

    alignment: IntExpr

    def __post_init__(self) -> None:
        if isinstance(self.alignment, int) and self.alignment < 1:
            raise SchemaError(
                f"Align alignment must be at least 1, got {self.alignment}"
            )


@dataclass(frozen=True, slots=True, eq=False)
class TaggedUnion:
    """Discriminated union: the ``discriminator`` field selects the variant.

    ``variants`` maps each discriminator value to a model class; every
    member of the field's union annotation must appear exactly once.
    """

    discriminator: str
    variants: Mapping[Any, type[Any]] = field(default_factory=dict[Any, type[Any]])

    def __post_init__(self) -> None:
        if not self.variants:
            raise SchemaError("TaggedUnion needs at least one variant")
        object.__setattr__(self, "variants", MappingProxyType(dict(self.variants)))


@dataclass(frozen=True, slots=True)
class Ref:
    """The field stores an address; its value is the object stored there.

    ``Annotated[Node, Ref(UInt32)]`` reads a ``UInt32`` and decodes a
    ``Node`` at that address. The object is read after the structure
    that refers to it, so objects can be anywhere, and on encode they
    are allocated after everything else and the address is filled in.

    - ``base``, ``unit``: the object is at ``base + address * unit``
      (a literal, an earlier field's name, or a callable). ``unit`` is
      a page or block size for page-numbered formats. Addresses count
      from the start of the address space: the record being decoded
      (``decode_partial(data, offset)`` starts it at ``offset``), or the
      enclosing ``Space``.
    - ``null``: an address that means "no object"; the field is then
      ``Node | None``.
    - ``align``: objects are allocated at multiples of it.
    - ``intern``: equal objects are stored once (string tables). By
      default two equal values are two objects: identity is not
      equality.

    The target is a model, or a value -- bytes, a string, a list --
    that the field's other markers (``Sized("count")``, ``Prefixed``,
    ``Array``) describe; a size inside a value is a field name or a
    literal. Decoding replaces each reference by its
    object (copying shared ones); ``Model.open`` keeps references, their
    sharing, and cycles. A Python object graph with a cycle has no plain
    encoding; edit a document instead. Inside a callable (a ``When``
    predicate, a ``Sized`` length) a reference field of a document being
    read or written is an opaque placeholder: callables cannot follow it.
    """

    storage: Any
    base: IntExpr = 0
    unit: IntExpr = 1
    null: int | None = None
    align: int | None = None
    intern: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.unit, int) and self.unit < 1:
            raise SchemaError(f"Ref unit must be at least 1, got {self.unit}")
        if self.align is not None and self.align < 1:
            raise SchemaError(f"Ref align must be at least 1, got {self.align}")


#: An argument: a literal, the name of an earlier field or of the
#: enclosing model's parameter, or a callable of the evaluation scope.
type ArgValue = int | bool | bytes | str | Callable[[EvalScope], object]


class Args:
    """The arguments of a nested model's parameters.

    ``Annotated[Overflow, Args(remaining="payload_size")]`` passes the
    value of the earlier ``payload_size`` field as the ``remaining``
    parameter declared with ``class Overflow(BinaryModel,
    params={"remaining": int})``. A ``str`` names a field or a
    parameter of the enclosing model; an int, bool, or bytes is a
    literal; a callable computes the value from the evaluation scope
    (and is not portable). Every parameter needs an argument. Applies
    to nested models, list elements, and ``Ref`` targets.
    """

    __slots__ = ("values",)

    values: Mapping[str, ArgValue]

    def __init__(self, **values: ArgValue) -> None:
        for name, value in values.items():
            if not isinstance(value, (int, bytes, str)) and not callable(value):
                raise SchemaError(
                    f"Args value for {name!r} must be an int, bool, bytes, a "
                    f"field name, or a callable, got {value!r}"
                )
        object.__setattr__(self, "values", MappingProxyType(dict(values)))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Args is immutable")

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self.values.items())
        return f"Args({inner})"


type SpaceCodec = Literal["deflate", "zlib"]


@dataclass(frozen=True, slots=True)
class Follow:
    """A piece of a gathered ``Space``: a chain of objects.

    ``Follow("overflow", content="data", next="next", chunk=1020)``: the
    ``Ref`` field ``overflow`` points to the first object; each object's
    ``content`` bytes are the next part of the space, and its ``next``
    reference points to the following object (``None`` ends the chain).
    Encoding splits the rest of the space into objects of ``chunk``
    bytes (a literal, an earlier field's name, or a callable).
    """

    field: str
    content: str
    next: str
    chunk: IntExpr


@dataclass(frozen=True, slots=True)
class Space:
    """A nested model read from its own address space.

    The field's bytes -- bounded by ``Sized``/``Prefixed``, or the rest
    of the input -- are passed through ``codec`` when one is given
    (``"zlib"``, ``"deflate"``), and the model is read from the result:
    its positions, offsets, and references are relative to the space.
    On encode the model is written into a fresh space, compressed, and
    its size computed. An unchanged compressed space in a document keeps
    its original bytes.

    With ``gather``, the space's bytes are stored elsewhere, in pieces:
    the bytes of earlier ``bytes`` fields (named by a string) and chains
    of objects (:class:`Follow`), concatenated in order. The space
    occupies no bytes where it is declared. Its pieces are derived
    fields (``= field(init=False)``): encoding fills them from the
    model, as formats with overflow pages or cluster chains require.
    """

    codec: SpaceCodec | None = None
    gather: tuple[str | Follow, ...] = ()

    def __post_init__(self) -> None:
        if self.codec not in (None, "deflate", "zlib"):
            raise SchemaError(
                f"Space codec must be 'deflate', 'zlib', or None, got {self.codec!r}"
            )
        object.__setattr__(self, "gather", tuple(self.gather))
        for piece in self.gather:
            if type(piece) not in (str, Follow):
                raise SchemaError(
                    f"a gather piece is a field name or a Follow, got {piece!r}"
                )

    @property
    def pieces(self) -> tuple[str, ...]:
        """The fields holding the gathered pieces, in order."""
        return tuple(p if isinstance(p, str) else p.field for p in self.gather)


__all__ = [
    "Align",
    "Args",
    "Array",
    "Bit",
    "Bits",
    "Bool1",
    "ByteOrder",
    "ByteOrderMark",
    "Const",
    "CountOf",
    "EnumField",
    "Follow",
    "Greedy",
    "LengthOf",
    "NullTerminated",
    "Offset",
    "Padded",
    "Padding",
    "Prefixed",
    "Ref",
    "Sized",
    "Space",
    "SpaceCodec",
    "TaggedUnion",
    "Terminated",
    "When",
]
